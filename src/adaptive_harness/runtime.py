import time
from dataclasses import dataclass

from .adapters import OpenAICompatibleAdapter
from .classes import WorkloadClasses
from .controller import Controller, ControllerWorker
from .engine import Engine
from .feedback import FeedbackService
from .mcp import McpStdioClient
from .policy import PolicyRegistry, utc_now
from .sandbox import Evaluator
from .scheduler import Overloaded, ResourceScheduler
from .simulator import SimulatedAdapter, SimulatedWorld
from .store import Store
from .telemetry import JsonLogger, Metrics
from .tools import ToolBroker


@dataclass
class Runtime:
    config: object
    store: Store
    registry: PolicyRegistry
    controller: Controller
    engine: Engine
    feedback: FeedbackService
    metrics: Metrics
    logger: JsonLogger
    evaluator: Evaluator
    clients: dict
    worker: ControllerWorker | None
    world: SimulatedWorld | None
    scheduler: ResourceScheduler | None = None

    def start_scheduler(self) -> ResourceScheduler:
        limits = self.config.scheduler
        self.scheduler = ResourceScheduler(limits["max_concurrency"], limits["queue_capacity"], limits["tokens_per_minute"], self.metrics)
        self.engine.dispatch = self._dispatch_shadow
        return self.scheduler

    def _dispatch_shadow(self, function, tokens) -> None:
        try:
            self.scheduler.submit(lambda load: function(), tokens).add_done_callback(self._shadow_done)
        except Overloaded:
            self.metrics.inc("ah_shadow_dropped_total")

    def _shadow_done(self, future) -> None:
        if not future.cancelled() and future.exception() is not None:
            self.metrics.inc("ah_shadow_failures_total")
            self.logger.log("shadow_failed", reason=type(future.exception()).__name__)

    def close(self) -> None:
        if self.scheduler:
            self.scheduler.shutdown()
        if self.worker:
            self.worker.stop()
        for item in (*self.clients.values(), *self.engine.adapters.values()):
            item.close()
        self.evaluator.close()
        self.store.close()


def build_runtime(config, db_path: str = ":memory:", seed: int = 0, world=None, background: bool = False, static_arm=None, logger=None,
                  connect_tools: bool = True, id_factory=None, now=utc_now, wall_clock=time.time, breaker_clock=time.monotonic) -> Runtime:
    logger, metrics, evaluator, classes = logger or JsonLogger(), Metrics(), Evaluator(), WorkloadClasses(config.quality)
    store = Store(db_path, now)
    registry = PolicyRegistry(store, config, now)
    controller = Controller(config, store, registry, classes, metrics, logger, wall_clock)
    clients = {}
    for server in config.mcp["servers"] if connect_tools else ():
        client = McpStdioClient(server["name"], server["command"], server["allowed_tools"], evaluator, server.get("idempotent_tools", ()),
                                server.get("env_passthrough", ()), server.get("timeout_s", 10.0))
        clients[server["name"]] = client.start()
        for tool, reason in client.excluded.items():
            logger.log("tool_excluded", server=server["name"], tool=tool, reason=reason)
    simulated = any(model.provider == "simulated" for model in config.models.values())
    world = world or (SimulatedWorld(seed) if simulated else None)
    adapters = {
        name: SimulatedAdapter(world, spec) if spec.provider == "simulated" else OpenAICompatibleAdapter(spec, seed)
        for name, spec in config.models.items()
    }
    worker = ControllerWorker(controller) if background else None
    engine = Engine(config, store, registry, controller, classes, adapters, evaluator, metrics, logger, ToolBroker(config, clients, store), worker,
                    seed, static_arm, id_factory, now, wall_clock=wall_clock, breaker_clock=breaker_clock)
    if config.feedback["review_queue"]:
        engine.review_sink = lambda record, task, output: store.queue_review(record["experience_id"], task.task_id, task.objective, output)
    if worker:
        worker.start()
    return Runtime(config, store, registry, controller, engine, FeedbackService(config, store, controller), metrics, logger, evaluator, clients, worker, world)
