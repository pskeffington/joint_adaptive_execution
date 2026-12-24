import heapq
import itertools
import math
import threading
import time
from concurrent.futures import Future


class Overloaded(Exception):
    pass


class DeadlineExceeded(Exception):
    pass


class TokenBucket:
    def __init__(self, tokens_per_minute: int, clock=time.monotonic):
        self.capacity = float(tokens_per_minute)
        self.rate = tokens_per_minute / 60.0
        self.tokens = self.capacity
        self.clock = clock
        self.updated = clock()

    def try_take(self, amount: float) -> bool:
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now
        needed = min(amount, self.capacity)
        if self.tokens < needed:
            return False
        self.tokens -= needed
        return True


class ResourceScheduler:
    def __init__(self, max_concurrency: int, queue_capacity: int, tokens_per_minute: int, metrics=None, clock=time.monotonic):
        self.max_concurrency = max_concurrency
        self.queue_capacity = queue_capacity
        self.bucket = TokenBucket(tokens_per_minute, clock)
        self.metrics = metrics
        self.clock = clock
        self.queue = []
        self.order = itertools.count()
        self.running = 0
        self.stopping = False
        self.ready = threading.Condition()
        self.workers = [threading.Thread(target=self._work, name=f"ah-exec-{index}", daemon=True) for index in range(max_concurrency)]
        for worker in self.workers:
            worker.start()

    def _gauges(self) -> None:
        if self.metrics:
            self.metrics.set("ah_scheduler_queued", len(self.queue))
            self.metrics.set("ah_scheduler_running", self.running)

    def submit(self, function, estimated_tokens: int, deadline: float = math.inf) -> Future:
        future = Future()
        with self.ready:
            if self.stopping:
                raise Overloaded("scheduler is shutting down")
            if len(self.queue) >= self.queue_capacity:
                raise Overloaded("queue capacity reached")
            if not self.bucket.try_take(estimated_tokens):
                raise Overloaded("token rate budget exhausted")
            heapq.heappush(self.queue, (deadline, next(self.order), self.clock(), function, future))
            self._gauges()
            self.ready.notify()
        return future

    def _work(self) -> None:
        while True:
            with self.ready:
                while not self.queue and not self.stopping:
                    self.ready.wait()
                if not self.queue:
                    return
                deadline, _, enqueued, function, future = heapq.heappop(self.queue)
                self.running += 1
                load = min(1.0, (self.running + len(self.queue)) / (2.0 * self.max_concurrency))
                self._gauges()
            try:
                if not future.set_running_or_notify_cancel():
                    continue
                now = self.clock()
                if self.metrics:
                    self.metrics.observe("ah_queue_wait_seconds", now - enqueued)
                if now >= deadline:
                    raise DeadlineExceeded("deadline passed before execution started")
                future.set_result(function(load))
            except BaseException as error:
                future.set_exception(error)
            finally:
                with self.ready:
                    self.running -= 1
                    self._gauges()

    def shutdown(self, timeout_s: float = 30.0) -> None:
        with self.ready:
            self.stopping = True
            for *_, future in self.queue:
                future.cancel()
            self.queue.clear()
            self.ready.notify_all()
        limit = time.monotonic() + timeout_s
        for worker in self.workers:
            worker.join(max(0.0, limit - time.monotonic()))
