import argparse
import json
import os
import signal
import sys
import threading
from pathlib import Path

from .api import HarnessApp, create_server
from .aqc import import_task
from .canonical import parse_strict
from .config import load_config
from .offline import run_offline
from .openapi import document
from .runtime import build_runtime
from .task import Task
from .telemetry import JsonLogger


def _load(path):
    return parse_strict(Path(path).read_text(encoding="utf-8"))


def _runtime(args, **options):
    return build_runtime(load_config(args.config), args.db, seed=args.seed, logger=JsonLogger(enabled=not args.quiet), **options)


def _print(value) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def serve(args) -> int:
    runtime = _runtime(args, background=True)
    try:
        runtime.start_scheduler()
        settings = runtime.config.api
        server = create_server(HarnessApp(runtime), args.host or settings["host"], settings["port"] if args.port is None else args.port)
        for name in (signal.SIGTERM, signal.SIGINT):
            signal.signal(name, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
        host, port = server.server_address[:2]
        runtime.logger.log("listening", detail=f"http://{host}:{port}")
        try:
            server.serve_forever(poll_interval=0.2)
        finally:
            server.server_close()
    finally:
        runtime.close()
    return 0


def run(args) -> int:
    if args.aqc_task:
        authorization = {"reference": args.authorization, "package_sha256": args.authorized_sha256}
        task = import_task(_load(args.input), args.aqc_task, authorization, _load(args.inputs) if args.inputs else None, args.domain, args.criticality)
    else:
        task = Task.from_dict(_load(args.input))
    runtime = _runtime(args)
    try:
        result = runtime.engine.execute(task)
        runtime.controller.step()
        _print(result.to_dict())
        return 0 if result.status == "succeeded" else 1
    finally:
        runtime.close()


def offline(args) -> int:
    runtime = _runtime(args, connect_tools=False)
    try:
        with open(args.tasks, encoding="utf-8") as handle:
            _print(run_offline(runtime, (Task.from_dict(parse_strict(line)) for line in handle if line.strip()), args.labels_only).to_dict())
        return 0
    finally:
        runtime.close()


def _with_controller(action):
    def command(args) -> int:
        runtime = _runtime(args, connect_tools=False)
        try:
            _print(action(runtime, args))
            return 0
        finally:
            runtime.close()

    return command


def verify_chain(args) -> int:
    runtime = _runtime(args, connect_tools=False)
    try:
        result = runtime.store.verify_chain()
        _print(result)
        return 0 if result["valid"] else 3
    finally:
        runtime.close()


def demo(args) -> int:
    runtime = _runtime(args, connect_tools=False)
    try:
        report = run_offline(runtime, (runtime.world.generate(10_000_000 + index) for index in range(args.offline)))
        succeeded = 0
        for index in range(args.tasks):
            succeeded += runtime.engine.execute(runtime.world.generate(index)).status == "succeeded"
            if len(runtime.controller.inbox) >= runtime.config.learning["interval_experiences"]:
                runtime.controller.step()
        state = runtime.controller.describe()
        _print({"synthetic": True, "tasks": args.tasks, "succeeded": succeeded, "offline": report.to_dict(), "active": state["active"], "candidate": state["candidate"],
                "events": [{key: item[key] for key in ("version", "event")} for item in reversed(runtime.store.policy_events(20))], "chain": runtime.store.verify_chain()})
        return 0
    finally:
        runtime.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="adaptive_harness")
    parser.add_argument("--config", default=os.environ.get("AH_CONFIG", "config/simulation.json"))
    parser.add_argument("--db", default=os.environ.get("AH_DB", "data/harness.sqlite"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, handler, *arguments):
        command = commands.add_parser(name)
        for flags, options in arguments:
            command.add_argument(*flags, **options)
        command.set_defaults(handler=handler)

    add("serve", serve, (("--host",), {}), (("--port",), {"type": int}))
    add("run", run, (("input",), {}), (("--aqc-task",), {}), (("--authorization",), {"default": ""}), (("--authorized-sha256",), {"default": ""}), (("--inputs",), {}),
        (("--domain",), {"default": "general"}), (("--criticality",), {"default": "standard"}))
    add("offline", offline, (("tasks",), {}), (("--labels-only",), {"action": "store_true"}))
    add("status", _with_controller(lambda runtime, args: {**runtime.controller.describe(), "history": runtime.store.policy_history(20), "events": runtime.store.policy_events(20)}))
    add("step", _with_controller(lambda runtime, args: runtime.controller.step()))
    add("examine", _with_controller(lambda runtime, args: runtime.controller.request_examination(args.reason)), (("--reason",), {"required": True}))
    add("fallback", _with_controller(lambda runtime, args: runtime.controller.operator_fallback(args.reason)), (("--reason",), {"required": True}))
    add("verify-chain", verify_chain)
    add("demo", demo, (("--tasks",), {"type": int, "default": 2000}), (("--offline",), {"type": int, "default": 400}))
    add("openapi", lambda args: _print(document()) or 0)
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, OSError, RuntimeError) as error:
        print(json.dumps({"error": type(error).__name__, "message": str(error)[:500]}), file=sys.stderr)
        return 2
