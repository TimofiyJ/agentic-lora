"""Entry point: ``python -m lorahouse.runner [--once]``."""

import argparse
import signal
import sys
import threading
from typing import Any

import httpx

from lorahouse.logging import configure_logging
from lorahouse.runner.clients import ControllerClient, LoRAHouseAPI
from lorahouse.runner.loop import run_forever, run_once
from lorahouse.runner.settings import RunnerSettings


def main(argv: list[str] | None = None) -> int:
    """Run the runner until SIGINT/SIGTERM (or one poll with ``--once``).

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="python -m lorahouse.runner")
    parser.add_argument("--once", action="store_true", help="poll once, process at most one job, then exit")
    args = parser.parse_args(argv)
    settings = RunnerSettings()  # type: ignore[call-arg]
    configure_logging(settings.log_level)
    controllers: dict[str, ControllerClient] = {}

    def controller_for(job: dict[str, Any]) -> ControllerClient:
        url = settings.controller_url or (job.get("options") or {}).get("controller_url")
        if not url:
            raise RuntimeError("no CONTROLLER_URL and the job carries no controller_url")
        if url not in controllers:
            controllers[url] = ControllerClient(httpx.Client(base_url=url, timeout=settings.controller_timeout))
        return controllers[url]

    with httpx.Client(base_url=settings.lorahouse_url, timeout=settings.poll_wait + 30) as http:
        api = LoRAHouseAPI(http, settings.lorahouse_api_key.get_secret_value())
        if args.once:
            run_once(api, controller_for, settings.profile_id, settings.poll_wait)
            return 0
        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())
        run_forever(api, controller_for, settings.profile_id, settings.poll_wait, stop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
