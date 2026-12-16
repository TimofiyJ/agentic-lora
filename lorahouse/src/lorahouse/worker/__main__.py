"""Entry point: ``python -m lorahouse.worker``."""

import signal
import threading

from lorahouse.config import get_settings
from lorahouse.db import make_engine, make_sessionmaker
from lorahouse.logging import configure_logging
from lorahouse.worker.loop import run_forever
from lorahouse.worker.registry import load_handler_modules, registered_kinds


def main() -> None:
    """Load handlers and run the worker loop until SIGTERM/SIGINT."""
    settings = get_settings()
    configure_logging(settings.log_level)
    load_handler_modules()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    session_factory = make_sessionmaker(make_engine(settings.database_url))
    run_forever(session_factory, kinds=registered_kinds(), stop=stop)


if __name__ == "__main__":
    main()
