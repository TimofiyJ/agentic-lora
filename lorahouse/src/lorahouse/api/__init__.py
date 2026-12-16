"""REST API package. ``lorahouse.api:app`` is created lazily from the environment."""

from typing import Any

from lorahouse.api.factory import create_app

__all__ = ["app", "create_app"]


def __getattr__(name: str) -> Any:
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
