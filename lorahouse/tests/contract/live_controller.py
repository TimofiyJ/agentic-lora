"""Launch the real ``lora_controller`` app with HF downloads stubbed: ``python live_controller.py PORT``.

Needs the repo ``src/`` on ``PYTHONPATH`` and the usual controller env vars. Only
``snapshot_download`` is replaced (it creates the requested subfolder), so the live
test never touches the network.
"""

import sys
from pathlib import Path

import uvicorn
from lora_controller import sources
from lora_controller.app import app


def snapshot_download(repo_id, revision=None, allow_patterns=None, local_dir=None, **kwargs):  # type: ignore[no-untyped-def]
    """Offline stand-in: create the pinned subfolder under ``local_dir``."""
    for pattern in allow_patterns or []:
        (Path(local_dir) / pattern.removesuffix("/*")).mkdir(parents=True, exist_ok=True)
    return local_dir


if __name__ == "__main__":
    sources.snapshot_download = snapshot_download
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
