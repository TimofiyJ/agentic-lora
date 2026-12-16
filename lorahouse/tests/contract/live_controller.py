"""Launch the real ``lora_controller`` app with HF downloads stubbed: ``python live_controller.py PORT``.

Needs the repo ``src/`` on ``PYTHONPATH`` and the usual controller env vars. Only
``hf_hub_download`` is replaced (it writes the requested file with the content that
``tests.contract.factories.weights_bytes`` hashes), so the live test never touches the network.
"""

import sys
from pathlib import Path

import uvicorn
from lora_controller import sources
from lora_controller.app import app


def hf_hub_download(repo_id, filename, subfolder=None, revision=None, local_dir=None, **kwargs):  # type: ignore[no-untyped-def]
    """Offline stand-in: write ``filename`` under ``local_dir/subfolder``."""
    target = Path(local_dir) / (subfolder or "") / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(f"{subfolder}@{revision}".encode() if filename.endswith(".safetensors") else b"{}")
    return str(target)


if __name__ == "__main__":
    sources.hf_hub_download = hf_hub_download
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
