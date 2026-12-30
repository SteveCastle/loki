"""Paths shared by Clipstral setup and local concept training."""
import os
from pathlib import Path
import sys


# Keep the snapshot and embedding space in sync with tasks/moment_models.go.
REPOSITORY = "mistralai/Mistral-Multimodal-Embed-1B"
REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
MODEL_ID = "clipstral-1b-" + REVISION[:8]


def data_dir():
    if sys.platform == "win32":
        return Path(os.environ["APPDATA"]) / "Lowkey Media Viewer"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Lowkey Media Viewer"
    return Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local/share")) / "lowkey-media-viewer"


def runtime_python():
    root = data_dir() / "runtimes" / "moments"
    return root / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def snapshot_path():
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
    home = Path(os.getenv("HF_HOME", cache / "huggingface"))
    hub = Path(os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or home / "hub")
    return hub / ("models--" + REPOSITORY.replace("/", "--")) / "snapshots" / REVISION
