"""Install the optional local Clipstral encoder. Requires uv, no active venv."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def data_dir():
    if sys.platform == "win32":
        return Path(os.environ["APPDATA"]) / "Lowkey Media Viewer"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Lowkey Media Viewer"
    return Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local/share")) / "lowkey-media-viewer"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Install CPU-only wheels on NVIDIA systems")
    args = parser.parse_args()
    uv = shutil.which("uv")
    if not uv:
        sys.exit("Install uv from https://docs.astral.sh/uv/ and retry.")
    root = data_dir() / "runtimes" / "moments"
    python = root / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not python.is_file():
        subprocess.run([uv, "venv", root, "--python", "3.13"], check=True)
    install = [uv, "pip", "install", "--python", python]
    cuda = not args.cpu and shutil.which("nvidia-smi")
    backend = "cu128" if cuda else "cpu"
    sources = [] if sys.platform == "darwin" else [
        "--index", "https://download.pytorch.org/whl/" + backend,
        "--default-index", "https://pypi.org/simple",
    ]
    # An unqualified torch==2.10.0 also matches 2.10.0+cu128 and vice versa.
    # Select the exact build when rerunning with --cpu or enabling CUDA.
    suffix = "+" + backend if sources else ""
    subprocess.run([*install, "torch==2.10.0" + suffix, "torchvision==0.25.0" + suffix,
                    *sources], check=True)
    subprocess.run([*install, "transformers==5.8.0", "opencv-python-headless==5.1.0.95",
                    "einops==0.8.2", "pillow==13.0.0"], check=True)
    # This revision includes model code. Keep it pinned in sync with moment_models.go.
    subprocess.run([python, "-I", "-c", """
from huggingface_hub import snapshot_download
print(snapshot_download(
    "mistralai/Mistral-Multimodal-Embed-1B",
    revision="bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff",
    allow_patterns=["*.py", "*.json", "*.safetensors", "LICENSE"],
))
"""], check=True)
    print("Installed the local video motion encoder in", root)


if __name__ == "__main__":
    main()
