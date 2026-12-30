"""Install the optional local Clipstral encoder. Requires uv, no active venv."""
import argparse
import shutil
import subprocess
import sys

from moment_runtime import REPOSITORY, REVISION, runtime_python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Install CPU-only wheels on NVIDIA systems")
    args = parser.parse_args()
    uv = shutil.which("uv")
    if not uv:
        sys.exit("Install uv from https://docs.astral.sh/uv/ and retry.")
    python = runtime_python()
    root = python.parent.parent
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
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(
    sys.argv[1], revision=sys.argv[2],
    allow_patterns=["*.py", "*.json", "*.safetensors", "LICENSE"],
))
""", REPOSITORY, REVISION], check=True)
    print("Installed the local video motion encoder in", root)


if __name__ == "__main__":
    main()
