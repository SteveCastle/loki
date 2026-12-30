"""Private line protocol used by moment_models.go. Runs offline after setup."""

import base64
import io
import json
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

# Load only the exact, locally installed snapshot, including its model code.
# Never resolve a path or model supplied by a request.
snapshot = sys.argv[1]
options = dict(trust_remote_code=True, local_files_only=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
model = AutoModel.from_pretrained(snapshot, dtype=dtype, **options).eval().to(device)
tokenizer = AutoTokenizer.from_pretrained(snapshot, **options)
processor = AutoImageProcessor.from_pretrained(snapshot, size=224, **options)


def decode(encoded):
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
        return image.convert("RGB")


@torch.inference_mode()
def embed(request):
    if "text" in request:
        tokens = tokenizer([request["text"]], return_tensors="pt", truncation=True, max_length=2048)
        return model.get_text_features(tokens.input_ids.to(device), tokens.attention_mask.to(device))
    if "image" in request:
        pixels = processor([decode(request["image"])])["pixel_values"]
        return model.get_image_features([pixels[0].to(device=device, dtype=dtype)])
    pixels = processor([decode(frame) for frame in request["frames"]])["pixel_values"]
    clip = torch.stack(pixels).to(device=device, dtype=dtype)
    return model.get_video_features([clip])


print("READY", flush=True)
for line in sys.stdin.buffer:
    try:
        vector = embed(json.loads(line))[0].float().cpu().numpy().astype("<f4", copy=False)
        print(base64.b64encode(vector.tobytes()).decode("ascii"), flush=True)
    except Exception as exc:
        print("ERR " + " ".join(str(exc).splitlines()), flush=True)
