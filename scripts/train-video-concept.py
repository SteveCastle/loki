"""Fit a local concept on frozen Lowkey motion embeddings. No library writes."""
import argparse
import base64
from contextlib import contextmanager
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from moment_runtime import MODEL_ID, REVISION, runtime_python, snapshot_path

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "media-server/tasks/moment_clipstral.py"
FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,ogg,avi,asf,flv,mpeg,mpegts,m4v,h264,hevc,gif"
SUFFIXES = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".wmv", ".3gp", ".m4v",
            ".mpeg", ".mpg", ".ts", ".mts", ".m2ts", ".flv", ".ogv", ".gif"}
PREPROCESS = "center4-8fps-v1"
DIM = 1024


def tool(name, *args):
    exe = ROOT / "media-server/bin" / (name + (".exe" if sys.platform == "win32" else ""))
    return subprocess.run([str(exe) if exe.exists() else name, "-v", "error",
                           "-protocol_whitelist", "file", "-format_whitelist", FORMATS, *args],
                          capture_output=True, timeout=120)


def sample_clip(path):
    """Match Lowkey's 448px JPEG pipeline. Keep a finer time grid for subclips."""
    probe = tool("ffprobe", "-select_streams", "V:0", "-show_entries",
                 "stream=duration:format=duration", "-of", "json", str(path))
    if probe.returncode:
        raise ValueError(probe.stderr.decode(errors="replace").strip())
    info = json.loads(probe.stdout)
    if not info.get("streams"):
        raise ValueError("no video track")
    duration = 0.
    for source in (info["streams"][0], info.get("format", {})):
        try:
            duration = float(source["duration"])
            if math.isfinite(duration) and duration > 0:
                break
        except (ValueError, KeyError, TypeError):
            pass
    else:
        raise ValueError("could not determine clip duration")
    start = max(0., (duration - 4.) / 2)
    vf = ("select='isnan(prev_selected_t)+gt(floor(t*8),floor(prev_selected_t*8))',"
          "scale=w='min(448,iw)':h='min(448,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2")
    result = tool("ffmpeg", "-nostdin", "-xerror", "-ss", f"{start:.6f}", "-t", "4",
                  "-i", str(path), "-map", "0:V:0", "-an", "-sn", "-dn", "-vf", vf,
                  "-fps_mode", "passthrough", "-enc_time_base", "1:1000000",
                  "-c:v", "mjpeg", "-threads", "1", "-q:v", "3", "-stats_mux_pre", "pipe:2",
                  "-stats_mux_pre_fmt", "frame {size} {pts}", "-f", "image2pipe", "pipe:1")
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace")[-600:])
    frames = []
    offset = 0
    for record in result.stderr.splitlines():
        kind, size, pts = record.split()
        if kind != b"frame" or int(size) <= 0:
            raise ValueError("invalid FFmpeg frame metadata")
        end = offset + int(size)
        frames.append((int(pts) / 1e6, result.stdout[offset:end]))
        offset = end
    if offset != len(result.stdout) or len(frames) < 2:
        raise ValueError("need at least two decoded frames for motion")
    return frames, duration, start


def window(frames, start, length):
    """First presentation in each of 16 time bins, repeating as needed."""
    bins = {}
    for pts, image in frames:
        if start <= pts < start + length:
            bins.setdefault(int((pts - start) * 16 / length), image)
    images = list(bins.values())
    if not images:
        images = [min(frames, key=lambda x: abs(x[0] - start - length/2))[1]]
    return [images[(i * (len(images) - 1) + 7) // 15] for i in range(16)]


@contextmanager
def worker():
    """Use the exact offline encoder the server uses, once per training run."""
    command = [str(runtime_python()), "-I", "-u", str(WORKER), str(snapshot_path())]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        if proc.stdout.readline().strip() != b"READY":
            raise RuntimeError("Clipstral did not start. See the worker output above.")
        yield proc
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()


def unit(vector):
    import numpy as np
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-10:
        raise ValueError("empty or invalid embedding")
    return vector / length


def encode(proc, images):
    import numpy as np
    payload = {"frames": [base64.b64encode(x).decode("ascii") for x in images]}
    proc.stdin.write(json.dumps(payload).encode("ascii") + b"\n")
    proc.stdin.flush()
    line = proc.stdout.readline().strip()
    if not line or line.startswith(b"ERR "):
        raise RuntimeError(line.decode(errors="replace") or "encoder stopped")
    v = np.frombuffer(base64.b64decode(line, validate=True), dtype="<f4")
    if v.shape != (DIM,):
        raise ValueError("wrong Clipstral output dimension")
    return unit(v.astype(float))


def temporal_features(vectors):
    """Pool local appearance and lagged changes without a fixed start phase."""
    import numpy as np
    full, local = vectors[0], vectors[1:]
    if len(local) != 5:
        raise ValueError("expected five overlapping motion windows")
    parts = [full, local.mean(axis=0)]
    for lag in (1, 2):
        parts.append(np.abs(local[lag:] - local[:-lag]).mean(axis=0))
    return unit(np.concatenate(parts))


def fit(positive, negative):
    """Fit balanced L2 logistic regression, or a centroid for positives alone."""
    import numpy as np
    if not len(positive):
        raise ValueError("add a positive example first")
    if not len(negative):
        return "prototype", unit(np.mean(positive, axis=0)), 0.
    x = np.array([*positive, *negative])
    weights = np.array([.5 / len(group) for group in (positive, negative) for _ in group])
    y = np.array([1.] * len(positive) + [0.] * len(negative))
    # Center around the balanced class mean so the intercept is well conditioned.
    center = weights @ x
    x -= center
    w = np.zeros(x.shape[1])
    b = 0.
    # Each input has unit norm before centering. A step of 3 is below the
    # inverse smoothness bound for this weighted loss with intercept.
    for _ in range(800):
        p = 1. / (1. + np.exp(-np.clip(x @ w + b, -50, 50)))
        residual = weights * (p - y)
        dw = residual @ x + .003 * w
        db = residual.sum()
        w -= 3 * dw
        b -= 3 * db
        if np.linalg.norm(dw) + abs(db) < 1e-7:
            break
    if np.linalg.norm(w) < 1e-8:
        raise ValueError("positive and negative examples have indistinguishable features")
    return "logistic", w, float(b - center @ w)


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=path.parent, delete=False) as f:
        f.write(text)
    Path(f.name).replace(path)


def collect(folder):
    items, seen = [], {}
    for label in ("positive", "negative", "review"):
        group = folder / label
        group.mkdir(parents=True, exist_ok=True)
        for path in sorted(group.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUFFIXES:
                continue
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest in seen:
                previous_label, previous_path = seen[digest]
                if previous_label != label:
                    raise ValueError(f"same clip in different groups: {previous_path} and {path}")
                print("Skipping duplicate", path.name)
                continue
            seen[digest] = (label, path)
            items.append((label, path, digest))
    if not any(label == "positive" for label, _, _ in items):
        raise ValueError(f"Add clips to {folder / 'positive'} and run again.")
    return items


def train(folder, temporal):
    import numpy as np
    from contextlib import ExitStack
    items = collect(folder)
    cache = folder / ".cache" / MODEL_ID / PREPROCESS
    rows = []
    proc = None
    with ExitStack() as stack:
        for i, (label, path, digest) in enumerate(items, 1):
            print(f"[{i}/{len(items)}] {label} / {path.name}", flush=True)
            target = cache / (digest + ".json")
            data = json.loads(target.read_text()) if target.exists() else {"vectors": []}
            count = 6 if temporal else 1
            if len(data["vectors"]) < count:
                if proc is None:
                    proc = stack.enter_context(worker())
                frames, duration, start = sample_clip(path)
                span = min(duration, 4.)
                data.update(seconds=duration, start=start)
                windows = [(0, span)] + [(j * span/8, span/2) for j in range(5)]
                for t, length in windows[len(data["vectors"]):count]:
                    data["vectors"].append(encode(proc, window(frames, t, length)).tolist())
                save(target, json.dumps(data, allow_nan=False))
            vectors = np.array(data["vectors"])
            if vectors.shape not in ((1, DIM), (6, DIM)) or not np.isfinite(vectors).all():
                raise ValueError(f"invalid cached embedding in {target}")
            rows.append((label, path.relative_to(folder).as_posix(), data, vectors))

    models = {}
    scores = []
    for mode in (["linear", "temporal"] if temporal else ["linear"]):
        features = [temporal_features(v) if mode == "temporal" else v[0] for _, _, _, v in rows]
        pos, neg = ([x for row, x in zip(rows, features) if row[0] == group]
                    for group in ("positive", "negative"))
        kind, w, bias = fit(pos, neg)
        models[mode] = dict(method=kind, weights=w.tolist(), bias=bias)
        scores.append(np.array(features) @ w + bias)
        print(f"{mode}: {kind}, {len(pos)} positive, {len(neg)} negative")
    artifact = dict(version=1, concept=folder.name, encoder=MODEL_ID, revision=REVISION,
                    preprocessing=PREPROCESS, dimensions=DIM, models=models)
    report = io.StringIO()
    writer = csv.writer(report)
    writer.writerow(["group", "clip", "duration_s", "used_from_s", "used_to_s",
                     *(mode + "_score" for mode in models)])
    for i in sorted(range(len(rows)), key=lambda i: (rows[i][0], -scores[0][i])):
        label, name, data, _ = rows[i]
        start = data["start"]
        writer.writerow([label, name, data["seconds"], start, start + min(4., data["seconds"]),
                         *(round(float(s[i]), 6) for s in scores)])
    output = folder / "output"
    save(output / "scores.csv", report.getvalue())
    save(output / "model.json", json.dumps(artifact, allow_nan=False, indent=2) + "\n")
    print("Saved model.json and scores.csv in", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "video-concepts",
                        help="Concept folder with positive, negative and optional review subfolders")
    parser.add_argument("--temporal", action="store_true", help="Also train from five overlapping subclips")
    args = parser.parse_args()
    python = runtime_python()
    if not python.is_file() or not (snapshot_path() / "model.safetensors").is_file():
        parser.error("Install the local runtime first with python scripts/setup-video-moments.py")
    if Path(sys.executable).parent != python.parent:
        return subprocess.call([str(python), "-B", str(Path(__file__).resolve()), *sys.argv[1:]])
    try:
        train(args.folder.resolve(), args.temporal)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Training stopped. {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
