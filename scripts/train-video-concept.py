"""Train a video concept and make its name searchable by the local Lowkey server."""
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

from moment_runtime import MODEL_ID, REVISION, data_dir, runtime_python, snapshot_path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FOLDER = ROOT / "video-concepts"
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
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                      dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(text)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def collect(folder, *, training_only=False):
    items, seen = [], {}
    groups = ("positive", "negative")
    if not training_only:
        for name in groups:
            (folder / "review" / name).mkdir(parents=True, exist_ok=True)
        groups += ("review",)
    for label in groups:
        group = folder / label
        if not training_only:
            group.mkdir(parents=True, exist_ok=True)
        for path in sorted(group.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUFFIXES:
                continue
            # Keep review groups distinct from training even when their class
            # names match. Only the first folder under review assigns a class.
            bucket = label
            child = path.relative_to(group).parts[0].casefold()
            if label == "review" and child in ("positive", "negative"):
                bucket = "review/" + child
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest in seen:
                previous_label, previous_path = seen[digest]
                if previous_label != bucket:
                    raise ValueError(f"same clip in different groups: {previous_path} and {path}")
                if not training_only:
                    print("Skipping duplicate", path.name)
                continue
            seen[digest] = (bucket, path)
            items.append((bucket, path, digest))
    if not any(label == "positive" for label, _, _ in items):
        raise ValueError(f"Add clips to {folder / 'positive'} and run again.")
    return items


def evaluate(labels, scores, method):
    """Use held-out labels only. Never choose a cutoff from the review set."""
    from bisect import bisect_left, bisect_right
    pos = [s for label, s in zip(labels, scores) if label == "review/positive"]
    neg = sorted(s for label, s in zip(labels, scores) if label == "review/negative")
    result = dict(positives=len(pos), negatives=len(neg))
    if pos and neg:
        # Probability that a positive outranks a negative. Ties count half.
        wins = sum(bisect_left(neg, s) + bisect_right(neg, s) for s in pos)
        result["roc_auc"] = wins / (2 * len(pos) * len(neg))
    if method == "logistic" and (pos or neg):
        tp = sum(1 for s in pos if s >= 0)
        fp = sum(1 for s in neg if s >= 0)
        fn, tn = len(pos) - tp, len(neg) - fp
        result.update(tp=tp, fp=fp, tn=tn, fn=fn,
                      accuracy=(tp + tn) / (len(pos) + len(neg)))
        if tp + fp:
            result["precision"] = tp / (tp + fp)
        if pos:
            result["recall"] = tp / len(pos)
            result["f1"] = 2 * tp / (2 * tp + fp + fn)
    return result


def concept_name(folder):
    """Use an explicit phrase in the shared folder or a custom folder's name."""
    path = folder / "concept.txt"
    name = path.read_text(encoding="utf-8-sig").strip() if path.exists() else ""
    if len(name.splitlines()) > 1:
        raise ValueError(f"Use one concept name or phrase on a single line in {path}")
    if not name and (folder == DEFAULT_FOLDER or not folder.name):
        raise ValueError(f"Write a nonempty search phrase on one line in {path}")
    return name or folder.name


def model_path(concept):
    key = hashlib.sha256(concept.strip().casefold().encode("utf-8")).hexdigest()
    return data_dir() / "video-concepts" / (key + ".json")


def metadata(concept):
    return dict(version=1, concept=concept, encoder=MODEL_ID, revision=REVISION,
                preprocessing=PREPROCESS, dimensions=DIM)


def training_example(label, vectors, temporal):
    example = dict(positive=label == "positive", linear=vectors[0].tolist())
    if temporal:
        example["temporal"] = temporal_features(vectors).tolist()
    return example


def save_examples(concept, model_bytes, examples):
    """Keep only the features used by the classifier. Never publish filenames."""
    model = model_path(concept)
    directory = model.parent / "examples"
    if directory.resolve() != model.parent.resolve() / "examples":
        raise ValueError("invalid examples directory")
    payload = dict(**metadata(concept), modelSha256=hashlib.sha256(model_bytes).hexdigest(),
                   examples=examples)
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    # The model may have been replaced while we were verifying the cache.
    if model.read_bytes() != model_bytes:
        raise ValueError("installed model changed")
    save(directory / model.name, text)


def export_examples(folder):
    """Verify a legacy publication without loading the encoder or writing training outputs."""
    import numpy as np
    concept = concept_name(folder)
    installed = model_path(concept).read_bytes()
    if installed != (folder / "output/model.json").read_bytes():
        raise ValueError("installed model differs from local output")
    artifact = json.loads(installed)
    if any(artifact.get(k) != v for k, v in metadata(concept).items()):
        raise ValueError("incompatible model")
    heads = artifact["models"]
    if set(heads) not in ({"linear"}, {"linear", "temporal"}):
        raise ValueError("unexpected model heads")
    temporal = "temporal" in heads
    cache = folder / ".cache" / MODEL_ID / PREPROCESS
    examples = []
    for label, _, digest in collect(folder, training_only=True):
        data = json.loads((cache / (digest + ".json")).read_bytes())
        vectors = np.asarray(data["vectors"], dtype=float)
        if (vectors.shape not in ((1, DIM), (6, DIM)) or (temporal and len(vectors) != 6)
                or not np.isfinite(vectors).all()
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-6)):
            raise ValueError("invalid cached vectors")
        examples.append(training_example(label, vectors, temporal))

    # Old artifacts have no input manifest. Verify both the assignments and
    # feature space by reproducing the parameters in memory only. The fit
    # results never replace the installed classifier or the training output.
    for mode, head in heads.items():
        pos, neg = ([e[mode] for e in examples if e["positive"] == positive]
                    for positive in (True, False))
        method, weights, bias = fit(pos, neg)
        expected = np.asarray(head["weights"], dtype=float)
        if (head["method"] != method or expected.shape != weights.shape
                or not np.allclose(weights, expected, rtol=1e-8, atol=1e-10)
                or not math.isclose(bias, head["bias"], rel_tol=1e-8, abs_tol=1e-10)):
            raise ValueError("cached examples do not reproduce the installed classifier")
    save_examples(concept, installed, examples)
    return len(examples)


def train(folder, temporal):
    import numpy as np
    from contextlib import ExitStack
    concept = concept_name(folder)
    print("Concept:", concept)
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
    labels = [row[0] for row in rows]
    summary = io.StringIO()
    metrics = ("accuracy", "precision", "recall", "f1", "roc_auc")
    evaluation = csv.DictWriter(summary, fieldnames=[
        "mode", "method", "positives", "negatives", "tp", "fp", "tn", "fn", *metrics])
    evaluation.writeheader()
    for mode in (["linear", "temporal"] if temporal else ["linear"]):
        features = [temporal_features(v) if mode == "temporal" else v[0] for _, _, _, v in rows]
        pos, neg = ([x for row, x in zip(rows, features) if row[0] == group]
                    for group in ("positive", "negative"))
        kind, w, bias = fit(pos, neg)
        models[mode] = dict(method=kind, weights=w.tolist(), bias=bias)
        scores.append(np.array(features) @ w + bias)
        print(f"{mode}: {kind}, {len(pos)} positive, {len(neg)} negative")
        result = evaluate(labels, scores[-1], kind)
        evaluation.writerow(dict(mode=mode, method=kind, **result))
        if result["positives"] or result["negatives"]:
            print(f"  Review: {result['positives']} positive, {result['negatives']} negative")
            print("  " + ", ".join(f"{key} {result[key]:.2%}" for key in metrics if key in result))
            if kind == "prototype":
                print("  Ranking only. Add negative training examples for class predictions.")
            if not result["positives"] or not result["negatives"]:
                print("  Include both review classes for a meaningful comparison.")
    artifact = dict(**metadata(concept), models=models)
    report = io.StringIO()
    writer = csv.writer(report)
    writer.writerow(["group", "clip", "duration_s", "used_from_s", "used_to_s",
                     *(mode + "_score" for mode in models), "expected",
                     *(mode + "_prediction" for mode in models)])
    for i in sorted(range(len(rows)), key=lambda i: (rows[i][0], -scores[0][i])):
        label, name, data, _ = rows[i]
        start = data["start"]
        group, _, expected = label.partition("/")
        predictions = [
            ("positive" if s[i] >= 0 else "negative")
            if group == "review" and model["method"] == "logistic" else ""
            for model, s in zip(models.values(), scores)
        ]
        writer.writerow([group, name, data["seconds"], start, start + min(4., data["seconds"]),
                         *(round(float(s[i]), 6) for s in scores), expected, *predictions])
    output = folder / "output"
    save(output / "scores.csv", report.getvalue())
    save(output / "evaluation.csv", summary.getvalue())
    model_json = json.dumps(artifact, allow_nan=False, indent=2) + "\n"
    save(output / "model.json", model_json)
    print("Saved model.json, scores.csv and evaluation.csv in", output)
    examples = [training_example(label, vectors, temporal) for label, _, _, vectors in rows
                if label in ("positive", "negative")]
    return concept, model_json, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Run as the media server account. After successful training, the classifier "
        "and its labeled training vectors are saved locally. Retraining the "
        "same phrase replaces its model, ignoring case. Clips and reports stay in the training folder."))
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER, help=(
        "Train on positive/ and negative/. Evaluate on review/positive/ and review/negative/. "
        "In the default video-concepts folder, write the search phrase in concept.txt "
        "on one line. Custom folders use their folder name when concept.txt is missing or blank."))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--temporal", action="store_true", help="Also train from five overlapping subclips")
    action.add_argument("--export-examples", action="store_true", help=(
        "Verify and export existing cached training vectors for the installed model. "
        "Infer its temporal setting automatically. No clips are decoded and no model changes."))
    args = parser.parse_args()
    if args.export_examples:
        try:
            count = export_examples(args.folder.resolve())
        except ImportError:
            parser.exit(1, "Export requires NumPy. Run with the moments runtime's Python.\n")
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RuntimeError, OSError):
            # File errors and duplicate detection can include private clip names.
            parser.exit(1, "Export stopped. Check that the installed model, local output "
                           "and cached training examples match and are accessible.\n")
        print(f"Exported {count} verified training examples.")
        return 0
    python = runtime_python()
    if not python.is_file() or not (snapshot_path() / "model.safetensors").is_file():
        parser.error("Install the local runtime first with python scripts/setup-video-moments.py")
    if Path(sys.executable).parent != python.parent:
        return subprocess.call([str(python), "-B", str(Path(__file__).resolve()), *sys.argv[1:]])
    try:
        concept, model_json, examples = train(args.folder.resolve(), args.temporal)
        # Use the exact artifact just trained. Never copy reports or paths,
        # or trust the contents of an existing output directory.
        save(model_path(concept), model_json)
        save_examples(concept, model_json.encode("utf-8"), examples)
        print("Published video concept for search:", concept)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Training stopped. {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
