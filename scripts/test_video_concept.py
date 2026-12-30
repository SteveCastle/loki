"""Small offline tests. Run with the moments runtime's Python."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

trainer = runpy.run_path(str(Path(__file__).with_name("train-video-concept.py")))


class VideoConceptTests(unittest.TestCase):
    def test_cli_publishes_only_the_current_named_model(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp).resolve()
            folder = root / "video-concepts"
            server = root / "server"
            published = server / "video-concepts"
            # Cached input exercises the real CLI without a GPU or any videos.
            clip = folder / "positive" / "private-filename.mp4"
            clip.parent.mkdir(parents=True)
            clip.write_bytes(b"synthetic clip")
            cache = folder / ".cache" / trainer["MODEL_ID"] / trainer["PREPROCESS"]
            cache.mkdir(parents=True)
            digest = hashlib.sha256(clip.read_bytes()).hexdigest()
            vector = [1.] + [0.] * (trainer["DIM"] - 1)
            (cache / (digest + ".json")).write_text(json.dumps({
                "vectors": [vector], "start": 0., "seconds": 4.,
            }))
            (root / "model.safetensors").touch()
            main = trainer["main"]
            with patch.dict(main.__globals__, {
                "DEFAULT_FOLDER": folder,
                "data_dir": lambda: server,
                "runtime_python": lambda: Path(sys.executable),
                "snapshot_path": lambda: root,
            }), patch.object(sys, "argv", ["train-video-concept.py"]):
                name = folder / "concept.txt"
                for blank in (None, " \n"):
                    if blank is not None:
                        name.write_text(blank, encoding="utf-8")
                    errors = io.StringIO()
                    with redirect_stderr(errors), self.assertRaises(SystemExit):
                        main()
                    self.assertIn("concept.txt", errors.getvalue())
                    self.assertFalse(published.exists())

                key = hashlib.sha256(b"strasse wave").hexdigest()
                target = published / (key + ".json")
                for phrase in ("Straße Wave", "STRASSE WAVE"):
                    name.write_text(f"  {phrase}  \n", encoding="utf-8-sig")
                    self.assertEqual(main(), 0)
                    self.assertEqual(list(published.glob("*.json")), [target])
                    self.assertEqual(target.read_bytes(), (folder / "output/model.json").read_bytes())
                    model = json.loads(target.read_text(encoding="utf-8"))
                    self.assertEqual(model["concept"], phrase)
                    self.assertEqual(set(model), {"version", "concept", "encoder", "revision",
                                                  "preprocessing", "dimensions", "models"})
                    self.assertNotIn(clip.name, json.dumps(model))
                    bundle = json.loads((published / "examples" / target.name).read_bytes())
                    self.assertEqual(bundle["modelSha256"], hashlib.sha256(target.read_bytes()).hexdigest())
                    self.assertEqual(bundle["examples"], [{"positive": True, "linear": vector}])

                previous = target.read_bytes()
                duplicate = folder / "negative" / "duplicate.mp4"
                duplicate.write_bytes(clip.read_bytes())
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main()
                self.assertEqual(target.read_bytes(), previous)

                duplicate.unlink()
                name.unlink()
                custom = folder.rename(root / "Custom Gesture")
                sys.argv.extend(["--folder", str(custom)])
                self.assertEqual(main(), 0)
                custom_key = hashlib.sha256(b"custom gesture").hexdigest()
                custom_model = published / (custom_key + ".json")
                self.assertEqual(json.loads(custom_model.read_bytes())["concept"], custom.name)
                self.assertEqual(target.read_bytes(), previous)

    def test_export_existing_cached_training_examples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder, server = root / "private-workspace", root / "server"
            cache = folder / ".cache" / trainer["MODEL_ID"] / trainer["PREPROCESS"]
            cache.mkdir(parents=True)
            concept = "private phrase"
            (folder / "concept.txt").write_text(concept)
            dim = trainer["DIM"]

            def add(group, filename, axis):
                path = folder / group / filename
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(filename.encode())
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                vector = np.zeros(dim)
                vector[axis] = 1.
                data = dict(vectors=[vector.tolist()] * 6, start=0., seconds=4.)
                target = cache / (digest + ".json")
                target.write_text(json.dumps(data))
                return target

            positive = add("positive", "secret-yes.mp4", 0)
            add("negative", "secret-no.mp4", 1)
            held_out = add("review/negative", "secret-review.mp4", 2)
            main = trainer["main"]
            installed = server / "video-concepts" / (hashlib.sha256(concept.encode()).hexdigest() + ".json")
            dest = installed.parent / "examples" / installed.name
            local = folder / "output/model.json"
            # Train locally from synthetic vectors to simulate a previous
            # publication. No live paths, runtime, ffmpeg or model required.
            def forbidden(*args):
                self.fail("unexpected runtime or encoding call")

            args = ["train-video-concept.py", "--export-examples", "--folder", str(folder)]
            with patch.dict(main.__globals__, {
                "data_dir": lambda: server, "runtime_python": forbidden, "snapshot_path": forbidden,
                "worker": forbidden, "sample_clip": forbidden, "encode": forbidden,
            }), patch.object(sys, "argv", args):
                with redirect_stdout(io.StringIO()):
                    trainer["train"](folder, True)
                installed.parent.mkdir(parents=True)
                model_bytes = local.read_bytes()
                installed.write_bytes(model_bytes)
                # Duplicate files are counted once. Review caches aren't
                # needed for export, even if they were present at training.
                (folder / "positive/secret-duplicate.mp4").write_bytes(b"secret-yes.mp4")
                held_out.unlink()
                before = {p: p.stat().st_mtime_ns for p in [installed, *folder.rglob("*")] if p.is_file()}
                output = io.StringIO()
                with redirect_stdout(output), redirect_stderr(output):
                    self.assertEqual(main(), 0)
                self.assertEqual(output.getvalue().strip(), "Exported 2 verified training examples.")
                self.assertEqual(before, {p: p.stat().st_mtime_ns for p in before})
                self.assertEqual(installed.read_bytes(), model_bytes)
                bundle = json.loads(dest.read_bytes())
                self.assertEqual(set(bundle), {"version", "concept", "encoder", "revision", "preprocessing",
                                                "dimensions", "modelSha256", "examples"})
                self.assertEqual(bundle["modelSha256"], hashlib.sha256(model_bytes).hexdigest())
                self.assertNotIn("secret-", json.dumps(bundle))
                self.assertEqual([e["positive"] for e in bundle["examples"]], [True, False])
                for i, example in enumerate(bundle["examples"]):
                    self.assertEqual(set(example), {"positive", "linear", "temporal"})
                    self.assertEqual(len(example["linear"]), dim)
                    self.assertEqual(example["linear"][i], 1.)
                    self.assertEqual(len(example["temporal"]), 4 * dim)
                    self.assertAlmostEqual(example["temporal"][i], 2 ** -.5)

                verified = dest.read_bytes()

                def rejects():
                    old = installed.read_bytes() if installed.exists() else None
                    messages = io.StringIO()
                    with redirect_stdout(messages), redirect_stderr(messages), self.assertRaises(SystemExit) as error:
                        main()
                    self.assertEqual(error.exception.code, 1)
                    self.assertIn("Export stopped", messages.getvalue())
                    for secret in (str(root), concept, "secret-", "private-workspace"):
                        self.assertNotIn(secret, messages.getvalue())
                    self.assertEqual(verified, dest.read_bytes())
                    self.assertEqual(old, installed.read_bytes() if installed.exists() else None)

                installed.unlink()
                rejects()
                installed.write_bytes(model_bytes + b" ")
                rejects()
                installed.write_bytes(model_bytes)
                # Change a temporal feature while keeping linear features
                # and cached vector length valid.
                vectors = json.loads(positive.read_bytes())["vectors"]
                vectors[1][0], vectors[1][5] = 0., 1.
                positive.write_text(json.dumps({"vectors": vectors}))
                rejects()
                positive.write_text(json.dumps({"vectors": vectors[:1]}))
                rejects()
                positive.unlink()
                rejects()
                self.assertFalse(positive.exists())

    def test_concept_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            name = trainer["concept_name"]
            self.assertEqual(name(folder), folder.name)
            path = folder / "concept.txt"
            path.write_text("  ", encoding="utf-8")
            self.assertEqual(name(folder), folder.name)
            path.write_text("hand wave\n", encoding="utf-8-sig")
            self.assertEqual(name(folder), "hand wave")
            path.write_text("one\ntwo", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "single line"):
                name(folder)

    def test_held_out_metrics(self):
        labels = ["review/positive", "review/negative", "review/positive",
                  "review/negative", "positive", "negative", "review"]
        scores = [1, 0, -1, -1, -10, 10, 0]
        evaluate = trainer["evaluate"]
        result = evaluate(labels, scores, "logistic")
        for key in ("tp", "fp", "tn", "fn"):
            self.assertEqual(result[key], 1)
        for key in ("accuracy", "recall", "precision", "f1"):
            self.assertEqual(result[key], .5)
        self.assertEqual(result["roc_auc"], .625)
        proto = evaluate(labels, scores, "prototype")
        self.assertEqual(proto["roc_auc"], .625)
        self.assertNotIn("accuracy", proto)
        self.assertNotIn("roc_auc", evaluate(labels[:1], [1], "logistic"))

    def test_sample_order_and_short_clip(self):
        frames = [(i / 8, i) for i in range(32)]
        window = trainer["window"]
        self.assertEqual(window(frames, 0, 4), list(range(0, 32, 2)))
        self.assertEqual(window(frames, .5, 2), list(range(4, 20)))
        self.assertEqual(window(frames[:2], 0, .25), [0] * 8 + [1] * 8)

    def test_temporal_changes(self):
        full, a, b = np.eye(3)
        features = trainer["temporal_features"]
        alternating = features(np.array([full, a, b, a, b, a]))
        blocked = features(np.array([full, a, a, a, b, b]))
        self.assertEqual(len(alternating), 12)
        self.assertAlmostEqual(np.linalg.norm(alternating), 1)
        self.assertFalse(np.allclose(alternating, blocked))

    def test_prototype_then_classifier_and_held_out_scores(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            cache = folder / ".cache" / trainer["MODEL_ID"] / trainer["PREPROCESS"]
            cache.mkdir(parents=True)

            def add(label, name, coordinate):
                path = folder / label / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(name.encode())
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                v = np.zeros(trainer["DIM"])
                v[coordinate] = 1
                (cache / (digest + ".json")).write_text(json.dumps({
                    "vectors": [v.tolist()] * 6, "start": 0., "seconds": 4.,
                }))

            def train(temporal):
                trainer["train"](folder, temporal)
                return json.loads((folder / "output/model.json").read_text())["models"]

            add("positive", "yes.mp4", 0)
            self.assertEqual(train(False)["linear"]["method"], "prototype")
            add("negative", "no.mp4", 1)
            trained = train(True)
            self.assertEqual(trained["linear"]["method"], "logistic")
            add("review", "other.mp4", 0)
            self.assertEqual(trained, train(True))
            with (folder / "output/scores.csv").open(newline="") as f:
                rows = {r["group"]: r for r in csv.DictReader(f)}
            for mode in ("linear_score", "temporal_score"):
                self.assertGreater(float(rows["review"][mode]), float(rows["negative"][mode]))
            (folder / "concept.txt").write_text("hand wave", encoding="utf-8")
            add("review/positive", "held_yes.mp4", 0)
            add("review/negative", "held_no.mp4", 1)
            self.assertEqual(trained, train(True))
            output = folder / "output"
            self.assertEqual(json.loads((output / "model.json").read_text())["concept"], "hand wave")
            with (output / "evaluation.csv").open(newline="") as f:
                metrics = list(csv.DictReader(f))
            self.assertEqual([r["mode"] for r in metrics], ["linear", "temporal"])
            for r in metrics:
                self.assertEqual((r["positives"], r["negatives"], r["accuracy"]), ("1", "1", "1.0"))
            with (output / "scores.csv").open(newline="") as f:
                review = {r["expected"]: r for r in csv.DictReader(f) if r["group"] == "review"}
            self.assertEqual(set(review), {"", "positive", "negative"})
            for expected in ("positive", "negative"):
                for mode in ("linear", "temporal"):
                    self.assertEqual(review[expected][mode + "_prediction"], expected)
            add("review/negative", "held_yes.mp4", 0)
            with self.assertRaisesRegex(ValueError, "same clip"):
                train(True)
            (folder / "review/negative/held_yes.mp4").unlink()
            add("review", "yes.mp4", 0)
            with self.assertRaisesRegex(ValueError, "same clip"):
                train(True)


if __name__ == "__main__":
    unittest.main()
