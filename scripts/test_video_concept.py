"""Small offline tests. Run with the moments runtime's Python."""
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

trainer = runpy.run_path(str(Path(__file__).with_name("train-video-concept.py")))


class VideoConceptTests(unittest.TestCase):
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
            add("review", "yes.mp4", 0)
            with self.assertRaisesRegex(ValueError, "same clip"):
                train(True)


if __name__ == "__main__":
    unittest.main()
