# Teach one motion

Aim for **four seconds per clip** with at least two repetitions when possible. Start anywhere in the cycle. Keep the motion visible through the middle. Ordinary videos are fine, with or without sound, in portrait or landscape.

1. Put examples of the motion in [positive](positive/). Try 10–20 clips from different recordings, with some variation in speed, background and viewpoint.
2. Put similar-looking clips without the motion in [negative](negative/). A useful example shows the same person or object doing a different movement. With positives alone the trainer learns a prototype. Add negatives for a trained classifier.
3. Optionally put unseen clips in [review](review/). Use different source recordings from the training set. These clips are scored and never used to fit the classifier.
4. Double-click [train.cmd](train.cmd) on Windows. It runs offline using Lowkey’s existing Clipstral installation. If the first model confuses similar motions, [train-temporal.cmd](train-temporal.cmd) trains both on the same examples.

The trainer takes the middle four seconds of longer files or uses the full shorter clip. It samples and resizes the video, ignores audio and normalizes the vectors. Each file gets one vote within its class. Exact file duplicates count once, and conflicting labels stop training. Source files stay untouched.

## Results

Open `output/scores.csv` and look at the review rows. Higher scores mean a closer match within that model. Scores are ranking values, not probabilities. The training rows help spot unexpected examples. They cannot tell you how well the concept generalizes.

The latest run saves `output/model.json` containing the weights and encoder revision. The trainer keeps Clipstral frozen. It does not update the Lowkey search UI or modify a library. Each training run uses the current folders. Move mislabeled files and rerun to correct them. Unchanged embeddings are reused from `.cache`. This folder’s media, cache and results are ignored by Git.

## What the modes learn

- **Linear** uses the full clip’s 1,024-dimensional Clipstral embedding, which already captures motion. When you include both classes it fits a class-balanced, regularized logistic classifier.
- **Temporal** adds five overlapping half-length windows. It pools their average embedding and the average absolute change across one and two steps. This captures variations over time with less dependence on the starting phase. It does not explicitly count repetitions or learn a fixed sequence of steps.

To train another concept, give it its own folder. Run the following from the repository root, replacing the example path with your own. The first run creates any missing input folders. Append `--temporal` to include the second classifier.

```powershell
python -B scripts/train-video-concept.py --folder "D:\Clips\My motion"
```
