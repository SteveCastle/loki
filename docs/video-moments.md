# Video moment search

## Try it

1. Shift-right-click a video in the library. Use the selection or switch the palette to **Entire library** to cover the matching view. You can also invoke the palette on a tag or category.
2. Choose **Index videos**. The adjacent **Frames + motion** menu controls the frame model, sample rate and clip length. Start with a small selection. The job appears in the media server queue as **Video Embedding**.
3. In **Search by meaning**, set **Search in** to **Video frames**, **Video motion**, or **Frames + motion** and enter a description. You can also change the scope of a visual search chip or a captured region.
4. For a video reference, pause on a frame and Shift-right-click the player. Choose **This frame** or **This motion**. A reference without a timestamp uses the middle of the video. A motion reference covers four seconds around the playhead where possible.
5. Open a timestamped tile to play the original from that position. Separate matches can share a path. No tags or copies of the video are created.

Only videos with library records can be indexed. The task ignores images and audio. You can pause the job, resume partial work, repeat it to pick up new videos, or explicitly rebuild the selected tracks. Changing the sampling rate or window replaces the affected track for those files on the next run. Switching frame models retains the previous model's index. **Clear selected index** removes the chosen tracks for the target files.

## Models

Frame search uses the existing ONNX installation and compute settings. SigLIP 2 supports images and text. DINOv2 supports image references. Motion search uses the Apache-2.0 [Mistral Multimodal Embed model](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) with a pinned revision. Its runtime is installed separately for each server user. In a new environment install [uv](https://docs.astral.sh/uv/) and run the following from the repository root under the server account.

```sh
python scripts/setup-video-moments.py
```

Use `--cpu` to force CPU wheels. The script creates a private Python environment and downloads the model into the Hugging Face cache. Model inference is local and runs offline. If the motion runtime is absent, select **Frames only**. A combined task can save the available frame track and report the unavailable motion track as incomplete.

## Index and query behavior

- The `video-embed` job accepts the standard quoted list of paths or a task query. The [server API](server/openapi.yaml) documents the flags and moment query fields.
- By default, one sequential FFmpeg pass samples a still each second and encodes 16 ordered frames per four-second clip with 50% overlap. A frame-only pass also samples scene cuts. Presentation times are stored in milliseconds. Sampling can miss brief events.
- `video_index_state` holds the path, library metadata, settings and checkpoint per model. `video_frame_embedding` and `video_clip_embedding` hold the ordered vectors. The default settings need about 4.4 MiB per hour of raw int8 vectors, excluding SQLite overhead and thumbnail storage.
- Search scans the selected compressed vectors on disk with cosine scoring. Restrictive AND filters can skip whole sources. The scan does not preload the vectors at startup. Search time scales with the number of included samples.
- Nearby hits are grouped within two seconds. **Refine** examines up to five leading local matches per track. It uses native frames around stills (up to 64) and four frames per second inside motion matches. Remote S3 results keep their indexed timestamps. With both tracks present, reciprocal rank fusion favors agreement and uses the corresponding frame time. Scores are relative ranking signals.
- To add an image model, register its preprocessing and dimensions in `tasks/embedmodels.go` and its files in the model manifest. To change temporal encoders, implement `MomentEncoder` in `media-server/tasks/moment_models.go`, update the factory, readiness check, sampling requirements and installation script, and assign a fresh model ID. Never reuse an ID across incompatible vector spaces. Keep the renderer choices and API docs in sync.
