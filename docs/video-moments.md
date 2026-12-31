# Video moment search

## Try it

1. Shift-right-click a file. Ctrl-click adds or removes individual items. Shift-right-click a second item to include the range between them. The palette also offers **Entire library** for the current view.
2. Under **Index**, pick a mode and choose **Start indexing**. Indexing runs in the server queue. **Generate missing transcripts** is off by default.
3. In **Search by meaning**, choose the same mode and type a description. Existing tags and filters still apply.

| Mode | What gets indexed | What you can find |
| --- | --- | --- |
| **Everything** | Photos, one thumbnail per video, video frames, motion and existing timed speech | Photos and timestamped video results together |
| **Photo** | Photos and one thumbnail per video | A fast whole-file match |
| **Video** | Frames, motion and existing timed speech | Moments that open at the matched time |

For a narrower search or indexing job, open **Video** and its options. Choose **Speech only** for dialogue, **Visuals only** to leave out speech, or **Frames only** or **Motion only**. Image references use visual matches. To search from a specific point, pause and Shift-right-click the player, then choose **This frame** or **This motion**. A reference without a timestamp uses the middle of the video.

For a single still image, **Everything** ranks photos and compatible video frames together by visual similarity. A motion match contributes its strongest indexed frame in that same space. Results with no comparable frame come last and carry a **Motion** or **Alternate frame** label. Other mixed searches combine rankings. A video’s poster is omitted when a moment from the same video is selected. General Video searches can use the photo index if no eligible moments are available. A **Photo match** badge identifies these whole-video results. Only a timestamp badge indicates a specific matching moment.

## Manage one video

Open **Metadata → Embeddings → Video moments**. Each row shows the model, sample count, last indexed timestamp, vector dimensions and estimated vector storage. The size excludes database overhead and transcript text.

| Track | Each sample represents |
| --- | --- |
| Frames | An image at a timestamp. Each indexed image model has a separate row. |
| Motion | An overlapping clip with the displayed window length. |
| Speech | A timestamped transcript cue. |

**Generate** uses your saved indexing settings. **Regenerate** rebuilds just that row using its existing sampling settings. **Resume** continues an interrupted visual track when the video is unchanged. **Outdated** means the video’s recorded size or modification time has changed. **Clear** asks for confirmation and removes only that track’s index. This preserves the source video, poster, face data, tags, transcript and subtitles. Feedback that references the removed samples may need to be selected again.

Speech uses existing timed captions first. If the library has no transcript, enable **Transcribe if missing** to generate speech locally when no subtitle source is available. Follow the task in **Jobs**. The panel refreshes on completion.

## Teach search from a tag

1. Connect to the media server as an administrator. Open **Edit Tag** and select **Train concept**. Choose **Photo** or **Video**. A mixed tag can have one model of each kind.
2. Use all eligible matches, deselect individual examples, or clear the selection and choose a subset. For photos, index the images with the multimodal photo model first. Training reads their existing vectors. Video training reads four seconds of the original at each tagged time, or the middle for an untimed tag. At the start or end of a video the window shifts inward.
3. Review the random non-matches from other tags in the same category. You can change the count, reshuffle, browse by sibling tag and add or remove examples. Any source with the target tag is excluded, including other moments in that video.
4. Confirm a unique phrase such as **hand wave**. Video training includes a linear classifier and, by default, five extra overlapping windows for temporal refinement. Start training and follow the log in the dialog or Jobs.
5. After publication, enter the phrase in **Search by meaning** using the corresponding mode or **Everything**. Existing compatible indexes work immediately. For timestamped video results, index videos with motion enabled.

To retrain, return to the same tag and mode. The last submitted choices are saved per library and tag name. **Use all** includes newly eligible matches the next time you train. Explicit picks and negatives stay fixed until edited. Stale picks must be removed or selected again. Editing a tag never starts a training job. A failed run leaves the previous classifier in service.

Video training skips inaccessible sources and clips that fail to decode. Other timestamps in the same video can still contribute. The job log identifies skipped inputs and reports usable counts for each class. Training requires at least one usable positive and one usable negative. Skips leave your saved selections intact so a future run can retry repaired files.

Search phrases are shared across the server's libraries and unique within each mode. The same phrase can have a Photo model and a Video model. The models live in the server account's `photo-concepts/` and `video-concepts/` directories, with private selections in each `selections/` subdirectory. The first successful training fixes the phrase. A phrase already owned by another tag or an existing script model must be changed before starting.

## Manage search concepts

Open **Config → Concepts** on the media server to filter Photo and Video concepts by trigger or linked tag. In the desktop app, **Edit Tag → Search concepts** shows the concepts linked to that tag, with controls for retraining and managing each one.

- **Rename** changes the trigger for the next search. The tag, trained weights and curated examples stay the same. You can use multiple words. Triggers must be unique within each mode, ignoring case and punctuation.
- **Delete** removes the installed model, its saved selection and any installed script example archive. The tag, assignments, media, embeddings and original training folder stay intact. Deleting a shared standalone model removes it from search across libraries.
- Wait for running and queued training jobs to finish before renaming or deleting. Each change takes effect immediately on the server.

## Search with a learned motion

1. Write one distinctive phrase such as `hand wave` in `video-concepts/concept.txt`. Put example clips in `positive/` and `negative/` under the same folder. Use `review/positive/` and `review/negative/` for evaluation on separate recordings.
2. Run `python -B scripts/train-video-concept.py` from the repository root as the server user. Append `--temporal` to also train the temporal classifier. A successful run publishes the model under the server user's data directory in `video-concepts/`. The clips, scores and review labels stay in the training folder. Retraining the same name replaces its published file. Different names coexist.
3. Index the target videos with motion enabled once. Existing compatible motion indexes work without rebuilding. In **Search by meaning**, use **Everything** or **Video** and enter the phrase directly. Results ranked using the classifier show its name next to the timestamp.

The server recognizes whole words regardless of capitalization and prefers the longest matching phrase. A name by itself ranks indexed video clips with the learned linear weights. For an exact concept query with refinement enabled, a trained temporal classifier checks up to eight leading local clips and up to four more just below the linear cutoff. It can reject a linear match or recover a missed one. Offline clips retain their linear decision. In a longer description such as `hand wave outdoors`, the learned motion and the remaining words share the motion query with weights of 65% and 35%. The other indexes still search the full description. A synonym that does not include the trained phrase uses ordinary semantic search.

When a concept has positive and negative training examples, the server uses the trainer's zero decision boundary. A clip must pass each requested positive classifier. Other words, frames and speech can change the ranking among those matches. Whole-file thumbnails cannot substitute for a missing motion match. The badge shows the deciding classifier’s score on a 0–100 scale with a cutoff of 50. The tooltip identifies temporal decisions and shows the original linear score. It is an uncalibrated model score. A prototype trained on positives alone has no learned boundary and only provides a ranking.

Use the context palette to mark a result as a positive or negative example. A compatible Photo frame contributes its indexed image vector, including at time zero. A motion result contributes its original clip interval. Refinement and speech can change where playback starts without changing the sample. If the original sample has disappeared, refresh the search and choose a current example.

You can keep labeling while a concept trains. The current run keeps its original examples. The server combines new labels into one pending job per concept, including corrections made before that job starts. Your latest choice for each example wins. You can close the app after the server accepts the feedback. If you leave the same search open, it refreshes when the latest batch succeeds.

Publication takes effect on the next search. The base encoder stays frozen. Models belong to the server account and are available across its libraries. Remove a published JSON file to disable that concept.

## Speech and previews

- Speech uses the same local Clipstral text encoder as motion search. The server embeds each timed caption, preferring an edited local WebVTT sidecar over the library copy. Rerun indexing after editing sidecars. Unchanged captions are skipped.
- Choose **Video → Options → Include → Speech only** and start indexing to repair missing transcript copies without processing visual tracks. This also works when the speech vectors are already current. Local videos with a timed transcript in only one place get the missing library or WebVTT copy. A conflicting library value and existing subtitle files are preserved. The timed sidecar takes precedence in local search. The transcript panel can display and seek through the library copy when a sidecar is unavailable. Library copies are read-only.
- Enable **Generate missing transcripts** to run local Faster-Whisper on videos without captions. Timed speech is saved in the library before embedding and in a new local VTT file beside the source. A failed file write is logged and can be retried by indexing again. Remote S3 sources keep generated captions in the library. Existing untimed text is preserved. Clearing the speech index keeps the subtitles.
- Hover over a speech result to read the matching phrase. Combined text search favors visual and speech hits at the same point in the same video. Playback starts at the beginning of the matching phrase.

### Video thumbnails

New video previews are silent MP4s up to four seconds long. The standard and large previews fit within 448 pixels on the long edge. The small tier stays at 100 pixels. Each clip centers on its timestamp or the video midpoint and shifts inward near the ends. Opening a search result still jumps to the match.

- To upgrade existing clips, select videos or individual moments, open the context palette with Shift + right-click and choose **Regenerate thumbnails**. The server replaces the standard preview and any existing sizes for each selection. Each replacement is checked before the old file is removed. Updated tiles refresh when the task finishes. The job leaves the search index alone.
- On Windows, choose **Copy thumbnails** and paste into Explorer to collect MP4s. You can select multiple moments from the same video. Paste temporary search previews promptly. Files pasted into a training folder are independent copies.
- A search hit and a saved tag at the same moment can share the same MP4. Saved tags and pins protect it from expiry. By default, cleanup targets search-only previews after 24 hours of inactivity or when the search cache exceeds 1 GiB. See [Thumbnail storage](thumbnail-cache.md) for settings and migration.
- Existing previews are adopted on demand. The legacy directories remain protected from automatic eviction.

Indexing works on library files. You can pause the job, resume partial work, repeat it to pick up new files, or explicitly rebuild selected tracks. Changing the sampling rate or window replaces the affected track on the next run. Switching frame models retains the previous model's index. Clearing an index is available in Video options and affects only the chosen tracks.

## Models

Frame search uses the existing ONNX installation and compute settings. SigLIP 2 supports images and text. DINOv2 supports image references. Motion and speech search use the Apache-2.0 [Mistral Multimodal Embed model](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) with a pinned revision. Its runtime is installed separately for each server user. In a new environment install [uv](https://docs.astral.sh/uv/) and run the following from the repository root under the server account.

```sh
python scripts/setup-video-moments.py
```

Use `--cpu` to force CPU wheels. The script creates a private Python environment and downloads the model into the Hugging Face cache. Model inference is local and runs offline. If the Clipstral runtime is absent, select **Frames only**. A combined task can save the available frame track and report the unavailable motion track as incomplete.

## Index and query behavior

- The `video-embed` job accepts the standard quoted list of paths or a task query. The [server API](server/openapi.yaml) documents the flags and moment query fields.
- By default, one sequential FFmpeg pass samples a still each second and encodes 16 ordered frames per four-second clip with 50% overlap. A frame-only pass also samples scene cuts. Presentation times are stored in milliseconds. Sampling can miss brief events.
- `video_index_state` holds the path, library metadata, settings and checkpoint per model. `video_frame_embedding` and `video_clip_embedding` hold the ordered vectors. Speech uses separate `video_transcript_state` and `video_transcript_embedding` tables with a content digest and timestamped excerpts. Default visual settings need about 4.4 MiB per hour of raw int8 vectors, excluding SQLite overhead and thumbnail storage.
- Search scans the selected compressed vectors on disk with cosine scoring. Restrictive AND filters can skip whole sources. The scan does not preload the vectors at startup. Search time scales with the number of included samples.
- Hits less than two seconds apart are grouped. For motion, the strongest result in a burst keeps its place. Other nearby hits in the same video move down the list based on distance to the nearest higher-ranked pick. The badge still shows the original match strength.
- In the server’s **Config → Search & Faces → Motion search**, set **Nearby match falloff** to the distance in seconds at which matches regain full weight. The default of 18 seconds gives a penalty of about 47% at four seconds, 14% at eight and 2% at twelve. Use a larger value for longer actions or 0 to disable the extra penalty. Save and rerun the search. Each library remembers its own setting.
- **Refine** examines up to five leading local matches per track. It uses native frames around stills (up to 64) and four frames per second inside motion matches. Remote S3 results keep their indexed timestamps. With both tracks present, reciprocal rank fusion favors agreement and uses the corresponding frame time. Scores are relative ranking signals.
- To add an image model, register its preprocessing and dimensions in `tasks/embedmodels.go` and its files in the model manifest. To change temporal encoders, implement `MomentEncoder` in `media-server/tasks/moment_models.go`, update the factory, readiness check, sampling requirements and installation script, and assign a fresh model ID. Never reuse an ID across incompatible vector spaces. Keep the renderer choices and API docs in sync.
