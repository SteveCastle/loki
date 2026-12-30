package tasks

import (
	"sync"

	"github.com/stevecastle/shrike/features"
	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/storage"
)

// TaskFn is the function signature for task implementations.
type TaskFn func(j *jobqueue.Job, q *jobqueue.Queue, r *sync.Mutex) error

// Task represents a runnable unit bound to the jobqueue.
type Task struct {
	ID      string       `json:"id"`
	Name    string       `json:"name"`
	Options []TaskOption `json:"options"`
	// IO is the task's typed inputs and outputs (ports.go): what a workflow
	// graph can wire into it and take from it.
	IO TaskIO `json:"io"`
	Fn TaskFn `json:"-"`
}

type TaskMap map[string]Task

var tasks = make(TaskMap)

// storageReg holds a reference to the storage registry so tasks can upload to
// the default backend. Set once at startup via SetStorageRegistry.
var storageReg *storage.Registry

// SetStorageRegistry provides the storage registry to the tasks package.
// Must be called before any task that needs storage access runs.
func SetStorageRegistry(r *storage.Registry) {
	storageReg = r
}

func init() {
	// Whenever media rows are deleted (cleanup task, remove task, or any other
	// RemoveItemsFromDB caller), evict the paths from the live vector index so
	// similarity search stops returning deleted items immediately instead of
	// after the next index rebuild.
	media.SetMediaRemovalHook(func(paths []string) {
		for _, p := range paths {
			IndexDelete(p)
			FaceIndexDeletePath(p)
		}
	})

	// Per-item operations: each is a standalone task AND composable with the
	// others into a single per-file pass via the "process" task. All of them
	// share one contract — query/path-list inputs, --overwrite semantics,
	// done/total progress, pause/resume with per-item durability.
	registerBuiltinItemOps()

	// Register built-in tasks
	RegisterTaskIO("wait", "Wait", taskIO(CatOther, nil), nil, waitFn)
	RegisterTaskIO("remove", "Remove Media", TaskIO{Category: CatLibrary, Inputs: ins(filesIn(PortMedia, "items")), Library: true}, nil, removeFromDB)
	RegisterTaskIO("cleanup", "Clean Up Missing Media", taskIO(CatLibrary, nil), cleanupOptions, cleanUpFn)
	RegisterTaskIO("thumbnail-cleanup", "Clean Up Orphaned Thumbnails", taskIO(CatLibrary, nil), thumbnailCleanupOptions, thumbnailCleanupTask)
	RegisterTaskIO("thumbnail-regenerate", "Regenerate Video Thumbnails", libraryIO(PortMedia, PortVideo, PortImage), nil, thumbnailRegenerateTask)
	RegisterTaskIO("autotag", "Auto Tag (ONNX)", libraryIO(PortMedia), itemOpTaskOptions("autotag"), makeItemOpTaskFn("autotag"))
	RegisterTaskIO("embed", "Visual Embedding (ONNX)", libraryIO(PortMedia), itemOpTaskOptions("embed"), makeItemOpTaskFn("embed"))
	RegisterTaskIO(tagConceptCommand, "Train Tag Concept", taskIO(CatInternal, nil), nil, trainTagConceptTask)
	RegisterTaskIO("video-embed", "Video Embedding", libraryIO(PortMedia, PortVideo, PortImage), videoEmbedOptions, videoEmbedTask)
	RegisterTaskIO("describe", "Generate Descriptions", libraryIO(PortMedia), itemOpTaskOptions("describe"), makeItemOpTaskFn("describe"))
	RegisterTaskIO(textCaptureOp, "Capture Text (transcribe and translate image text)", libraryIO(PortImage), itemOpTaskOptions(textCaptureOp), makeItemOpTaskFn(textCaptureOp))
	RegisterTaskIO("transcribe", "Generate Transcripts", libraryIO(PortMedia, PortVideo, PortAudio), itemOpTaskOptions("transcribe"), makeItemOpTaskFn("transcribe"))
	RegisterTaskIO("hash", "Generate Hashes", libraryIO(PortMedia), itemOpTaskOptions("hash"), makeItemOpTaskFn("hash"))
	RegisterTaskIO("dimensions", "Generate Dimensions", libraryIO(PortMedia), itemOpTaskOptions("dimensions"), makeItemOpTaskFn("dimensions"))
	RegisterTaskIO("mtime", "Record Modified Times", libraryIO(PortMedia), itemOpTaskOptions("mtime"), makeItemOpTaskFn("mtime"))
	RegisterTaskIO("process", "Process Media (Combined Ops)", libraryIO(PortMedia), processTaskOptions(), processTask)
	RegisterTaskIO("faces", "Detect Faces (ONNX)", libraryIO(PortMedia), itemOpTaskOptions("faces"), makeItemOpTaskFn("faces"))
	RegisterTaskIO("faces-cluster", "Cluster Faces into People", taskIO(CatLibrary, nil), nil, facesClusterTask)
	RegisterTaskIO("assign-person", "Assign Person to Media", TaskIO{Category: CatLibrary, Inputs: ins(filesIn(PortMedia, "items")), Library: true}, assignPersonOptions, assignPersonTask)

	// Legacy alias: maps --type onto the split-out ops above.
	RegisterTaskIO("metadata", "Generate Metadata (Legacy)", libraryIO(PortMedia), metadataOptions, metadataTask)
	RegisterTaskIO("hls", "HLS Transcode", TaskIO{Category: CatLibrary, Inputs: ins(filesIn(PortVideo, "video")), Outputs: []Port{outEach(PortFile, "playlist")}, Library: true}, hlsOptions, hlsTask)
	RegisterTaskIO("move", "Move Media Files", TaskIO{Category: CatFiles, Inputs: ins(filesIn(PortMedia, "items")), Outputs: []Port{outEach(PortMedia, "moved")}, Library: true}, moveOptions, moveTask)
	// (the folder it splits is its Target Directory option: a folder connector)
	RegisterTaskIO("split-dir", "Split Directory into Subfolders", taskIO(CatFiles, nil, outMany(PortMedia, "moved")), splitDirOptions, splitDirTask)
	// Two deliberately different duplicate tasks: "dedupe" acts (exact byte
	// copies are merged and deleted on the spot); "find-duplicates" only
	// proposes (visually similar items become review groups for the
	// Duplicates panel, where the user decides what to merge).
	RegisterTaskIO("dedupe", "Deduplicate Exact Copies (Merge + Delete)", taskIO(CatLibrary, ins(filesIn(PortMedia, "items"))), dedupeOptions, dedupeTask)
	RegisterTaskIO("find-duplicates", "Find Duplicate Candidates (Review Only)", taskIO(CatLibrary, ins(filesIn(PortMedia, "items"))), findDuplicatesOptions, findDuplicatesTask)
	RegisterTaskIO("merge-duplicates", "Merge All Duplicate Groups (Accept Review)", taskIO(CatLibrary, nil), mergeDuplicatesOptions, mergeDuplicatesTask)
	RegisterTaskIO("ingest", "Ingest Media Files", TaskIO{Category: CatLibrary, Inputs: ins(ingestIn), Outputs: []Port{outMany(PortMedia, "items")}, Library: true}, ingestOptions, ingestTask)
	RegisterTaskIO("lora-dataset", "Create LoRA Dataset", taskIO(CatFiles, ins(filesIn(PortMedia, "items")), outMany(PortImage, "images")), loraDatasetOptions, loraDatasetTask)

	// Host resolvers. Each entry maps a task command to its concurrency
	// bucket so jobqueue can rate-limit work per resource. Tasks without
	// an entry fall through to ResolveHost's "localhost" default. Adding a
	// new vision-using task is one line: route it through InferenceHost.
	visionHost := func(string) string { return InferenceHost() }
	// Auto-tagging is a local ONNX task with its own concurrency bucket — like
	// embed, it parallelizes internally and must not share the LLM cap.
	RegisterHostResolver("autotag", func(string) string { return HostBucketAutotag })
	RegisterHostResolver("metadata", visionHost)
	// The split-out LLM-vision ops share the inference cap, exactly as their
	// former metadata-task selves did. Transcription also historically ran
	// under the metadata task's inference bucket, so it keeps that behavior.
	RegisterHostResolver("describe", visionHost)
	RegisterHostResolver(textCaptureOp, visionHost)
	// The Transform flow's Enhance rewrite: one text-model run, queued like a describe.
	RegisterHostResolver(enhancePromptCommand, visionHost)
	// The workflow graph's text nodes: the same text-model runs.
	RegisterHostResolver(promptEnhanceCommand, visionHost)
	RegisterHostResolver(generateTextCommand, visionHost)
	// The graph's judge: a text-model run that looks at pictures.
	RegisterHostResolver(judgeCommand, visionHost)
	RegisterHostResolver("transcribe", visionHost)
	// A combined job may include LLM ops, so it conservatively takes the
	// inference bucket (a hash-only combined run parking there is harmless).
	RegisterHostResolver("process", visionHost)
	// Embedding is a local ONNX task with its own concurrency bucket — it must
	// not share the LLM inference cap (it parallelizes internally instead).
	RegisterHostResolver("embed", func(string) string { return HostBucketEmbed })
	RegisterHostResolver(tagConceptCommand, func(string) string { return HostBucketEmbed })
	RegisterHostResolver("video-embed", func(string) string { return HostBucketEmbed })
	// Duplicate-candidate discovery reads the same vectors an embed job is
	// still writing, so it shares the embed bucket: never concurrent with an
	// embedding run (or with itself), and never in the LLM inference cap.
	RegisterHostResolver("find-duplicates", func(string) string { return HostBucketEmbed })
	// Bulk-accepting groups deletes files and rewrites the same rows the
	// scan reads; keep it in the same bucket so the two never overlap.
	RegisterHostResolver("merge-duplicates", func(string) string { return HostBucketEmbed })
	// Face scanning is a local ONNX task with its own concurrency bucket — like
	// embed/autotag, it parallelizes internally via its worker pool. Clustering
	// shares the bucket so a scan and a recluster never run concurrently.
	RegisterHostResolver("faces", func(string) string { return HostBucketFaces })
	RegisterHostResolver("faces-cluster", func(string) string { return HostBucketFaces })
	// Bulk person assignment scans unscanned items on the fly (same ONNX
	// pipeline as a face scan), so it shares the faces bucket rather than
	// racing a scan or recluster.
	RegisterHostResolver("assign-person", func(string) string { return HostBucketFaces })
	RegisterHostResolver("ingest", urlHostResolver)
	// The loki-retouch / loki-reshoot diffusion engines each take ~20 GB of
	// VRAM: all of them share ONE bucket (one at a time, across tasks) and
	// never run alongside another local model workload (see ResolveResources).
	// 4kify is the deprecated alias of retouch.
	gpuDiffusion := func(string) string { return HostBucketGPUDiffusion }
	RegisterHostResolver("retouch", gpuDiffusion)
	RegisterHostResolver("reshoot", gpuDiffusion)
	RegisterHostResolver(upscaleCommand, gpuDiffusion)
	RegisterHostResolver(fixFacesCommand, gpuDiffusion)
	RegisterHostResolver("train-lora", gpuDiffusion)
	RegisterHostResolver("dream", gpuDiffusion)
	RegisterHostResolver("4kify", gpuDiffusion)
	// Splat training holds the GPU for minutes too; it shares the bucket so
	// it never contends with a diffusion run for VRAM.
	RegisterHostResolver("splat", gpuDiffusion)
	// Roto tracking holds ~5 GB of VRAM for minutes: never beside a diffusion run.
	RegisterHostResolver("scene-track", gpuDiffusion)
	// A Recolour's base coat runs SAM: never beside a diffusion run for VRAM.
	RegisterHostResolver("scene-recolour", gpuDiffusion)

	RegisterTaskIO("ffmpeg", "ffmpeg", ffmpegIO(PortMedia, PortMedia), ffmpegCustomOptions, ffmpegTask)
	RegisterTaskIO("ffmpeg-scale", "FFmpeg Scale", ffmpegIO(PortMedia, PortMedia), ffmpegScaleOptions, ffmpegScaleTask)
	RegisterTaskIO("ffmpeg-convert", "FFmpeg Convert", ffmpegIO(PortMedia, PortMedia), ffmpegConvertOptions, ffmpegConvertTask)
	RegisterTaskIO("ffmpeg-extract-audio", "FFmpeg Extract Audio", ffmpegIO(PortMedia, PortAudio, PortVideo, PortAudio), ffmpegExtractAudioOptions, ffmpegExtractAudioTask)
	RegisterTaskIO("ffmpeg-extract-audio-clip", "FFmpeg Extract Audio Clip", ffmpegIO(PortMedia, PortAudio, PortVideo, PortAudio), ffmpegExtractAudioClipOptions, ffmpegExtractAudioClipTask)
	RegisterTaskIO("ffmpeg-screenshot", "FFmpeg Screenshot", ffmpegIO(PortVideo, PortImage), ffmpegScreenshotOptions, ffmpegScreenshotTask)
	RegisterTaskIO("ffmpeg-thumbnail", "FFmpeg Thumbnail", ffmpegIO(PortVideo, PortImage), ffmpegThumbnailOptions, ffmpegThumbnailTask)
	RegisterTaskIO("ffmpeg-reverse", "FFmpeg Reverse", ffmpegIO(PortVideo, PortVideo), nil, ffmpegReverseTask)
	RegisterTaskIO("ffmpeg-speed", "FFmpeg Speed", ffmpegIO(PortVideo, PortVideo), ffmpegSpeedOptions, ffmpegSpeedTask)
	RegisterTaskIO("ffmpeg-grayscale", "FFmpeg Grayscale", ffmpegIO(PortMedia, PortMedia, PortImage, PortVideo), nil, ffmpegGrayscaleTask)
	RegisterTaskIO("ffmpeg-blur", "FFmpeg Blur", ffmpegIO(PortMedia, PortMedia, PortImage, PortVideo), ffmpegBlurOptions, ffmpegBlurTask)
	RegisterTaskIO("ffmpeg-resize", "FFmpeg Resize", ffmpegIO(PortMedia, PortMedia, PortImage, PortVideo), ffmpegResizeOptions, ffmpegResizeTask)
	RegisterTaskIO("ffmpeg-crop", "FFmpeg Crop", ffmpegIO(PortMedia, PortMedia, PortImage, PortVideo), ffmpegCropOptions, ffmpegCropTask)
	RegisterTaskIO("ffmpeg-rotate", "FFmpeg Rotate", ffmpegIO(PortMedia, PortMedia, PortImage, PortVideo), ffmpegRotateOptions, ffmpegRotateTask)
	RegisterTaskIO("retouch", "Retouch (AI image edit)", retouchIO, retouchOptions, retouchTask)
	RegisterTaskIO("reshoot", "Reshoot (AI video)", reshootIO, reshootOptions, reshootTask)
	RegisterTaskIO(upscaleCommand, "Upscale Video (AI, to 4K)", upscaleIO, upscaleOptions, upscaleTask)
	RegisterTaskIO(fixFacesCommand, "Fix Faces and Eyes (AI video)", fixFacesIO, fixFacesOptions, fixFacesTask)
	RegisterTaskIO("train-lora", "Train LoRA (MOSS-Image)", taskIO(CatGenerate, ins(filesIn(PortImage, "images")), out(PortFile, "lora")), trainLoraOptions, trainLoraTask)
	// Text-to-image ships only in builds made with `-tags dream` (features.Dream).
	if features.Dream {
		RegisterTaskIO("dream", "Dream (AI image from a prompt)", dreamIO, dreamOptions, dreamTask)
	}
	RegisterTaskIO("splat", "Gaussian Splat (3D scene)", taskIO(CatGenerate, ins(filesIn(PortMedia, "video or photos", PortVideo, PortImage)), out(PortFile, "splat")), splatOptions, splatTask)
	RegisterTaskIO("scene-render", "Render Scene", internalIO, sceneRenderOptions, sceneRenderTask)
	RegisterTaskIO("scene-lock", "Lock Scene Motion Edges", internalIO, sceneLockOptions, sceneLockTask)
	RegisterTaskIO("scene-heal-merge", "Merge Healed Scene Seam", internalIO, sceneHealMergeOptions, sceneHealMergeTask)
	RegisterTaskIO("scene-track", "Track Scene Roto", internalIO, sceneTrackOptions, sceneTrackTask)
	RegisterTaskIO("scene-recolour", "Recolour Scene Base Coat", internalIO, sceneRecolourOptions, sceneRecolourTask)
	// Deprecated alias of retouch --preset 4kify|4kify-phone (saved workflows).
	RegisterTaskIO("4kify", "4K Upscale + Outpaint", taskIO(CatInternal, ins(filesIn(PortMedia, "images", PortImage, PortVideo)), outEach(PortImage, "image")), fourKifyOptions, fourKifyTask)
	RegisterTaskIO("ffmpeg-caption", "FFmpeg Caption", taskIO(CatFFmpeg, ins(filesIn(PortVideo, "video"), textIn("text", "caption")), outEach(PortVideo, "video")), ffmpegCaptionOptions, ffmpegCaptionTask)
	RegisterTaskIO("ffmpeg-thumbsheet", "FFmpeg Thumbnail Sheet", ffmpegIO(PortVideo, PortImage), ffmpegThumbSheetOptions, ffmpegThumbSheetTask)

	RegisterTaskIO(enhancePromptCommand, "Enhance Prompt", internalIO, nil, enhancePromptTask)
	RegisterTaskIO(promptEnhanceCommand, "Enhance Prompt", promptEnhanceIO, promptEnhanceOptions, promptEnhanceTask)
	RegisterTaskIO(generateTextCommand, "Generate Text", generateTextIO, generateTextOptions, generateTextTask)
	RegisterTaskIO(judgeCommand, "Judge (retry on fail)", judgeIO, judgeOptions, judgeTask)
	RegisterTaskIO(videoFramesCommand, "Split into Frames (video or gif)", videoFramesIO, videoFramesOptions, videoFramesTask)
	RegisterTaskIO(framesToVideoCommand, "Frames to Video", framesToVideoIO, framesToVideoOptions, framesToVideoTask)
	RegisterTaskIO(audioWindowCommand, "Audio Window (cut a range of a track)", audioWindowIO, audioWindowOptions, audioWindowTask)
	RegisterTaskIO(joinVideosCommand, "Join Videos (one after another)", joinVideosIO, joinVideosOptions, joinVideosTask)
	RegisterTaskIO("save", "Save File", taskIO(CatFiles, ins(filesIn(PortFile, "files")), outEach(PortFile, "saved")), saveOptions, saveTask)
}

// RegisterTaskIO registers a task with its typed inputs and outputs. This is
// how every built-in task is declared: the ports are part of the declaration,
// so the workflow graph always knows what a task reads and produces.
func RegisterTaskIO(id, name string, io TaskIO, options []TaskOption, fn TaskFn) {
	options = pathOptions(io, options)
	tasks[id] = Task{
		ID:      id,
		Name:    name,
		Options: options,
		IO:      io,
		Fn:      fn,
	}
}

// RegisterTask registers a task without a declaration: it gets a raw input
// and a file output (genericIO). Prefer RegisterTaskIO.
func RegisterTask(id, name string, options []TaskOption, fn TaskFn) {
	RegisterTaskIO(id, name, genericIO(), options, fn)
}

// GetTask returns one registered task.
func GetTask(id string) (Task, bool) {
	t, ok := tasks[id]
	return t, ok
}

// pathOptions marks the options a declared input port fills as the file or
// folder options they are (TaskOption.Path), so the port and the option are
// one thing everywhere: one connector, one field with a Browse button.
func pathOptions(io TaskIO, options []TaskOption) []TaskOption {
	var out []TaskOption
	for _, p := range io.Inputs {
		if p.Name == PrimaryPort || !isFileType(p.Type) {
			continue
		}
		for i, o := range options {
			if o.Name != p.Name || o.Path != "" || (o.Type != "string" && o.Type != "") {
				continue
			}
			if out == nil {
				out = append([]TaskOption{}, options...)
			}
			switch {
			case p.Type == PortFolder:
				out[i].Path = PathFolder
			case p.Multi:
				out[i].Path = PathFiles
			default:
				out[i].Path = PathFile
			}
			if p.Type != PortFolder {
				out[i].Kinds = p.AcceptedKinds()
			}
		}
	}
	if out == nil {
		return options
	}
	return out
}

// internalIO: steps other features queue for themselves, not for graphs.
var internalIO = taskIO(CatInternal, ins(rawIn("input")), outEach(PortFile, "output"))

// ingestIn: what an ingest reads: files, folders to scan, or URLs to fetch.
var ingestIn = Port{Name: PrimaryPort, Label: "paths or URLs", Type: PortFile, Multi: true,
	Accepts: []string{PortImage, PortVideo, PortAudio, PortFile, PortFolder, PortText}}

// retouchIO: pictures in (a video gives one frame), one edited picture each.
var retouchIO = taskIO(CatGenerate,
	ins(
		filesIn(PortMedia, "images", PortImage, PortVideo),
		optFiles("refs", "references", PortImage),
		textIn("prompt", "prompt"),
	),
	outEach(PortImage, "image"))

// reshootIO: every input file is a reference of ONE video; the tracks and the
// prompt are separate connectors.
var reshootIO = taskIO(CatGenerate,
	ins(
		filesIn(PortMedia, "references"),
		textIn("prompt", "prompt"),
		optFile("soundtrack", "sound track", PortAudio, PortAudio, PortVideo),
		optFile("motiontrack", "motion track", PortVideo),
	),
	out(PortVideo, "video"))

// dreamIO: text to image; input pictures are reimagined one by one.
var dreamIO = taskIO(CatGenerate,
	ins(
		filesIn(PortImage, "images"),
		textIn("prompt", "prompt"),
		optFile("mask", "mask", PortImage),
	),
	// one picture per input picture (one with none), times Count
	Port{Name: "output", Label: "image", Type: PortImage, Count: CountEach, CountOption: "count"})

func GetTasks() TaskMap {
	return tasks
}

// gracefulPauseTasks are the tasks whose item loops poll PauseRequested
// between SHORT items (a file, a hash, an embedding), so a pause lands within
// moments and keeps the in-flight item's work. Every other task — long GPU
// runs (reshoot, retouch, dream, splat, scene-*), single-shot tasks — has no
// usable pause point, so pausing stops the run immediately and the job
// restarts its interrupted item on resume. Add a task here only when its loop
// really polls PauseRequested per item.
var gracefulPauseTasks = map[string]bool{
	"cleanup": true, "thumbnail-cleanup": true, "thumbnail-regenerate": true,
	"autotag": true, "embed": true, "describe": true, "transcribe": true, textCaptureOp: true,
	"hash": true, "dimensions": true, "mtime": true, "process": true, "faces": true,
	"assign-person": true, "metadata": true, "hls": true, "move": true,
	"split-dir": true, "dedupe": true, "find-duplicates": true,
	"merge-duplicates": true, "lora-dataset": true,
	// train-lora polls PauseRequested every 2 s and has loki-tune checkpoint and exit (resume continues from it)
	"train-lora": true,
	"ffmpeg":     true, "ffmpeg-scale": true, "ffmpeg-convert": true,
	"ffmpeg-extract-audio": true, "ffmpeg-extract-audio-clip": true,
	"ffmpeg-screenshot": true, "ffmpeg-thumbnail": true, "ffmpeg-reverse": true,
	"ffmpeg-speed": true, "ffmpeg-grayscale": true, "ffmpeg-blur": true,
	"ffmpeg-resize": true, "ffmpeg-crop": true, "ffmpeg-rotate": true,
	"ffmpeg-caption": true, "ffmpeg-thumbsheet": true,
	audioWindowCommand: true, videoFramesCommand: true,
}

// PausesGracefully reports whether a pause of a running job with this command
// waits for the next item boundary (true) or stops the run now (false).
func PausesGracefully(command string) bool {
	return gracefulPauseTasks[command]
}
