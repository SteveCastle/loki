package tasks

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/stream"
)

var saveOptions = []TaskOption{
	{Name: "mode", Label: "Save Mode", Type: "enum", Choices: []string{"replace", "alongside", "folder"}, Default: "alongside", Description: "replace: overwrite original file, alongside: save next to original with suffix, folder: save to a specific directory"},
	{Name: "suffix", Label: "Filename Suffix", Type: "string", Default: "_output", Description: "Suffix added before extension (alongside mode). e.g. _edited produces video_edited.mp4"},
	{Name: "folder", Label: "Output Folder", Type: "string", Path: PathFolder, Description: "Destination folder (folder mode only)"},
}

func saveTask(j *jobqueue.Job, q *jobqueue.Queue, mu *sync.Mutex) error {
	opts := ParseOptions(j, saveOptions)
	mode, _ := opts["mode"].(string)
	if mode == "" {
		mode = "alongside"
	}
	suffix, _ := opts["suffix"].(string)
	if suffix == "" && mode == "alongside" {
		suffix = "_output"
	}
	folder, _ := opts["folder"].(string)

	if mode == "folder" && folder == "" {
		q.PushJobStdout(j.ID, "save: no output folder specified")
		q.ErrorJob(j.ID)
		return fmt.Errorf("output folder required for folder mode")
	}

	raw := strings.TrimSpace(j.Input)
	if raw == "" {
		q.PushJobStdout(j.ID, "save: no input files")
		q.CompleteJob(j.ID)
		return nil
	}
	files := parseInputPaths(raw)

	if len(files) == 0 {
		q.PushJobStdout(j.ID, "save: no files to save")
		q.CompleteJob(j.ID)
		return nil
	}

	// Build a map from output path -> original source path so we can
	// recover the original filename for "replace" mode.
	sourceMap := q.GetSourceMap(j.ID)

	saved := 0
	skipped := 0
	var savedPaths []string
	for _, src := range files {
		select {
		case <-j.Ctx.Done():
			q.PushJobStdout(j.ID, "save: task canceled")
			q.ErrorJob(j.ID)
			return j.Ctx.Err()
		default:
		}

		if _, err := os.Stat(src); os.IsNotExist(err) {
			q.PushJobStdout(j.ID, fmt.Sprintf("save: file not found, skipping: %s", src))
			skipped++
			continue
		}

		// Recover the original source path. The sourceMap tracks which
		// original file produced each output through the chain.
		originalPath := sourceMap[src]
		if originalPath == "" {
			// No source tracking — derive original dir from temp path
			originalPath = src
		}
		originalDir := stripLokiTemp(originalPath)
		originalExt := filepath.Ext(originalPath)
		originalName := strings.TrimSuffix(filepath.Base(originalPath), originalExt)

		// The processed file may have a different extension (e.g. converted .webm -> .mp4)
		processedExt := filepath.Ext(src)

		var destPath string
		switch mode {
		case "replace":
			// Overwrite the original file with the processed version.
			destPath = filepath.Join(originalDir, originalName+processedExt)

		case "folder":
			// Save into the specified folder, using the original name + suffix.
			if err := os.MkdirAll(folder, 0755); err != nil {
				q.PushJobStdout(j.ID, fmt.Sprintf("save: failed to create folder %s: %v", folder, err))
				continue
			}
			destPath = filepath.Join(folder, originalName+suffix+processedExt)

		default: // "alongside"
			// Save next to the original with a suffix.
			destPath = filepath.Join(originalDir, originalName+suffix+processedExt)
		}

		if err := os.MkdirAll(filepath.Dir(destPath), 0755); err != nil {
			q.PushJobStdout(j.ID, fmt.Sprintf("save: failed to create directory: %v", err))
			continue
		}

		// For alongside and folder modes, avoid clobbering existing files.
		if mode != "replace" {
			if _, err := os.Stat(destPath); err == nil {
				destPath = resolveConflict(destPath)
			}
		}

		if err := moveFile(src, destPath); err != nil {
			q.PushJobStdout(j.ID, fmt.Sprintf("save: failed %s -> %s: %v", filepath.Base(src), destPath, err))
			continue
		}

		q.PushJobStdout(j.ID, fmt.Sprintf("save: %s -> %s", filepath.Base(src), destPath))
		q.RegisterOutputFile(j.ID, destPath)
		savedPaths = append(savedPaths, destPath)
		saved++
	}

	if j.WorkflowID != "" {
		cleanupWorkflowTempDirs(q, j.WorkflowID)
	}

	// Notify clients about saved files.
	if mode == "replace" {
		broadcastMediaUpdated(j.ID, savedPaths)
	} else {
		broadcastMediaCreated(j.ID, savedPaths)
	}

	q.PushJobStdout(j.ID, fmt.Sprintf("save: done — %d saved, %d skipped", saved, skipped))
	q.CompleteJob(j.ID)
	return nil
}

// broadcastMediaUpdated tells clients a job overwrote these files in place
// (e.g. save in replace mode), so they drop cached previews and reload the
// file if it is the one on screen. jobId lets the client attach the change
// to that job's toast.
func broadcastMediaUpdated(jobID string, paths []string) {
	broadcastMediaChange("media-updated", jobID, paths)
}

// broadcastMetadataUpdated tells clients a job stored new metadata (a field
// of the media row, e.g. an image transcript) for one item, so a panel
// showing it refreshes as each item finishes rather than when the job ends.
// The file itself is unchanged: no preview reload, nothing announced.
func broadcastMetadataUpdated(jobID, path, field string) {
	payload, _ := json.Marshal(map[string]any{"jobId": jobID, "paths": []string{path}, "fields": []string{field}})
	stream.Broadcast(stream.Message{Type: "metadata-updated", Msg: string(payload)})
}

// broadcastMediaCreated tells clients a job wrote these new files (save
// alongside/folder, a terminal AI step). Clients announce them on the job's
// completion toast, and only move the user's view when the viewer's "Jump To
// New Job Output" setting is on.
func broadcastMediaCreated(jobID string, paths []string) {
	broadcastMediaChange("media-created", jobID, paths)
}

func broadcastMediaChange(event, jobID string, paths []string) {
	if len(paths) == 0 {
		return
	}
	payload, _ := json.Marshal(map[string]any{"jobId": jobID, "paths": paths})
	stream.Broadcast(stream.Message{Type: event, Msg: string(payload)})
}

// stripLokiTemp removes the .loki-temp/<jobID>/ segment from a path,
// returning the original source directory.
func stripLokiTemp(path string) string {
	dir := filepath.Dir(path)
	parts := strings.Split(filepath.ToSlash(dir), "/")
	for i, part := range parts {
		if part == ".loki-temp" && i+1 < len(parts) {
			cleaned := strings.Join(append(parts[:i], parts[i+2:]...), "/")
			return filepath.FromSlash(cleaned)
		}
	}
	return dir
}

// resolveConflict appends _1, _2, etc. to avoid overwriting an existing file.
func resolveConflict(path string) string {
	dir := filepath.Dir(path)
	ext := filepath.Ext(path)
	name := strings.TrimSuffix(filepath.Base(path), ext)
	for i := 1; i < 1000; i++ {
		candidate := filepath.Join(dir, fmt.Sprintf("%s_%d%s", name, i, ext))
		if _, err := os.Stat(candidate); os.IsNotExist(err) {
			return candidate
		}
	}
	return path
}

// moveFile moves src to dst. os.Rename is tried first (atomic, same volume);
// it cannot cross volumes — on Windows every drive letter is one ("The system
// cannot move the file to a different disk drive"), on Unix it's EXDEV — so on
// failure the file is copied to a temp name beside dst, flushed, renamed into
// place, and only then is src removed. dst never appears half-written, and if
// src can't be removed afterwards (held open by a player, say) the copy is
// undone so the file exists in exactly one place and the caller can report
// the failure without the library and the disk disagreeing.
func moveFile(src, dst string) error {
	renameErr := os.Rename(src, dst)
	if renameErr == nil {
		return nil
	}
	st, err := os.Stat(src)
	if err != nil || st.IsDir() {
		return renameErr
	}

	tmp := dst + ".loki-moving"
	if err := copyFileTo(src, tmp, st); err != nil {
		os.Remove(tmp)
		return fmt.Errorf("copy fallback after rename failed (%v): %w", renameErr, err)
	}
	if err := os.Rename(tmp, dst); err != nil {
		os.Remove(tmp)
		return err
	}
	if err := os.Remove(src); err != nil {
		os.Remove(dst)
		return fmt.Errorf("copied, but could not remove the source (copy undone): %w", err)
	}
	return nil
}

// copyFileTo copies src (whose FileInfo is st) to a new file at dst, synced to
// disk, keeping src's permissions and modification time — the library sorts by
// mtime, so a move must not make old media look new.
func copyFileTo(src, dst string, st os.FileInfo) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()

	// A leftover temp from an interrupted move is never anyone's data.
	os.Remove(dst)
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, st.Mode().Perm())
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	if err := out.Sync(); err != nil {
		out.Close()
		return err
	}
	if err := out.Close(); err != nil {
		return err
	}
	return os.Chtimes(dst, st.ModTime(), st.ModTime())
}

// cleanupWorkflowTempDirs removes .loki-temp directories for all jobs
// in the given workflow.
func cleanupWorkflowTempDirs(q *jobqueue.Queue, workflowID string) {
	paths := q.GetWorkflowOutputFiles(workflowID)

	seen := make(map[string]bool)
	for _, f := range paths {
		dir := filepath.Dir(f)
		parts := strings.Split(filepath.ToSlash(dir), "/")
		for i, part := range parts {
			if part == ".loki-temp" && i+1 < len(parts) {
				tempRoot := filepath.FromSlash(strings.Join(parts[:i+2], "/"))
				if !seen[tempRoot] {
					seen[tempRoot] = true
					os.RemoveAll(tempRoot)
				}
				break
			}
		}
	}

	for dir := range seen {
		parent := filepath.Dir(dir)
		os.Remove(parent) // Only succeeds if empty
	}
}
