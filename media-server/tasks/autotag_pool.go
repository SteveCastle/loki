package tasks

import (
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/stevecastle/shrike/deps"
)

// errUndecodable marks a file no model input could be decoded from: corrupt
// or truncated image bytes (e.g. a cut-off .webp), or a container ffmpeg
// can't pull a frame out of. The batch item ops skip such files rather than
// counting a failure on every run; on-demand single-file callers still
// surface the error.
var errUndecodable = errors.New("undecodable media")

// workerReplyError maps a --serve worker's failure reply to an error: "SKIP
// <msg>" (the file can't be decoded) becomes errUndecodable, "ERR <msg>" a
// plain error. ok is false for any other line, i.e. a result.
func workerReplyError(line string) (err error, ok bool) {
	if msg, found := strings.CutPrefix(line, "SKIP "); found {
		return fmt.Errorf("%w: %s", errUndecodable, msg), true
	}
	if msg, found := strings.CutPrefix(line, "ERR "); found {
		// A worker that predates SKIP reports undecodable files as ERR; map
		// those to the sentinel too so mixed versions behave the same.
		if strings.Contains(msg, "onnxtag: undecodable image") {
			return fmt.Errorf("%w: %s", errUndecodable, msg), true
		}
		return errors.New(msg), true
	}
	return nil, false
}

// classifyViaWorker runs one image through an onnxtag --serve worker using the
// length-framed protocol: the worker replies "OK <n>" followed by n tag lines,
// "SKIP <msg>" for an undecodable file, or "ERR <msg>".
func classifyViaWorker(w *serveWorker, imagePath string) ([]string, error) {
	if err := w.writeLine(imagePath); err != nil {
		return nil, err
	}
	head, ok := w.readLine()
	if !ok {
		return nil, fmt.Errorf("worker died: %s", w.stderrString())
	}
	if rerr, failed := workerReplyError(head); failed {
		return nil, rerr
	}
	countStr, found := strings.CutPrefix(head, "OK ")
	if !found {
		return nil, fmt.Errorf("unexpected response %q", head)
	}
	n, err := strconv.Atoi(strings.TrimSpace(countStr))
	if err != nil {
		return nil, fmt.Errorf("bad tag count %q", countStr)
	}
	tags := make([]string, 0, n)
	for i := 0; i < n; i++ {
		line, ok := w.readLine()
		if !ok {
			return nil, fmt.Errorf("worker died mid-response: %s", w.stderrString())
		}
		tags = append(tags, line)
	}
	return tags, nil
}

// tagsToTagInfos parses the worker's "name:score" lines into TagInfo, dropping
// the score suffix and assigning the "Suggested" category (matching the old
// per-image autotag behavior).
func tagsToTagInfos(tags []string) []TagInfo {
	var out []TagInfo
	for _, t := range tags {
		name := t
		if pos := strings.LastIndex(t, ":"); pos > 0 {
			name = t[:pos]
		}
		name = strings.TrimSpace(name)
		if name == "" {
			continue
		}
		out = append(out, TagInfo{Label: name, Category: "Suggested"})
	}
	return out
}

// depModelPathOrEmpty returns the installed model file path or "" if missing.
func depModelPathOrEmpty(modelID, rel string) string {
	p, _ := deps.ModelPath(modelID, rel)
	return p
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}
