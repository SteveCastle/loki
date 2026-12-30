package tasks

import (
	"context"
	_ "embed"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/stevecastle/shrike/deps"
	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/platform"
)

// The revision is part of the vector space. Give a replacement model a new
// identifier so that existing rows cannot be searched with incompatible vectors.
const (
	MomentMotionModel = "clipstral-1b-bfdaf7bd"
	clipstralRevision = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
	motionSetup       = "Clipstral is unavailable. Run python scripts/setup-video-moments.py on the media server or choose Frames"
)

// MomentEncoder encodes a single embedding space. Each job or search owns
// one handle, makes calls sequentially, and closes the handle when finished.
// Image and Video accept encoded image data only, never paths.
type MomentEncoder interface {
	Image([]byte) ([]float32, error)
	Video([][]byte) ([]float32, error)
	Text(string) ([]float32, error)
	Close()
}

func NewMomentEncoder(ctx context.Context, model string, background bool) (MomentEncoder, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if model == MomentMotionModel {
		if !MomentMotionReady() {
			return nil, errors.New(motionSetup)
		}
		return &clipstralEncoder{ctx: ctx}, nil
	}
	m, ok := EmbedModelByID(model)
	if !ok {
		return nil, fmt.Errorf("unknown video embedding model %q", model)
	}
	var err error
	if background {
		err = EnsureModels(ctx, nil, m.ID)
	} else {
		err = startModelInstalls("video frame model", m.ID)
	}
	if err != nil {
		return nil, err
	}
	path, err := deps.ModelPath(m.ID, m.ImageModelFile)
	if err != nil {
		return nil, err
	}
	if path == "" {
		return nil, fmt.Errorf("missing %s for %s", m.ImageModelFile, m.ID)
	}
	bin := deps.BundledOrEmpty("embed")
	if bin == "" {
		return nil, bundledMissing("embed")
	}
	ortLib, provider := resolveONNXRuntime(EmbedProviderFromConfig())
	_, threads := ResolveEmbedResources()
	return &frameEncoder{ctx: ctx, model: m, process: momentProcess{
		bin: bin, args: buildServeArgs(path, ortLib, m, provider, threads),
		dim: m.Dim, background: background, timeout: OnnxFileTimeout(),
	}}, nil
}

// Both subprocesses use the embed --serve handshake and reply format. Tie
// cancellation to each call, including model startup. A canceled call must
// always discard the process to prevent leftover replies reaching a new caller.
type momentProcess struct {
	bin        string
	args       []string
	background bool
	dim        int
	timeout    time.Duration
	worker     *serveWorker
	cancel     context.CancelFunc
}

func (p *momentProcess) close() {
	if p.worker != nil {
		p.worker.close()
		p.worker = nil
		p.cancel()
	}
}

func (p *momentProcess) encode(ctx context.Context, request string) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if p.timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, p.timeout)
		defer cancel()
	}
	if p.worker == nil {
		procCtx, cancel := context.WithCancel(context.Background())
		stop := context.AfterFunc(ctx, cancel)
		worker, err := startServeWorker(procCtx, p.bin, p.args, p.background)
		stop()
		if err != nil {
			cancel()
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			return nil, err
		}
		p.worker, p.cancel = worker, cancel
	}
	stop := context.AfterFunc(ctx, p.cancel)
	err := p.worker.writeLine(request)
	var line string
	if err == nil {
		var ok bool
		line, ok = p.worker.readLine()
		if !ok {
			err = errors.New("video encoder closed its output")
		}
	}
	if !stop() || ctx.Err() != nil {
		p.close()
		return nil, ctx.Err()
	}
	if err != nil {
		// Wait for the stderr copy goroutine before reading the diagnostic.
		worker := p.worker
		p.close()
		if detail := worker.stderrString(); detail != "" {
			return nil, fmt.Errorf("%w: %.1000s", err, detail)
		}
		return nil, err
	}
	if err, failed := workerReplyError(line); failed {
		return nil, err
	}
	raw, err := base64.StdEncoding.DecodeString(line)
	if err != nil {
		return nil, fmt.Errorf("invalid video encoder reply: %w", err)
	}
	v, err := embedvec.Decode(raw)
	if err != nil {
		return nil, err
	}
	return checkedMomentVector(v, p.dim)
}

func checkedMomentVector(v []float32, dim int) ([]float32, error) {
	if len(v) != dim {
		return nil, fmt.Errorf("video encoder returned %d dimensions, expected %d", len(v), dim)
	}
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	if sum == 0 || math.IsNaN(sum) || math.IsInf(sum, 0) {
		return nil, errors.New("invalid video embedding")
	}
	return embedvec.Normalize(v), nil
}

type frameEncoder struct {
	ctx     context.Context
	model   EmbedModel
	process momentProcess
	scratch string
}

func (f *frameEncoder) Image(data []byte) ([]float32, error) {
	if len(data) == 0 {
		return nil, errors.New("empty frame")
	}
	if err := f.ctx.Err(); err != nil {
		return nil, err
	}
	// Existing embed binaries accept paths. Reuse one private file across the
	// stream, even for precise reranking of dozens of frames during a query.
	if f.scratch == "" {
		tmp, err := os.CreateTemp("", "lowkey-moment-*.jpg")
		if err != nil {
			return nil, err
		}
		f.scratch = tmp.Name()
		if err := tmp.Close(); err != nil {
			return nil, err
		}
	}
	if err := os.WriteFile(f.scratch, data, 0600); err != nil {
		return nil, err
	}
	return f.process.encode(f.ctx, f.scratch)
}
func (f *frameEncoder) Video([][]byte) ([]float32, error) {
	return nil, fmt.Errorf("%s encodes individual frames only", f.model.ID)
}
func (f *frameEncoder) Text(text string) ([]float32, error) {
	if !f.model.Multimodal {
		return nil, fmt.Errorf("%s has no text encoder. Choose SigLIP 2 for text search", f.model.DisplayName)
	}
	v, m, err := TextQueryVector(f.ctx, text)
	if err != nil {
		return nil, err
	}
	if m.ID != f.model.ID {
		return nil, fmt.Errorf("text encoder %s cannot search %s", m.ID, f.model.ID)
	}
	return checkedMomentVector(v, m.Dim)
}
func (f *frameEncoder) Close() {
	f.process.close()
	if f.scratch != "" {
		_ = os.Remove(f.scratch)
		f.scratch = ""
	}
}

//go:embed moment_clipstral.py
var clipstralScript string

func clipstralPaths() (string, string) {
	dir := filepath.Join(platform.GetDataDir(), "runtimes", "moments")
	python := filepath.Join(dir, "bin", "python")
	if runtime.GOOS == "windows" {
		python = filepath.Join(dir, "Scripts", "python.exe")
	}
	hub := os.Getenv("HF_HUB_CACHE")
	if hub == "" {
		hub = os.Getenv("HUGGINGFACE_HUB_CACHE")
	}
	if hub == "" {
		home := os.Getenv("HF_HOME")
		if home == "" {
			cache := os.Getenv("XDG_CACHE_HOME")
			if cache == "" {
				user, _ := os.UserHomeDir()
				cache = filepath.Join(user, ".cache")
			}
			home = filepath.Join(cache, "huggingface")
		}
		hub = filepath.Join(home, "hub")
	}
	return python, filepath.Join(hub, "models--mistralai--Mistral-Multimodal-Embed-1B", "snapshots", clipstralRevision)
}

// MomentMotionReady is a cheap offline check for the status endpoint.
func MomentMotionReady() bool {
	python, dir := clipstralPaths()
	for _, path := range []string{python, filepath.Join(dir, "model.safetensors"), filepath.Join(dir, "modeling_mistral_contrastive.py"), filepath.Join(dir, "tokenizer.json")} {
		if st, err := os.Stat(path); err != nil || !st.Mode().IsRegular() || st.Size() == 0 {
			return false
		}
	}
	return true
}

type clipstralEncoder struct{ ctx context.Context }

func (c *clipstralEncoder) Image(data []byte) ([]float32, error) {
	if len(data) == 0 {
		return nil, errors.New("empty image")
	}
	return c.request("image", data)
}
func (c *clipstralEncoder) Video(frames [][]byte) ([]float32, error) {
	if len(frames) != 16 {
		return nil, fmt.Errorf("Clipstral needs 16 ordered frames, got %d", len(frames))
	}
	for _, frame := range frames {
		if len(frame) == 0 {
			return nil, errors.New("empty video frame")
		}
	}
	return c.request("frames", frames)
}
func (c *clipstralEncoder) Text(text string) ([]float32, error) {
	if strings.TrimSpace(text) == "" {
		return nil, errors.New("empty search text")
	}
	return c.request("text", text)
}
func (c *clipstralEncoder) Close() {} // shared process retires after inactivity

// Keep one copy in VRAM. Queue only one clip per turn so a search can run
// between indexing windows. The gate protects all access, including expiry.
var motionSession = struct {
	gate    chan struct{}
	process *momentProcess
	idle    *time.Timer
}{gate: make(chan struct{}, 1)}

func (c *clipstralEncoder) request(kind string, value any) ([]float32, error) {
	session := &motionSession
	select {
	case session.gate <- struct{}{}:
		defer func() { <-session.gate }()
	case <-c.ctx.Done():
		return nil, c.ctx.Err()
	}
	if err := c.ctx.Err(); err != nil {
		return nil, err
	}
	data, err := json.Marshal(map[string]any{kind: value})
	if err != nil {
		return nil, err
	}
	if session.idle != nil {
		session.idle.Stop()
	}
	if session.process == nil {
		python, snapshot := clipstralPaths()
		session.process = &momentProcess{
			bin: python, args: []string{"-I", "-u", "-c", clipstralScript, snapshot},
			dim: 1024, background: true, timeout: 3 * time.Minute,
		}
	}
	v, err := session.process.encode(c.ctx, string(data))
	var timer *time.Timer
	timer = time.AfterFunc(2*time.Minute, func() {
		session.gate <- struct{}{}
		defer func() { <-session.gate }()
		if session.idle == timer {
			session.process.close()
			session.process = nil
			session.idle = nil
		}
	})
	session.idle = timer
	if err != nil {
		return nil, fmt.Errorf("Clipstral: %w", err)
	}
	return v, nil
}
