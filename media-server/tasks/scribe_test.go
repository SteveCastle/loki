package tasks

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestScribeLogKey(t *testing.T) {
	for _, p := range []string{`C:\Users\x\media\Cat.JPG`, `C:\Users\x\media\cat.jpg`, "/job/in/0/cat.jpg", "cat.jpg"} {
		if got := scribeLogKey(p); got != "cat.jpg" {
			t.Errorf("scribeLogKey(%q) = %q; want cat.jpg", p, got)
		}
	}
}

func TestRemoteScribeArgsKeepsModelFilesHome(t *testing.T) {
	dir := t.TempDir()
	// an LM Studio layout: <dir>/models/<publisher>/<repo>/<file>
	model := dir + "/models/pub/repo/m.gguf"
	mustWrite(t, model)
	other := dir + "/elsewhere/x.gguf"
	mustWrite(t, other)
	got := remoteScribeArgs([]string{"--json", "--model", model, "--mmproj", other, "-p", "hi", "img.jpg"})
	if got[2] != "pub/repo/m.gguf" || got[4] != "x.gguf" {
		t.Errorf("remoteScribeArgs = %v", got)
	}
	if got[6] != "hi" || got[7] != "img.jpg" {
		t.Errorf("other args changed: %v", got)
	}
	// a repo with one folder per quant: <dir>/models/<publisher>/<repo>/<QUANT>/<file>
	q := dir + "/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
	mustWrite(t, q)
	if got := remoteScribeArgs([]string{"--model", q}); got[1] != "unsloth/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" {
		t.Errorf("quant folder model = %q", got[1])
	}
}

// TestLocalTextModelsQuantFolders: a Qwen4 repo with its quant in a folder and
// its projector one level up is listed as a supported model with vision, by
// its publisher/repo/QUANT/file spec, with the size of both split parts.
func TestLocalTextModelsQuantFolders(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("LOKI_MODELS", dir)
	repo := filepath.Join(dir, "unsloth", "Qwen4-35B-A3B-GGUF")
	writeGGUF(t, filepath.Join(repo, "UD-Q3_K_XL", "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"), "qwen4exp")
	mustWrite(t, filepath.Join(repo, "UD-Q3_K_XL", "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"))
	mustWrite(t, filepath.Join(repo, "mmproj-F16.gguf"))
	writeGGUF(t, filepath.Join(repo, "MTP", "mtp-Qwen4-35B-A3B-Q8_0.gguf"), "qwen4exp")
	var found []TextModel
	for _, m := range LocalTextModels() {
		if strings.HasPrefix(m.Path, dir) {
			found = append(found, m)
		}
	}
	if len(found) != 1 {
		t.Fatalf("found %+v; want the one model (no second part, no MTP head)", found)
	}
	m := found[0]
	if m.Spec != "unsloth/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" || !m.Supported || m.Family != "Qwen4" || !m.Vision {
		t.Errorf("model = %+v", m)
	}
	if st, _ := os.Stat(m.Path); m.SizeBytes <= st.Size() {
		t.Errorf("size %d should count both parts", m.SizeBytes)
	}
}

// writeGGUF writes a minimal GGUF header naming the architecture.
func writeGGUF(t *testing.T, p, arch string) {
	t.Helper()
	var b []byte
	le := func(v uint64, n int) {
		for i := range n {
			b = append(b, byte(v>>(8*i)))
		}
	}
	b = append(b, "GGUF"...)
	le(3, 4) // version
	le(0, 8) // tensors
	le(1, 8) // keys
	key := "general.architecture"
	le(uint64(len(key)), 8)
	b = append(b, key...)
	le(8, 4) // string
	le(uint64(len(arch)), 8)
	b = append(b, arch...)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

func mustWrite(t *testing.T, p string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestSplitShard(t *testing.T) {
	for name, want := range map[string]bool{
		"m-00001-of-00002.gguf": false, "m-00002-of-00002.gguf": true, "m-00010-of-00012.gguf": true, "m-q4_k_m.gguf": false,
	} {
		if got := splitShard.MatchString(name); got != want {
			t.Errorf("splitShard(%q) = %v; want %v", name, got, want)
		}
	}
}
