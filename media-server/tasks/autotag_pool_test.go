package tasks

import (
	"errors"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/appconfig"
)

func TestAutotagAppliesToVisualMediaOnly(t *testing.T) {
	applies := itemOps["autotag"].Applies
	if applies == nil {
		t.Fatal("missing extension filter")
	}
	for path, want := range map[string]bool{
		"a.JPG": true, "b.avif": true, "c.M4V": true, "d.mp4": true,
		"a.mp3": false, "b.wav": false, "c.txt": false, "d": false,
	} {
		if got := applies(path); got != want {
			t.Errorf("Applies(%q) = %v, want %v", path, got, want)
		}
	}
}

func TestTagsToTagInfos(t *testing.T) {
	in := []string{"1girl:0.99", "solo:0.87", "  ", "long_hair:0.40", "weird:tag:0.10"}
	got := tagsToTagInfos(in)
	// "weird:tag:0.10" → name is "weird:tag" (LastIndex strips only the score).
	want := []string{"1girl", "solo", "long_hair", "weird:tag"}
	if len(got) != len(want) {
		t.Fatalf("got %d tags, want %d (%+v)", len(got), len(want), got)
	}
	for i, w := range want {
		if got[i].Label != w {
			t.Errorf("tag %d = %q, want %q", i, got[i].Label, w)
		}
		if got[i].Category != "Suggested" {
			t.Errorf("tag %d category = %q, want Suggested", i, got[i].Category)
		}
	}
}

func TestResolveAutotagResourcesIndependentFromEmbed(t *testing.T) {
	prev := appconfig.Get()
	t.Cleanup(func() { appconfig.Set(prev) })

	cfg := prev
	cfg.AutotagProvider = "cpu"
	cfg.AutotagPerformance = "custom"
	cfg.AutotagWorkers = 6
	cfg.AutotagThreadsPerWorker = 2
	// Different embedding settings must NOT affect autotag resolution.
	cfg.EmbeddingPerformance = "low"
	cfg.EmbeddingWorkers = 1
	appconfig.Set(cfg)

	if w, th := ResolveAutotagResources(); w != 6 || th != 2 {
		t.Errorf("autotag custom = (%d,%d), want (6,2)", w, th)
	}
	if AutotagProviderFromConfig() != "cpu" {
		t.Errorf("autotag provider = %q, want cpu", AutotagProviderFromConfig())
	}
}

// A worker answers SKIP for a file it can't decode and ERR for anything else;
// only the first is the skippable sentinel, and a result line is neither.
func TestWorkerReplyError(t *testing.T) {
	cases := []struct {
		line       string
		failed     bool
		undecoded  bool
		wantSuffix string
	}{
		{"SKIP onnxtag: undecodable image: webp: invalid format", true, true, "webp: invalid format"},
		{"ERR onnxtag: undecodable image: unexpected EOF", true, true, "unexpected EOF"}, // pre-SKIP worker
		{"ERR open x.png: access denied", true, false, "open x.png: access denied"},
		{"OK 3", false, false, ""},
		{`{"faces":[]}`, false, false, ""},
		{"AAAA", false, false, ""},
	}
	for _, c := range cases {
		err, failed := workerReplyError(c.line)
		if failed != c.failed {
			t.Errorf("%q: failed = %v; want %v", c.line, failed, c.failed)
			continue
		}
		if !failed {
			if err != nil {
				t.Errorf("%q: err = %v; want nil", c.line, err)
			}
			continue
		}
		if got := errors.Is(err, errUndecodable); got != c.undecoded {
			t.Errorf("%q: is errUndecodable = %v; want %v", c.line, got, c.undecoded)
		}
		if !strings.HasSuffix(err.Error(), c.wantSuffix) {
			t.Errorf("%q: err = %q; want suffix %q", c.line, err, c.wantSuffix)
		}
	}
}

// Every video container goes through ffmpeg for a frame, as do the image
// formats Go can't decode; plain images are handed to the model as they are.
func TestNeedsFrameExtract(t *testing.T) {
	for _, p := range []string{"a.mp4", "a.M4V", "a.mpg", "a.gif", "a.heic", "a.avif"} {
		if !needsFrameExtract(p) {
			t.Errorf("needsFrameExtract(%q) = false; want true", p)
		}
	}
	for _, p := range []string{"a.jpg", "a.png", "a.webp", "a.mp3", "a"} {
		if needsFrameExtract(p) {
			t.Errorf("needsFrameExtract(%q) = true; want false", p)
		}
	}
}
