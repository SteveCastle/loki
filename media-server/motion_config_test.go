package main

import (
	"encoding/json"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/appconfig"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/storage"
)

func TestMotionSearchConfig(t *testing.T) {
	t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(t.TempDir(), "config.json"))
	prev, saved := currentConfig, appconfig.Get()
	t.Cleanup(func() { currentConfig = prev; appconfig.Set(saved) })
	a := openLibraryForRootsTest(t, "first.sqlite")
	b := openLibraryForRootsTest(t, "second.sqlite")
	deps := &Dependencies{DB: a, Storage: storage.NewRegistry(nil)}
	handler := configHandler(deps)
	page := func() string {
		r := httptest.NewRecorder()
		handler.ServeHTTP(r, httptest.NewRequest("GET", "/config", nil))
		if r.Code != 200 {
			t.Fatalf("GET config: %d", r.Code)
		}
		return r.Body.String()
	}
	if !strings.Contains(page(), `id="motion-falloff"`) {
		t.Fatal("missing motion settings")
	}
	post := func(value any, status int) {
		fields := map[string]any{"dbPath": currentConfig.DBPath}
		if value != nil {
			fields["motionFalloffSeconds"] = value
		}
		body, err := json.Marshal(fields)
		if err != nil {
			t.Fatal(err)
		}
		r := httptest.NewRecorder()
		handler.ServeHTTP(r, httptest.NewRequest("POST", "/config", strings.NewReader(string(body))))
		if r.Code != status {
			t.Fatalf("POST %v: %d %s", value, r.Code, r.Body.String())
		}
	}
	post(27, 200)
	post(nil, 200)
	post(-1, 400)
	post(121, 400)
	post(1.25, 400)
	if !strings.Contains(page(), `max="120" step="1" value="27"`) || media.MotionFalloffSeconds(a) != 27 {
		t.Fatal("setting was lost")
	}
	rr := httptest.NewRecorder()
	configGetAPIHandler(deps).ServeHTTP(rr, httptest.NewRequest("GET", "/api/config", nil))
	if !strings.Contains(rr.Body.String(), `"motionFalloffSeconds":27`) {
		t.Fatal("config API missing library value")
	}
	deps.DB = b
	if media.MotionFalloffSeconds(b) != media.DefaultMotionFalloffSeconds {
		t.Fatal("library preference leaked")
	}
	post(0, 200)
	if media.MotionFalloffSeconds(b) != 0 || media.MotionFalloffSeconds(a) != 27 {
		t.Fatal("off is not library specific")
	}
}
