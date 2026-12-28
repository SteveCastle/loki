package platform

import (
	"path/filepath"
	"testing"
)

func TestStateDirFollowsAPinnedConfig(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(dir, "config.json"))
	if got := StateDir(); got != dir {
		t.Fatalf("StateDir() = %s, want %s", got, dir)
	}
}

func TestStateDirIsNeverTheRealOneInATest(t *testing.T) {
	t.Setenv("LOWKEY_CONFIG_PATH", "")
	if got := StateDir(); got == GetDataDir() {
		t.Fatalf("StateDir() = %s, the real data folder", got)
	}
}
