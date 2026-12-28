package media

import (
	"encoding/json"
	"testing"
)

// The Media Browser shows each item's modified time: GetItems carries
// media.mtime, the item JSON (infinite scroll) exposes it as mtime (null when
// unstamped), and MtimeString formats it for the server-rendered rows.
func TestGetItemsCarriesMtime(t *testing.T) {
	db := setupTestDB(t)
	defer db.Close()
	if _, err := db.Exec(`INSERT INTO media (path, mtime) VALUES ('/lib/a.mp4', 1700000000123), ('/lib/b.mp4', NULL)`); err != nil {
		t.Fatal(err)
	}

	items, _, _, err := GetItems(db, 0, 10, "")
	if err != nil {
		t.Fatalf("GetItems: %v", err)
	}
	got := map[string]MediaItem{}
	for _, it := range items {
		got[it.Path] = it
	}
	if a := got["/lib/a.mp4"]; !a.Mtime.Valid || a.Mtime.Int64 != 1700000000123 {
		t.Fatalf("a.mp4 Mtime = %+v, want 1700000000123", a.Mtime)
	}
	if b := got["/lib/b.mp4"]; b.Mtime.Valid {
		t.Fatalf("b.mp4 Mtime = %+v, want NULL", b.Mtime)
	}
	if s := got["/lib/b.mp4"].MtimeString(); s != "-" {
		t.Fatalf("unstamped MtimeString = %q, want -", s)
	}
	if s := got["/lib/a.mp4"].MtimeString(); len(s) != len("2006-01-02 15:04") {
		t.Fatalf("MtimeString = %q, want YYYY-MM-DD HH:MM", s)
	}

	// A filter combined with an existence check is evaluated again in memory.
	for _, tc := range []struct {
		op, value string
		a, b      bool
	}{
		{"=", "null", false, true},
		{">", "1700000000000", true, false},
		{"<", "1700000000000", false, false},
		{"LIKE", "1700%", true, false},
	} {
		n := ConditionNode{Column: "mtime", Operator: tc.op, Value: tc.value}
		if n.Evaluate(got["/lib/a.mp4"]) != tc.a || n.Evaluate(got["/lib/b.mp4"]) != tc.b {
			t.Errorf("incorrect in-memory filter for %s %s", tc.op, tc.value)
		}
	}

	for path, want := range map[string]any{"/lib/a.mp4": float64(1700000000123), "/lib/b.mp4": nil} {
		raw, err := json.Marshal(got[path])
		if err != nil {
			t.Fatal(err)
		}
		var m map[string]any
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatal(err)
		}
		if v, ok := m["mtime"]; !ok || v != want {
			t.Fatalf("%s JSON mtime = %v (present %v), want %v", path, v, ok, want)
		}
	}
}
