package querylog

import "testing"

// The developer's real log is what slow searches are diagnosed from; queries
// run by tests don't belong in it.
func TestQueriesRunByTestsAreNotLogged(t *testing.T) {
	Log(Entry{SQL: "SELECT 1"})
	if file != nil || logPath != "" {
		t.Fatalf("a test opened the query log: %s", logPath)
	}
}
