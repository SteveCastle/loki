package renderer

import (
	"encoding/base64"
	"github.com/stevecastle/shrike/mediaext"
	"regexp"
	"strings"
	"unicode/utf8"
)

// JobInputView is a display-only, human-readable interpretation of a job's raw
// input string. It does NOT change the stored input — it only drives how the
// templates render it (see the "jobInput" partial). Kind is one of:
//
//	"query" — input carried a base64 --query64=… ; Query is the decoded text and
//	          Prefix is the surrounding command/flags (for context).
//	"paths" — input is a path or a list of paths; Paths holds them.
//	"raw"   — anything else; Raw is the input verbatim.
type JobInputView struct {
	Kind   string
	Query  string
	Prefix string
	Paths  []string
	More   int // paths left out of a list row (jobInputBrief)
	Raw    string
}

var (
	query64Re = regexp.MustCompile(`--query64(?:=|\s+)(\S+)`)
	driveRe   = regexp.MustCompile(`^[A-Za-z]:[\\/]`)
	// Media, plus the subtitle/transcript sidecars that legitimately appear in
	// a job's input list (ffmpeg and HLS steps chain off them).
	mediaExt = regexp.MustCompile(
		`(?i)\.(` + mediaext.AltPattern(mediaext.MediaExts()) + `|vtt|srt|ass)$`)
)

// jobInputView is the template function that produces the human-readable view.
func jobInputView(input string) JobInputView {
	s := strings.TrimSpace(input)
	if s == "" {
		return JobInputView{Kind: "raw", Raw: ""}
	}
	if q, prefix, ok := decodeQuery64(s); ok {
		return JobInputView{Kind: "query", Query: q, Prefix: prefix}
	}
	if paths, ok := asPathList(s); ok {
		return JobInputView{Kind: "paths", Paths: paths}
	}
	return JobInputView{Kind: "raw", Raw: s}
}

// decodeQuery64 finds a --query64=<base64> (or "--query64 <base64>") token,
// decodes it, and returns the decoded query plus the input with that token
// removed (whitespace collapsed) as Prefix. ok is false when there's no valid
// query64 token.
func decodeQuery64(input string) (query, prefix string, ok bool) {
	m := query64Re.FindStringSubmatchIndex(input)
	if m == nil {
		return "", "", false
	}
	token := input[m[2]:m[3]]
	dec, err := base64.StdEncoding.DecodeString(token)
	if err != nil || !utf8.Valid(dec) || len(dec) == 0 {
		return "", "", false
	}
	pre := input[:m[0]] + input[m[1]:]
	pre = strings.Join(strings.Fields(pre), " ") // collapse whitespace
	return string(dec), strings.TrimSpace(pre), true
}

// asPathList returns the input split into paths when it looks like a path or a
// (newline-separated) list of paths and carries no CLI flags. Newline-only,
// matching tasks.parseInputPaths — commas are valid path characters, so a
// comma must never split a path in two here either.
func asPathList(input string) ([]string, bool) {
	if strings.Contains(input, "--") {
		return nil, false // has flags → not a plain path list
	}
	parts := strings.FieldsFunc(input, func(r rune) bool {
		return r == '\n' || r == '\r'
	})
	var paths []string
	for _, p := range parts {
		p = strings.TrimSpace(p)
		p = strings.Trim(p, `"'`)
		if p == "" {
			continue
		}
		if !looksLikePath(p) {
			return nil, false
		}
		paths = append(paths, p)
	}
	if len(paths) == 0 {
		return nil, false
	}
	return paths, true
}

func looksLikePath(s string) bool {
	switch {
	case driveRe.MatchString(s): // C:\ or C:/
		return true
	case strings.HasPrefix(s, "/"), strings.HasPrefix(s, "\\"),
		strings.HasPrefix(s, "./"), strings.HasPrefix(s, "../"),
		strings.HasPrefix(s, "~/"):
		return true
	case strings.ContainsAny(s, "/\\") && !strings.Contains(s, " "):
		return true
	case mediaExt.MatchString(s): // bare filename with a media extension
		return true
	default:
		return false
	}
}

// A job row in the list shows at most this much of a job's input and
// arguments (an ingest of thousands of paths, a run's --meta recipe); the
// job's own page shows all of it.
const (
	briefPaths = 5
	briefRunes = 400
	briefArg   = 120
)

// jobInputBrief is jobInputView cut down for a list row: the first few
// paths (More counts the rest) and long text shortened.
func jobInputBrief(input string) JobInputView {
	v := jobInputView(input)
	if len(v.Paths) > briefPaths {
		v.More = len(v.Paths) - briefPaths
		v.Paths = v.Paths[:briefPaths]
	}
	v.Query = clip(v.Query, briefRunes)
	v.Prefix = clip(v.Prefix, briefRunes)
	v.Raw = clip(v.Raw, briefRunes)
	return v
}

// argsBrief is a job's arguments as one line, each long one shortened.
func argsBrief(args []string) string {
	out := make([]string, len(args))
	for i, a := range args {
		out[i] = clip(a, briefArg)
	}
	return strings.Join(out, " ")
}

func clip(s string, n int) string {
	if utf8.RuneCountInString(s) <= n {
		return s
	}
	r := []rune(s)
	return string(r[:n]) + "…"
}

// JobInputSearchText is what a search of the jobs list matches a job's input
// against: the raw input plus its decoded --query64 query.
func JobInputSearchText(input string) string {
	if q, _, ok := decodeQuery64(strings.TrimSpace(input)); ok {
		return input + " " + q
	}
	return input
}
