package tasks

import (
	"context"
	"errors"
	"os"
	"reflect"
	"testing"

	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/media"
)

func TestMomentTranscriptWebVTT(t *testing.T) {
	text := "\ufeffWEBVTT\r\nKind: captions\r\n\r\n" +
		"NOTE ignore this example\r\n00:00.000 --> 00:10.000\r\nnot spoken\r\n\r\n" +
		"cue-001\r\n00:00:00.000 --> 00:00:02.125 align:start line:90%\r\n" +
		"<v Pat><i>Hello</i>  &amp;\r\n<c.blue>goodbye!</c>\r\n\r\n" +
		"00:04.5 --> 00:06.03\r\n42\r\n\r\n" +
		"01:01:09.012 --> 01:01:10.122\r\nA <01:01:09.120>test"
	want := []media.TranscriptMoment{
		{StartMS: 0, EndMS: 2125, Text: "Hello & goodbye!"},
		{StartMS: 4500, EndMS: 6030, Text: "42"},
		{StartMS: 3669012, EndMS: 3670122, Text: "A test"},
	}
	if got := parseTranscript(text); !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v", got)
	}
}

func TestMomentTranscriptSRTAndInvalidCues(t *testing.T) {
	text := `1
00:00:04,250 --> 00:00:05,570
yes

2
00:00:01,000 --> 00:00:03,500
let's go

3
00:00:04,250 --> 00:00:06,120
no

00:00:08.000 --> 00:00:08.000
zero duration

00:00:09.300 --> 00:00:08.900
backwards

00:70:20.111 --> 00:72:20.111
bad minute

00:00:10.000 --> 999999:12:12.123
oversized

00:12.000 --> 00:13.000
<i></i>

00:20.000 --> 09:00:00.000
long`
	want := []media.TranscriptMoment{
		{StartMS: 1000, EndMS: 3500, Text: "let's go"},
		{StartMS: 4250, EndMS: 6120, Text: "yes no"},
		{StartMS: 20000, EndMS: 80000, Text: "long"},
	}
	if got := parseTranscript(text); !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v", got)
	}
}

func TestMomentTranscriptGuards(t *testing.T) {
	if got, err := embedTranscript(t.Context(), "not timed"); err != nil || len(got) > 0 {
		t.Fatalf("plain text returned %v, %v", got, err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := embedTranscript(ctx, "00:00.000 --> 00:01.500\nwords"); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	for _, terms := range [][]QueryTerm{nil, {{Kind: "path", Value: "invalid"}}, {{Kind: "text", Value: " "}}} {
		if _, err := embedTranscriptQuery(t.Context(), terms); err == nil {
			t.Errorf("accepted %v", terms)
		}
	}
}

func TestMomentTranscriptInstalled(t *testing.T) {
	if os.Getenv("LOWKEY_MOMENT_SMOKE") != "1" {
		t.Skip("requires installed Clipstral")
	}
	cues, err := embedTranscript(t.Context(), "WEBVTT\n\n00:00.400 --> 00:02.500\nThe quick brown fox.\n\n00:03.050 --> 00:06.123\nThe lazy dog.")
	if err != nil {
		t.Fatal(err)
	}
	if len(cues) != 2 || cues[1].StartMS != 3050 || len(cues[1].Vector) != 1024 {
		t.Fatal("missing cue or embedding")
	}
	v, err := embedTranscriptQuery(t.Context(), []QueryTerm{{Kind: "text", Value: cues[1].Text, Weight: 1}, {Kind: "text", Value: cues[0].Text, Weight: -.25}})
	if err != nil {
		t.Fatal(err)
	}
	want, err := embedvec.Combine([][]float32{cues[1].Vector, cues[0].Vector}, []float32{1, -.25})
	if err != nil || len(v) != 1024 || embedvec.CosineSim(v, want) < .999 {
		t.Fatalf("query and transcript encodings disagree: %v", err)
	}
}
