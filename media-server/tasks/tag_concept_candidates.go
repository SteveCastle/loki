package tasks

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/stevecastle/shrike/mediaext"
)

type ConceptCandidates struct {
	Samples  []ConceptSample `json:"samples"`
	Total    int             `json:"total"`
	Tags     []string        `json:"tags"`
	Category string          `json:"category"`
}

// Assignment timestamps follow createAssignment and AddTag: NULL/0 mean
// the entire video, -1 requests its first frame. Internally use -1 for the
// whole video so every nonnegative moment maps directly to seconds.
const conceptTime = `CASE WHEN a.time_stamp IS NULL OR a.time_stamp=0 THEN -1
	WHEN a.time_stamp=-1 THEN 0 WHEN a.time_stamp>0 AND a.time_stamp<=1e12 THEN a.time_stamp END`

// Group suffixes by length so SQLite only evaluates lower(substr(...))
// once for each distinct extension length. All names are server constants.
func conceptSuffixes(extensions []string) string {
	byLength := map[int][]string{}
	for _, ext := range extensions {
		byLength[len(ext)] = append(byLength[len(ext)], "'"+ext+"'")
	}
	var predicates []string
	for length, exts := range byLength {
		predicates = append(predicates, fmt.Sprintf("lower(substr(a.media_path,-%d)) IN (%s)", length, strings.Join(exts, ",")))
	}
	sort.Strings(predicates)
	return "(" + strings.Join(predicates, " OR ") + ") AND instr(a.media_path,char(0))=0"
}

var (
	conceptVideo = conceptSuffixes(mediaext.VideoExts())
	conceptPhoto = conceptSuffixes(mediaext.ImageExts())
)

// Probe the (media_path,model) index, leaving vector decoding to training.
// Never mix video poster frames into the set of independent still images.
const conceptEmbedded = `EXISTS (SELECT 1 FROM media_embedding e WHERE e.media_path=a.media_path AND e.model=?)`

// Follow the tag's current category, including on old libraries where
// moving a tag did not update the category copied into each assignment.
func conceptCategory(ctx context.Context, tx *sql.Tx, mode, label string) (sql.NullString, error) {
	var category sql.NullString
	if mode != "photo" && mode != "video" {
		return category, errors.New("choose photo or video")
	}
	if label == "" {
		return category, errors.New("choose a target tag")
	}
	err := tx.QueryRowContext(ctx, "SELECT category_label FROM tag WHERE label=?", label).Scan(&category)
	if errors.Is(err, sql.ErrNoRows) {
		return category, fmt.Errorf("unknown target tag %q", label)
	}
	return category, err
}

const noTargetMedia = `NOT EXISTS (
	SELECT 1 FROM media_tag_by_category target
	WHERE target.media_path=a.media_path AND target.tag_label=?)`

// Reconcile saved suggestions against the live library. A move, deletion,
// retag or timestamp edit can invalidate one pick without invalidating the
// other moments on that source. Only acquiring the target tag blocks the
// whole file. Manual feedback is independent of tag membership.
func currentConceptNegatives(ctx context.Context, db interface {
	QueryContext(context.Context, string, ...any) (*sql.Rows, error)
}, mode, label string, samples []ConceptSample) ([]ConceptSample, error) {
	type pick struct {
		Index     int
		Path, Tag string
		Time      float64
	}
	var picks []pick
	for i, s := range samples {
		if s.Manual || s.Match != nil {
			continue
		}
		k, err := checkedMoment(mode, s)
		if err != nil {
			return nil, err
		}
		picks = append(picks, pick{i, k.path, s.Tag, k.time})
	}
	if len(picks) == 0 {
		return samples, nil
	}
	data, err := json.Marshal(picks)
	if err != nil {
		return nil, err
	}
	// Probe the indexed keys in one statement even for large saved sets.
	// Preserve the distinction between midpoint (-1) and first frame (0).
	rows, err := db.QueryContext(ctx, `WITH picks AS MATERIALIZED (
		SELECT value->>'Index' AS idx, value->>'Path' AS path,
			value->>'Tag' AS tag, value->>'Time' AS moment FROM json_each(?)
	)
	SELECT p.idx FROM picks p WHERE
		NOT EXISTS (SELECT 1 FROM media m WHERE m.path=p.path)
		OR EXISTS (SELECT 1 FROM media_tag_by_category target
			WHERE target.media_path=p.path AND target.tag_label=?)
		OR NOT EXISTS (SELECT 1 FROM media_tag_by_category a JOIN tag t ON t.label=a.tag_label
			WHERE a.media_path=p.path AND (p.tag='' OR a.tag_label=p.tag)
			AND (p.tag<>'' OR t.category_label IS (SELECT category_label FROM tag WHERE label=?))
			AND (? OR (`+conceptTime+`)=p.moment))`, string(data), label, label, mode == "photo")
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	removed := make([]bool, len(samples))
	stale := 0
	for rows.Next() {
		var index int
		if err := rows.Scan(&index); err != nil {
			return nil, err
		}
		removed[index] = true
		stale++
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if stale == 0 {
		return samples, nil
	}
	out := make([]ConceptSample, 0, len(samples)-stale)
	for i, s := range samples {
		if !removed[i] {
			out = append(out, s)
		}
	}
	return out, nil
}

const needNewNegatives = "no eligible non-matches remain. Choose new non-matches in Edit Tag or add a negative example"

// Start with indexed tag lookups, then probe the media PK and the
// (media_path,tag_label,...) assignment PK. Keep long paths out of the
// grouping and sort keys. Siblings may name the same instant repeatedly.
func conceptMoments(mode, label string, category sql.NullString, positive bool, source string, random bool) (string, []any) {
	filter := "a.tag_label=?"
	args := []any{label}
	if source != "" {
		args[0] = source
	} else if !positive {
		filter = "a.tag_label IN (SELECT label FROM tag WHERE category_label IS ? AND label<>?)"
		args = []any{category, label}
	}
	if !positive || source != "" {
		// The target grid already owns matching moments. Other moments
		// from the same video can still be picked as additional matches.
		if positive && mode == "video" {
			filter += ` AND NOT EXISTS (SELECT 1 FROM media_tag_by_category target
				WHERE target.media_path=a.media_path AND target.tag_label=?
				AND coalesce(target.time_stamp,0)=coalesce(a.time_stamp,0))`
		} else {
			filter += " AND " + noTargetMedia
		}
		args = append(args, label)
	}
	moment, eligible := conceptTime, conceptVideo
	if mode == "photo" {
		moment = "CAST(-1 AS REAL)"
		eligible = conceptPhoto + " AND " + conceptEmbedded
		args = append(args, TextSearchModel().ID)
	}
	from := ` FROM media_tag_by_category a CROSS JOIN media m ON m.path=a.media_path
		WHERE ` + filter + " AND " + eligible + ` AND moment IS NOT NULL`
	fields := "SELECT m.rowid AS source_id, " + moment + " AS moment, "
	if random {
		// Avoid materializing all distinct negatives. Only admit the
		// lexicographically first assignment per moment, using the
		// (media_path,tag_label,...) index to probe for earlier siblings.
		same := "b.tag_label=a.tag_label"
		if !positive && source == "" {
			same = "b.tag_label<=a.tag_label AND b.tag_label IN (SELECT label FROM tag WHERE category_label IS ?)"
			args = append(args, category)
		}
		if mode == "video" {
			same += " AND coalesce(b.time_stamp,0)=coalesce(a.time_stamp,0)"
		}
		return fields + "a.tag_label AS tag" + from + `
			AND NOT EXISTS (SELECT 1 FROM media_tag_by_category b WHERE b.media_path=a.media_path
			AND ` + same + ` AND (b.tag_label<a.tag_label OR b.rowid<a.rowid))`, args
	}
	return fields + "min(a.tag_label) AS tag" + from + " GROUP BY source_id,moment", args
}

func conceptSample(path, tag string, seconds float64, positive bool) ConceptSample {
	s := ConceptSample{Path: path, Tag: tag, Positive: positive}
	if seconds >= 0 {
		s.TimeStamp = &seconds
	}
	return s
}

// An explicit source can be any other tag. Without one, browse the target
// for matches or its own category for non-matches.
func ListConceptCandidates(ctx context.Context, db *sql.DB, mode, label string, positive bool, source string, offset, limit int, random bool) (ConceptCandidates, error) {
	out := ConceptCandidates{Samples: []ConceptSample{}, Tags: []string{}}
	if offset < 0 || limit < 1 || limit > 5000 || (!random && limit > 100) {
		return out, errors.New("invalid sample page")
	}
	tx, err := db.BeginTx(ctx, &sql.TxOptions{ReadOnly: true})
	if err != nil {
		return out, err
	}
	defer tx.Rollback()
	category, err := conceptCategory(ctx, tx, mode, label)
	if err != nil {
		return out, err
	}
	out.Category = category.String
	if source != "" {
		var matches bool
		err = tx.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM tag WHERE label=?)", source).Scan(&matches)
		if err != nil {
			return out, err
		}
		if source == label || !matches {
			return out, errors.New("choose another tag in this library")
		}
	} else if offset == 0 && !random {
		rows, err := tx.QueryContext(ctx, "SELECT label FROM tag WHERE category_label IS ? AND label<>? ORDER BY label COLLATE NOCASE,label", category, label)
		if err != nil {
			return out, err
		}
		for rows.Next() {
			var name string
			if err := rows.Scan(&name); err != nil {
				rows.Close()
				return out, err
			}
			out.Tags = append(out.Tags, name)
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return out, err
		}
	}
	moments, args := conceptMoments(mode, label, category, positive, source, random)
	// Materialize the grouped results once to return an exact count even
	// for a page beyond the end. Fetch paths only for the requested page.
	query := `WITH moments AS MATERIALIZED (` + moments + `),
		page AS (SELECT * FROM moments ORDER BY source_id,moment LIMIT ? OFFSET ?)
		SELECT t.total,m.path,p.moment,p.tag FROM (SELECT count(*) AS total FROM moments) t
		LEFT JOIN page p ON true LEFT JOIN media m ON m.rowid=p.source_id ORDER BY p.source_id,p.moment`
	if random {
		// Apply LIMIT in the same SELECT as random() for SQLite's bounded
		// top-K sort. Join long paths only for winners. A new sample has
		// no prior pages to skip.
		out.Total = -1
		offset = 0
		query = `SELECT -1,m.path,p.moment,p.tag FROM (` + moments + `
			ORDER BY random() LIMIT ? OFFSET ?) p JOIN media m ON m.rowid=p.source_id`
	}
	rows, err := tx.QueryContext(ctx, query, append(args, limit, offset)...)
	if err != nil {
		return out, err
	}
	defer rows.Close()
	for rows.Next() {
		var path, tag sql.NullString
		var sec sql.NullFloat64
		if err := rows.Scan(&out.Total, &path, &sec, &tag); err != nil {
			return out, err
		}
		if path.Valid {
			sample := conceptSample(path.String, tag.String, sec.Float64, positive)
			// Extra matches are additions, never exclusions from "Use all".
			sample.Manual = positive && source != ""
			out.Samples = append(out.Samples, sample)
		}
	}
	return out, rows.Err()
}

type sampleMoment struct {
	path string
	time float64
}

func checkedMoment(mode string, s ConceptSample) (sampleMoment, error) {
	k := sampleMoment{s.Path, -1}
	if m := s.Match; m != nil {
		if !mediaext.IsVideo(s.Path) || strings.ContainsRune(s.Path, 0) ||
			m.Mode != mode || m.StartMS < 0 || m.EndMS < m.StartMS || m.EndMS > 1e12 ||
			(mode == "photo" && (m.Model != TextSearchModel().ID || m.StartMS != m.EndMS)) ||
			(mode == "video" && (m.Model != MomentMotionModel || m.EndMS == m.StartMS || m.EndMS-m.StartMS > 8000)) {
			return k, errors.New("invalid indexed training example")
		}
		k.time = float64(m.StartMS+m.EndMS) / 2000
		return k, nil
	}
	if mode == "photo" {
		if !mediaext.IsImage(s.Path) || s.TimeStamp != nil || strings.ContainsRune(s.Path, 0) {
			return k, errors.New("invalid photo selection")
		}
		return k, nil
	}
	if !mediaext.IsVideo(s.Path) || strings.ContainsRune(s.Path, 0) {
		return k, errors.New("invalid video selection")
	}
	if s.TimeStamp != nil {
		k.time = *s.TimeStamp
		if k.time < 0 || k.time > 1e12 || math.IsNaN(k.time) {
			return k, errors.New("invalid video timestamp")
		}
	}
	return k, nil
}

// ResolveConceptSamples uses one read snapshot for both classes. Recheck
// explicit samples with path-keyed probes instead of re-enumerating a
// category that may have millions of assignments. Only DB paths leave here.
func ResolveConceptSamples(ctx context.Context, db *sql.DB, mode, label string, all bool, positives, negatives []ConceptSample) ([]ConceptSample, error) {
	return resolveConceptSamples(ctx, db, mode, label, all, positives, negatives, false)
}

func resolveConceptSamples(ctx context.Context, db *sql.DB, mode, label string, all bool, positives, negatives []ConceptSample, script bool) ([]ConceptSample, error) {
	return resolveTrainingSamples(ctx, db, mode, label, all, positives, negatives, script, nil)
}

func resolveTrainingSamples(ctx context.Context, db *sql.DB, mode, label string, all bool, positives, negatives []ConceptSample, script bool, log func(string)) ([]ConceptSample, error) {
	if !script && ((!all && len(positives) == 0) || len(negatives) == 0) {
		return nil, errors.New("select at least one positive and one negative example")
	}
	tx, err := db.BeginTx(ctx, &sql.TxOptions{ReadOnly: true})
	if err != nil {
		return nil, err
	}
	defer tx.Rollback()
	// Manual choices can come from outside the tag's category, including
	// untagged items. Only accept exact media keys, even for paths which
	// happen to be readable by this server.
	manual := make(map[sampleMoment]bool)
	var additions []ConceptSample
	split := func(rows []ConceptSample, positive bool) ([]ConceptSample, error) {
		if !slices.ContainsFunc(rows, func(s ConceptSample) bool { return s.Manual || s.Match != nil }) {
			return rows, nil
		}
		var ordinary []ConceptSample
		for _, s := range rows {
			if s.Match != nil && !s.Manual {
				return nil, errors.New("indexed feedback must be an explicit example")
			}
			if !s.Manual {
				ordinary = append(ordinary, s)
				continue
			}
			k, err := checkedMoment(mode, s)
			if err != nil {
				return nil, err
			}
			if previous, ok := manual[k]; ok {
				if previous != positive {
					return nil, errors.New("the same example is both positive and negative")
				}
				continue
			}
			var path string
			err = tx.QueryRowContext(ctx, "SELECT path FROM media WHERE path=?", k.path).Scan(&path)
			if errors.Is(err, sql.ErrNoRows) {
				return nil, errors.New("a manually added example is no longer in this library")
			}
			if err != nil {
				return nil, err
			}
			manual[k] = positive
			sample := conceptSample(path, "", k.time, positive)
			sample.Manual = true
			if s.Match != nil {
				if _, err := indexedConceptVector(ctx, tx, s); err != nil {
					return nil, err
				}
				sample.Match = s.Match
			}
			additions = append(additions, sample)
		}
		return ordinary, nil
	}
	positives, err = split(positives, true)
	if err != nil {
		return nil, err
	}
	negatives, err = split(negatives, false)
	if err != nil {
		return nil, err
	}
	if script && !all && len(positives)+len(negatives) == 0 {
		if len(additions) == 0 {
			return nil, errors.New("invalid script feedback selection")
		}
		return additions, nil
	}
	category, err := conceptCategory(ctx, tx, mode, label)
	if err != nil {
		return nil, err
	}
	// An All exception paired with a manual negative is for the editor's
	// counts. The override still applies if the source tag changes later.
	overridden := func(s ConceptSample) bool {
		k, err := checkedMoment(mode, s)
		_, ok := manual[k]
		return err == nil && ok
	}
	if len(manual) > 0 {
		positives = slices.DeleteFunc(slices.Clone(positives), overridden)
		negatives = slices.DeleteFunc(slices.Clone(negatives), overridden)
	}
	var out []ConceptSample
	if all {
		out, err = allConceptPositives(ctx, tx, mode, label, category, positives)
	} else {
		out, err = checkConceptSelections(ctx, tx, mode, label, category, true, positives)
	}
	if err != nil {
		return nil, err
	}
	// Recheck inside the worker's snapshot in case tagging continued while
	// the task was waiting in the queue.
	before := len(negatives)
	negatives, err = currentConceptNegatives(ctx, tx, mode, label, negatives)
	if err != nil {
		return nil, err
	}
	if log != nil && before > len(negatives) {
		log(skippedConceptNegatives(before - len(negatives)))
	}
	neg, err := checkConceptSelections(ctx, tx, mode, label, category, false, negatives)
	if err != nil {
		return nil, err
	}
	if all && len(manual) > 0 {
		out = slices.DeleteFunc(out, overridden)
	}
	out = append(append(out, neg...), additions...)
	// A linked script supplies both classes from its verified archive.
	if script {
		return out, nil
	}
	positive := 0
	for _, s := range out {
		if s.Positive {
			positive++
		}
	}
	if positive == 0 {
		return nil, errors.New("select at least one positive example")
	}
	if len(out) == positive {
		return nil, errors.New(needNewNegatives)
	}
	return out, nil
}

func allConceptPositives(ctx context.Context, tx *sql.Tx, mode, label string, category sql.NullString, excluded []ConceptSample) ([]ConceptSample, error) {
	skip := make(map[sampleMoment]bool, len(excluded))
	for _, s := range excluded {
		k, err := checkedMoment(mode, s)
		if err != nil {
			return nil, err
		}
		if s.Tag != "" && s.Tag != label {
			return nil, errors.New("excluded sample has the wrong tag")
		}
		skip[k] = true
	}
	moments, args := conceptMoments(mode, label, category, true, "", false)
	rows, err := tx.QueryContext(ctx, `SELECT m.path,p.moment FROM (`+moments+`) p JOIN media m ON m.rowid=p.source_id`, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []ConceptSample
	for rows.Next() {
		var k sampleMoment
		if err := rows.Scan(&k.path, &k.time); err != nil {
			return nil, err
		}
		if skip[k] {
			delete(skip, k)
			continue
		}
		out = append(out, conceptSample(k.path, label, k.time, true))
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if len(skip) > 0 {
		return nil, errors.New("excluded examples changed, refresh the selection")
	}
	return out, nil
}

func checkConceptSelections(ctx context.Context, tx *sql.Tx, mode, label string, category sql.NullString, positive bool, samples []ConceptSample) ([]ConceptSample, error) {
	if len(samples) == 0 {
		return nil, nil
	}
	eligible := "(" + conceptTime + ")=?"
	if mode == "photo" {
		eligible = conceptEmbedded
	}
	query := `SELECT m.path,a.tag_label FROM media_tag_by_category a JOIN media m ON m.path=a.media_path
		WHERE a.media_path=? AND ` + eligible + ` AND (?='' OR a.tag_label=?) AND `
	if positive {
		query += "a.tag_label=?"
	} else {
		// An explicit tag must still exist and own this exact assignment.
		// Picks without a source tag are restricted to the default pool.
		query += `EXISTS (SELECT 1 FROM tag t WHERE t.label=a.tag_label AND (?<>'' OR t.category_label IS ?))`
	}
	stmt, err := tx.PrepareContext(ctx, query+" ORDER BY a.tag_label LIMIT 1")
	if err != nil {
		return nil, err
	}
	defer stmt.Close()
	seen := make(map[sampleMoment]bool, len(samples))
	var out []ConceptSample
	for _, s := range samples {
		k, err := checkedMoment(mode, s)
		if err != nil {
			return nil, err
		}
		args := []any{k.path, k.time, s.Tag, s.Tag}
		if mode == "photo" {
			args[1] = TextSearchModel().ID
		}
		if positive {
			args = append(args, label)
		} else {
			args = append(args, s.Tag, category)
		}
		var path, tag string
		err = stmt.QueryRowContext(ctx, args...).Scan(&path, &tag)
		if errors.Is(err, sql.ErrNoRows) {
			if positive {
				return nil, errors.New("a selected match no longer belongs to the target tag or is missing its embedding. Refresh Matches in Edit Tag")
			}
			return nil, errors.New("a selected non-match is no longer eligible or is missing its embedding. Refresh Non-matches in Edit Tag")
		}
		if err != nil {
			return nil, err
		}
		if !seen[k] {
			seen[k] = true
			out = append(out, conceptSample(path, tag, k.time, positive))
		}
	}
	return out, nil
}
