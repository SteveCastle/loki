package media

import (
	"fmt"
	"github.com/stevecastle/shrike/mediaext"
	"path/filepath"
	"strconv"
	"strings"
	"text/scanner"
	"unicode"
)

// TokenType represents the type of a token
type TokenType int

const (
	TokenError TokenType = iota
	TokenEOF
	TokenIdentifier // string, key
	TokenString     // "quoted string"
	TokenColon      // :
	TokenLParen     // (
	TokenRParen     // )
	TokenAnd        // AND
	TokenOr         // OR
	TokenNot        // NOT
	TokenGTE        // >=
	TokenLTE        // <=
	TokenGT         // >
	TokenLT         // <
)

// Token represents a lexical token
type Token struct {
	Type  TokenType
	Value string
}

// Lexer performs lexical analysis on the query string
type Lexer struct {
	scanner scanner.Scanner
	buf     Token // lookahead token
	hasBuf  bool
}

func NewLexer(input string) *Lexer {
	l := &Lexer{}
	l.scanner.Init(strings.NewReader(input))
	l.scanner.Mode = scanner.ScanIdents | scanner.ScanStrings | scanner.ScanInts | scanner.ScanFloats
	l.scanner.IsIdentRune = func(ch rune, i int) bool {
		return ch == '_' || ch == '-' || ch == '.' || ch == '*' || ch == '%' || unicode.IsLetter(ch) || unicode.IsDigit(ch)
	}
	return l
}

func (l *Lexer) scan() Token {
	if l.hasBuf {
		l.hasBuf = false
		return l.buf
	}

	tok := l.scanner.Scan()
	text := l.scanner.TokenText()

	switch tok {
	case scanner.EOF:
		return Token{Type: TokenEOF}
	case scanner.String:
		// Remove quotes
		return Token{Type: TokenString, Value: strings.Trim(text, "\"")}
	case '(':
		return Token{Type: TokenLParen, Value: "("}
	case ')':
		return Token{Type: TokenRParen, Value: ")"}
	case ':':
		return Token{Type: TokenColon, Value: ":"}
	case '>':
		if l.scanner.Peek() == '=' {
			l.scanner.Next()
			return Token{Type: TokenGTE, Value: ">="}
		}
		return Token{Type: TokenGT, Value: ">"}
	case '<':
		if l.scanner.Peek() == '=' {
			l.scanner.Next()
			return Token{Type: TokenLTE, Value: "<="}
		}
		return Token{Type: TokenLT, Value: "<"}
	case scanner.Ident, scanner.Int, scanner.Float:
		// Check for keywords
		upper := strings.ToUpper(text)
		switch upper {
		case "AND":
			return Token{Type: TokenAnd, Value: "AND"}
		case "OR":
			return Token{Type: TokenOr, Value: "OR"}
		case "NOT":
			return Token{Type: TokenNot, Value: "NOT"}
		}
		return Token{Type: TokenIdentifier, Value: text}
	default:
		// Handle special characters that scanner.Scan() returns as rune
		return Token{Type: TokenIdentifier, Value: text}
	}
}

func (l *Lexer) peek() Token {
	if !l.hasBuf {
		l.buf = l.scan()
		l.hasBuf = true
	}
	return l.buf
}

// Node is the interface for AST nodes
type Node interface {
	ToSQL() (string, []interface{})
	Evaluate(item MediaItem) bool
	HasExists() bool
	HasDuplicates() bool
}

// Parser parses tokens into an AST
type Parser struct {
	lexer *Lexer
}

func NewParser(input string) *Parser {
	return &Parser{lexer: NewLexer(input)}
}

func (p *Parser) Parse() (Node, error) {
	node, err := p.parseExpression()
	if err != nil {
		return nil, err
	}
	if p.lexer.peek().Type != TokenEOF {
		// If there's stuff left, implicitly assume AND if appropriate, or error
		// For robustness, let's treat trailing tokens as implicit AND with the previous expression
		// but checking for balanced parens is handled by recursive structure.
		// If we are here, we finished an expression but have tokens left.
		// Example: "tag:a tag:b" -> parseExpression parses "tag:a", stops. "tag:b" remains.
		// We should support implicit AND at the top level too.
		rhs, err := p.Parse()
		if err != nil {
			return nil, err
		}
		return &AndNode{Left: node, Right: rhs}, nil
	}
	return node, nil
}

// Expression -> Term { OR Term }
func (p *Parser) parseExpression() (Node, error) {
	left, err := p.parseTerm()
	if err != nil {
		return nil, err
	}

	for {
		if p.lexer.peek().Type == TokenOr {
			p.lexer.scan() // consume OR
			right, err := p.parseTerm()
			if err != nil {
				return nil, err
			}
			left = &OrNode{Left: left, Right: right}
		} else {
			break
		}
	}
	return left, nil
}

// Term -> Factor { [AND] Factor }
func (p *Parser) parseTerm() (Node, error) {
	left, err := p.parseFactor()
	if err != nil {
		return nil, err
	}

	for {
		peek := p.lexer.peek()
		if peek.Type == TokenAnd {
			p.lexer.scan() // consume AND
			right, err := p.parseFactor()
			if err != nil {
				return nil, err
			}
			left = &AndNode{Left: left, Right: right}
		} else if peek.Type == TokenNot || peek.Type == TokenIdentifier || peek.Type == TokenString || peek.Type == TokenLParen {
			// Implicit AND
			right, err := p.parseFactor()
			if err != nil {
				return nil, err
			}
			left = &AndNode{Left: left, Right: right}
		} else {
			break
		}
	}
	return left, nil
}

// Factor -> NOT Factor | ( Expression ) | Predicate
func (p *Parser) parseFactor() (Node, error) {
	token := p.lexer.peek()

	if token.Type == TokenNot {
		p.lexer.scan() // consume NOT
		child, err := p.parseFactor()
		if err != nil {
			return nil, err
		}
		return &NotNode{Child: child}, nil
	}

	if token.Type == TokenLParen {
		p.lexer.scan() // consume (
		expr, err := p.parseExpression()
		if err != nil {
			return nil, err
		}
		if p.lexer.peek().Type != TokenRParen {
			return nil, fmt.Errorf("expected closing parenthesis")
		}
		p.lexer.scan() // consume )
		return expr, nil
	}

	return p.parsePredicate()
}

// Predicate -> key : value | key operator value
func (p *Parser) parsePredicate() (Node, error) {
	keyToken := p.lexer.scan()
	if keyToken.Type != TokenIdentifier {
		return nil, fmt.Errorf("expected identifier, got %v", keyToken)
	}

	// Check for operator
	opToken := p.lexer.peek()
	var operator string

	switch opToken.Type {
	case TokenColon:
		p.lexer.scan() // consume :
		operator = "="
	case TokenGT:
		p.lexer.scan()
		operator = ">"
	case TokenLT:
		p.lexer.scan()
		operator = "<"
	case TokenGTE:
		p.lexer.scan()
		operator = ">="
	case TokenLTE:
		p.lexer.scan()
		operator = "<="
	default:
		// Default to text search on description/path/tags if no operator?
		// But existing logic is strict on key:value.
		// Let's assume standard key:value syntax.
		return nil, fmt.Errorf("expected ':', '>', '<', '>=', '<=' after key, got %v", opToken.Value)
	}

	// Value
	valToken := p.lexer.scan()

	// Handle case where colon is followed by an operator (e.g. tagcount:>2)
	// This supports syntax like "key:>value" by converting it to "key > value"
	if operator == "=" {
		switch valToken.Type {
		case TokenGT:
			operator = ">"
			valToken = p.lexer.scan()
		case TokenLT:
			operator = "<"
			valToken = p.lexer.scan()
		case TokenGTE:
			operator = ">="
			valToken = p.lexer.scan()
		case TokenLTE:
			operator = "<="
			valToken = p.lexer.scan()
		}
	}

	if valToken.Type != TokenIdentifier && valToken.Type != TokenString {
		// Allow identifiers, strings, numbers
		// Note: TokenInt/Float are not explicitly in our enum but scanner returns them
		// Our scan() maps everything else to TokenIdentifier so this check is simplified
	}

	// Handle wildcards in value for standard equality
	value := valToken.Value
	if operator == "=" && (strings.Contains(value, "*") || strings.Contains(value, "%")) {
		operator = "LIKE"
		value = strings.ReplaceAll(value, "*", "%")
	}

	return &ConditionNode{
		Column:   strings.ToLower(keyToken.Value),
		Operator: operator,
		Value:    value,
	}, nil
}

// TokenInt isn't defined in enum, reusing TokenIdentifier for values as scanner simplifies it
// Correcting logic in parsePredicate: lexer.scan() handles the types.

// --- AST Implementations ---

type ConditionNode struct {
	Column   string
	Operator string
	Value    string
}

func (n *ConditionNode) ToSQL() (string, []interface{}) {
	column := n.Column
	op := n.Operator
	val := n.Value

	switch column {
	case "path":
		return "m.path " + op + " ?", []interface{}{val}
	case "description":
		if strings.EqualFold(val, "null") && op == "=" {
			return "m.description IS NULL", nil
		}
		return "m.description " + op + " ?", []interface{}{val}
	case "transcript":
		if strings.EqualFold(val, "null") && op == "=" {
			return "m.transcript IS NULL", nil
		}
		return "m.transcript " + op + " ?", []interface{}{val}
	case "filetype":
		// filetype:video / filetype:audio / filetype:image — classify by path
		// extension so batch jobs (e.g. transcription) can target only the media
		// kinds they can process. Extension lists mirror tasks' isMediaFile /
		// transcript sets.
		exts := extensionsForFiletype(val)
		if len(exts) == 0 {
			return "1=0", nil
		}
		clauses := make([]string, len(exts))
		args := make([]interface{}, len(exts))
		for i, ext := range exts {
			clauses[i] = "LOWER(m.path) LIKE ?"
			args[i] = "%" + ext
		}
		return "(" + strings.Join(clauses, " OR ") + ")", args
	case "orientation":
		// orientation:landscape / orientation:portrait / orientation:square —
		// classify by the stored media dimensions. Items with missing or
		// zero width/height have no known orientation and match nothing.
		if cmp := orientationComparator(val); cmp != "" {
			return "(m.width > 0 AND m.height > 0 AND m.width " + cmp + " m.height)", nil
		}
		return "1=0", nil
	case "size":
		if strings.EqualFold(val, "null") && op == "=" {
			return "m.size IS NULL", nil
		}
		// Try to parse as int for better SQL binding
		if iVal, err := strconv.ParseInt(val, 10, 64); err == nil {
			return "m.size " + op + " ?", []interface{}{iVal}
		}
		// Handle size conversion if needed? Assuming bytes
		return "m.size " + op + " ?", []interface{}{val}
	case "hash":
		if strings.EqualFold(val, "null") && op == "=" {
			return "m.hash IS NULL", nil
		}
		return "m.hash " + op + " ?", []interface{}{val}
	case "width":
		if strings.EqualFold(val, "null") && op == "=" {
			return "m.width IS NULL", nil
		}
		if iVal, err := strconv.ParseInt(val, 10, 64); err == nil {
			return "m.width " + op + " ?", []interface{}{iVal}
		}
		return "m.width " + op + " ?", []interface{}{val}
	case "height":
		if strings.EqualFold(val, "null") && op == "=" {
			return "m.height IS NULL", nil
		}
		if iVal, err := strconv.ParseInt(val, 10, 64); err == nil {
			return "m.height " + op + " ?", []interface{}{iVal}
		}
		return "m.height " + op + " ?", []interface{}{val}
	case "mtime":
		// mtime:null — rows the Modified Time op hasn't stamped yet. The
		// File Info card and the auto-scheduler target these.
		if strings.EqualFold(val, "null") && op == "=" {
			return "m.mtime IS NULL", nil
		}
		if iVal, err := strconv.ParseInt(val, 10, 64); err == nil {
			return "m.mtime " + op + " ?", []interface{}{iVal}
		}
		return "m.mtime " + op + " ?", []interface{}{val}
	case "tags":
		if strings.ToLower(val) == "none" {
			// tags:none
			return "NOT EXISTS (SELECT 1 FROM media_tag_by_category mtbc WHERE mtbc.media_path = m.path)", nil
		}
		// Unknown tags value
		return "1=0", nil
	case "pathdir":
		// Normalized path handling
		pathSep := "/"
		if strings.Contains(val, "\\") {
			pathSep = "\\"
		}
		if !strings.HasSuffix(val, pathSep) {
			val += pathSep
		}
		// LIKE 'dir/%' AND NOT LIKE 'dir/%/%'
		return "(m.path LIKE ? AND m.path NOT LIKE ?)", []interface{}{val + "%", val + "%" + pathSep + "%"}
	case "tagcount":
		// (SELECT COUNT(*) ...) op ?
		if iVal, err := strconv.ParseInt(val, 10, 64); err == nil {
			return "(SELECT COUNT(*) FROM media_tag_by_category mtbc WHERE mtbc.media_path = m.path) " + op + " ?", []interface{}{iVal}
		}
		return "(SELECT COUNT(*) FROM media_tag_by_category mtbc WHERE mtbc.media_path = m.path) " + op + " ?", []interface{}{val}
	case "duplicates":
		// Use IN with a pre-computed subquery for efficiency (runs once, not per-row)
		// This finds all hashes that have COUNT(*) matching the condition, then filters to those hashes
		if iVal, err := strconv.ParseInt(val, 10, 64); err == nil {
			return "m.hash IN (SELECT hash FROM media WHERE hash IS NOT NULL AND hash <> '' GROUP BY hash HAVING COUNT(*) " + op + " ?)", []interface{}{iVal}
		}
		return "m.hash IN (SELECT hash FROM media WHERE hash IS NOT NULL AND hash <> '' GROUP BY hash HAVING COUNT(*) " + op + " ?)", []interface{}{val}
	case "dupe":
		// dupe:<group id> / dupe:pending / dupe:any — duplicate-candidate
		// groups (the Duplicates panel), distinct from "duplicates:<n>"
		// above which counts hash collisions. Unknown values match nothing.
		clause, args, ok := DuplicatePredicateSQL(val, "m.path")
		if !ok {
			return "1=0", nil
		}
		return clause, args
	case "faces":
		// faces:ungrouped — items whose detected faces are ALL still
		// unassigned (the People panel's Ungrouped card). One grouped face
		// disqualifies the item: it already belongs to a person and shows
		// that person's tag, so listing it under "ungrouped" reads as a
		// broken filter (secondary detections — background faces, dupes —
		// used to drag fully-tagged media into this view). Unknown values
		// match nothing — never everything.
		if strings.EqualFold(val, "ungrouped") {
			return "(EXISTS (SELECT 1 FROM face f WHERE f.media_path = m.path AND COALESCE(f.person_id, 0) = 0)" +
				" AND NOT EXISTS (SELECT 1 FROM face g WHERE g.media_path = m.path AND COALESCE(g.person_id, 0) <> 0))", nil
		}
		return "1=0", nil
	case "tag":
		// EXISTS (...)
		return fmt.Sprintf("EXISTS (SELECT 1 FROM media_tag_by_category mtbc WHERE mtbc.media_path = m.path AND mtbc.tag_label %s ?)", op), []interface{}{val}
	case "category":
		return fmt.Sprintf("EXISTS (SELECT 1 FROM media_tag_by_category mtbc WHERE mtbc.media_path = m.path AND mtbc.category_label %s ?)", op), []interface{}{val}
	case "exists":
		// Handled in Go, always true in SQL to fetch candidate
		return "1=1", nil
	default:
		// Ignore unknown columns or fail?
		return "1=1", nil // Ignore safely
	}
}

func (n *ConditionNode) Evaluate(item MediaItem) bool {
	switch n.Column {
	case "exists":
		expected, _ := strconv.ParseBool(n.Value)
		return item.Exists == expected
	case "path":
		return compareString(item.Path, n.Operator, n.Value)
	case "description":
		if strings.EqualFold(n.Value, "null") && n.Operator == "=" {
			return !item.Description.Valid
		}
		if !item.Description.Valid {
			return false
		}
		return compareString(item.Description.String, n.Operator, n.Value)
	case "size":
		if strings.EqualFold(n.Value, "null") && n.Operator == "=" {
			return !item.Size.Valid
		}
		if !item.Size.Valid {
			return false
		}
		v, _ := strconv.ParseInt(n.Value, 10, 64)
		return compareInt(item.Size.Int64, n.Operator, v)
	case "hash":
		if strings.EqualFold(n.Value, "null") && n.Operator == "=" {
			return !item.Hash.Valid
		}
		if !item.Hash.Valid {
			return false
		}
		return compareString(item.Hash.String, n.Operator, n.Value)
	case "width":
		if strings.EqualFold(n.Value, "null") && n.Operator == "=" {
			return !item.Width.Valid
		}
		if !item.Width.Valid {
			return false
		}
		v, _ := strconv.ParseInt(n.Value, 10, 64)
		return compareInt(item.Width.Int64, n.Operator, v)
	case "height":
		if strings.EqualFold(n.Value, "null") && n.Operator == "=" {
			return !item.Height.Valid
		}
		if !item.Height.Valid {
			return false
		}
		v, _ := strconv.ParseInt(n.Value, 10, 64)
		return compareInt(item.Height.Int64, n.Operator, v)
	case "tag":
		// item.Tags contains all tags
		for _, t := range item.Tags {
			if compareString(t.Label, n.Operator, n.Value) {
				return true
			}
		}
		return false
	case "category":
		for _, t := range item.Tags {
			if compareString(t.Category, n.Operator, n.Value) {
				return true
			}
		}
		return false
	case "tags":
		if strings.ToLower(n.Value) == "none" {
			return len(item.Tags) == 0
		}
		return false
	case "tagcount":
		v, _ := strconv.ParseInt(n.Value, 10, 64)
		return compareInt(int64(len(item.Tags)), n.Operator, v)
	case "duplicates":
		// For in-memory evaluation, we need DuplicateCount to be populated
		// This is set by the caller when fetching items with duplicate counts
		v, _ := strconv.ParseInt(n.Value, 10, 64)
		return compareInt(item.DuplicateCount, n.Operator, v)
	case "pathdir":
		dir := filepath.Dir(item.Path)
		target := filepath.Clean(n.Value)
		// Simple check: is dir equal to target
		// Note: The SQL does strictly one level.
		// Go's filepath.Dir gives the parent.
		return strings.EqualFold(dir, target)
	case "transcript":
		// MediaItem doesn't carry the transcript column (GetItems never selects
		// it), so in-memory evaluation can't check it. The SQL side already
		// filtered; treat as satisfied rather than dropping every row on the
		// exists-condition slow path.
		return true
	case "faces", "dupe":
		// Face and duplicate-group rows live in their own tables; the SQL
		// side already filtered.
		return true
	case "mtime":
		if strings.EqualFold(n.Value, "null") && n.Operator == "=" {
			return !item.Mtime.Valid
		}
		if !item.Mtime.Valid {
			return false
		}
		if n.Operator == "LIKE" {
			return compareString(strconv.FormatInt(item.Mtime.Int64, 10), n.Operator, strings.ReplaceAll(n.Value, "%", "*"))
		}
		v, err := strconv.ParseInt(n.Value, 10, 64)
		return err == nil && compareInt(item.Mtime.Int64, n.Operator, v)
	case "filetype":
		ext := strings.ToLower(filepath.Ext(item.Path))
		for _, e := range extensionsForFiletype(n.Value) {
			if ext == e {
				return true
			}
		}
		return false
	case "orientation":
		if !item.Width.Valid || !item.Height.Valid || item.Width.Int64 <= 0 || item.Height.Int64 <= 0 {
			return false
		}
		switch orientationComparator(n.Value) {
		case ">":
			return item.Width.Int64 > item.Height.Int64
		case "<":
			return item.Width.Int64 < item.Height.Int64
		case "=":
			return item.Width.Int64 == item.Height.Int64
		}
		return false
	default:
		return true
	}
}

// orientationComparator maps an orientation: query value to the width-vs-height
// comparison that defines it. Unknown values return "" (matches nothing).
func orientationComparator(val string) string {
	switch strings.ToLower(val) {
	case "landscape":
		return ">"
	case "portrait":
		return "<"
	case "square":
		return "="
	default:
		return ""
	}
}

// extensionsForFiletype maps a filetype: query value to the path extensions it
// covers, from the one shared classification in mediaext. Keeping a private
// copy here is what made `filetype:image` quietly exclude .jfif while the
// thumbnailer happily rendered it. Unknown values return nil (match nothing).
// Exported so other packages can assert their own extension gates agree with
// what a filetype: query will actually select.
func ExtensionsForFiletype(val string) []string { return extensionsForFiletype(val) }

func extensionsForFiletype(val string) []string {
	switch strings.ToLower(val) {
	case "video":
		return mediaext.VideoExts()
	case "audio":
		return mediaext.AudioExts()
	case "image":
		return mediaext.ImageExts()
	default:
		return nil
	}
}

func (n *ConditionNode) HasExists() bool {
	return n.Column == "exists"
}

func (n *ConditionNode) HasDuplicates() bool {
	return n.Column == "duplicates"
}

// tagFilterKind classifies a parsed query for the fast tag-only path.
type tagFilterKind int

const (
	tagFilterNone tagFilterKind = iota // not a pure tag query — use the generic path
	tagFilterLeaf                      // a single tag:"x"
	tagFilterOr                        // tags joined only by OR (union)
	tagFilterAnd                       // tags joined only by AND (intersection)
)

// extractTagFilter reports whether `node` is composed *solely* of `tag:"x"`
// equality predicates joined by a single boolean operator (all-OR or all-AND).
// When it is, the swipe filter can be answered with a direct lookup on
// media_tag_by_category by tag_label, avoiding a full media-table scan with a
// correlated EXISTS per row. Anything else (wildcards/LIKE, NOT, mixed
// AND/OR, or any non-tag predicate) returns tagFilterNone so the caller falls
// back to the generic query builder.
func extractTagFilter(node Node) (labels []string, kind tagFilterKind) {
	switch n := node.(type) {
	case *ConditionNode:
		if n.Column == "tag" && n.Operator == "=" && n.Value != "" {
			return []string{n.Value}, tagFilterLeaf
		}
		return nil, tagFilterNone
	case *OrNode:
		l, lk := extractTagFilter(n.Left)
		r, rk := extractTagFilter(n.Right)
		// Both sides must be tag-only and must not contain an AND group —
		// mixing AND under OR isn't a flat union, so bail to the generic path.
		if lk == tagFilterNone || rk == tagFilterNone || lk == tagFilterAnd || rk == tagFilterAnd {
			return nil, tagFilterNone
		}
		return append(l, r...), tagFilterOr
	case *AndNode:
		l, lk := extractTagFilter(n.Left)
		r, rk := extractTagFilter(n.Right)
		// Both sides must be tag-only and must not contain an OR group.
		if lk == tagFilterNone || rk == tagFilterNone || lk == tagFilterOr || rk == tagFilterOr {
			return nil, tagFilterNone
		}
		return append(l, r...), tagFilterAnd
	default:
		// NotNode, nil, or anything else — not a pure tag query.
		return nil, tagFilterNone
	}
}

// Helper functions for comparison
func compareString(val, op, target string) bool {
	val = strings.ToLower(val)
	target = strings.ToLower(target)
	switch op {
	case "=":
		return val == target
	case "LIKE":
		// Simple glob matching
		match, _ := filepath.Match(target, val)
		return match
	default:
		return val == target
	}
}

func compareInt(val int64, op string, target int64) bool {
	switch op {
	case "=":
		return val == target
	case ">":
		return val > target
	case "<":
		return val < target
	case ">=":
		return val >= target
	case "<=":
		return val <= target
	default:
		return false
	}
}

type AndNode struct {
	Left, Right Node
}

func (n *AndNode) ToSQL() (string, []interface{}) {
	lSql, lArgs := n.Left.ToSQL()
	rSql, rArgs := n.Right.ToSQL()
	return "(" + lSql + " AND " + rSql + ")", append(lArgs, rArgs...)
}

func (n *AndNode) Evaluate(item MediaItem) bool {
	return n.Left.Evaluate(item) && n.Right.Evaluate(item)
}

func (n *AndNode) HasExists() bool {
	return n.Left.HasExists() || n.Right.HasExists()
}

func (n *AndNode) HasDuplicates() bool {
	return n.Left.HasDuplicates() || n.Right.HasDuplicates()
}

type OrNode struct {
	Left, Right Node
}

func (n *OrNode) ToSQL() (string, []interface{}) {
	lSql, lArgs := n.Left.ToSQL()
	rSql, rArgs := n.Right.ToSQL()
	return "(" + lSql + " OR " + rSql + ")", append(lArgs, rArgs...)
}

func (n *OrNode) Evaluate(item MediaItem) bool {
	return n.Left.Evaluate(item) || n.Right.Evaluate(item)
}

func (n *OrNode) HasExists() bool {
	return n.Left.HasExists() || n.Right.HasExists()
}

func (n *OrNode) HasDuplicates() bool {
	return n.Left.HasDuplicates() || n.Right.HasDuplicates()
}

type NotNode struct {
	Child Node
}

func (n *NotNode) ToSQL() (string, []interface{}) {
	cSql, cArgs := n.Child.ToSQL()
	return "NOT (" + cSql + ")", cArgs
}

func (n *NotNode) Evaluate(item MediaItem) bool {
	return !n.Child.Evaluate(item)
}

func (n *NotNode) HasExists() bool {
	return n.Child.HasExists()
}

func (n *NotNode) HasDuplicates() bool {
	return n.Child.HasDuplicates()
}
