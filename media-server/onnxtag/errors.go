package onnxtag

import "errors"

// ErrUndecodable is returned (wrapped) when the file's image bytes cannot be
// decoded at all — extension/content mismatch, corrupt or truncated file.
// Callers may skip such files instead of failing the run. It lives in an
// untagged file so the cgo and non-cgo builds share the one sentinel.
var ErrUndecodable = errors.New("onnxtag: undecodable image")
