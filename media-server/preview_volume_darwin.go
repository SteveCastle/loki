package main

import (
	"golang.org/x/sys/unix"
	"strings"
)

func remotePreviewPath(p string) bool {
	return strings.HasPrefix(p, "s3://") || strings.HasPrefix(p, "//")
}
func remoteCacheVolume(p string) bool {
	var stat unix.Statfs_t
	return unix.Statfs(p, &stat) != nil || stat.Flags&unix.MNT_LOCAL == 0
}
