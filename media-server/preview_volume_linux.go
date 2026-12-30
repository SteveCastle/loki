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
	if remotePreviewPath(p) || unix.Statfs(p, &stat) != nil {
		return true
	}
	switch uint32(stat.Type) {
	case unix.NFS_SUPER_MAGIC, unix.CIFS_SUPER_MAGIC, unix.SMB2_SUPER_MAGIC, unix.CODA_SUPER_MAGIC, unix.V9FS_MAGIC, unix.FUSE_SUPER_MAGIC:
		return true
	}
	return false
}
