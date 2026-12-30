package main

import (
	"golang.org/x/sys/windows"
	"path/filepath"
	"strings"
	"sync"
)

var previewVolumes sync.Map

func remotePreviewPath(p string) bool {
	if strings.HasPrefix(p, "s3://") || strings.HasPrefix(filepath.ToSlash(p), "//") {
		return true
	}
	vol := filepath.VolumeName(p)
	if vol == "" {
		return false
	}
	if remote, ok := previewVolumes.Load(vol); ok {
		return remote.(bool)
	}
	drive, err := windows.UTF16PtrFromString(vol + "\\")
	remote := err == nil && windows.GetDriveType(drive) == windows.DRIVE_REMOTE
	previewVolumes.Store(vol, remote)
	return remote
}
func remoteCacheVolume(p string) bool { return remotePreviewPath(p) }
