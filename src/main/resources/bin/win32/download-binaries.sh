#!/bin/bash
# Script to download Windows binaries (FFmpeg + UnRAR)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FFMPEG_URL="https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
# gyan.dev intermittently serves GitHub Actions runner IPs an HTML block page
# WITH HTTP 200, so curl can't detect it by status — it broke the v2.28.2 and
# v2.29.0 release runs back to back. BtbN's auto-published GitHub build is the
# fallback: same GPL ffmpeg family, and github.com is always reachable from
# Actions. Both zips unpack as ffmpeg-*/bin/*.exe, so the copy globs below
# work for either source.
FFMPEG_FALLBACK_URL="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"
# RARLAB ships UnRAR for Windows as a self-extracting console SFX. The
# unversioned URL always points at the latest build; rarlab does not
# publish stable versioned URLs for this particular SFX. We run it with
# -s2 (fully silent) -d<dir> -y to drop UnRAR.exe into our bin/ without
# any GUI.
UNRAR_URL="https://www.rarlab.com/rar/unrarw64.exe"

echo "Downloading binaries for Windows..."

# Create temp directory
TEMP_DIR=$(mktemp -d)
trap "rm -rf $TEMP_DIR" EXIT

# --- FFmpeg ---
# Success means "downloaded AND is a real zip" — the block-page failure mode
# returns 200 with HTML, so integrity comes from listing the zip, not the HTTP code.
# Zip tools: unzip when the shell has it, else Windows' own bsdtar (System32,
# Windows 10+), which reads zips. The windows-latest runner's Git Bash dropped
# unzip in late 2026, and Git Bash's own tar is GNU tar, which can't read zips.
WIN_TAR="${SYSTEMROOT:-C:/Windows}/System32/tar.exe"
zip_test() {
  if command -v unzip >/dev/null 2>&1; then unzip -tq "$1" >/dev/null
  else "$WIN_TAR" -tf "$1" >/dev/null; fi
}
zip_extract() {
  if command -v unzip >/dev/null 2>&1; then unzip -q "$1" -d "$2"
  else "$WIN_TAR" -xf "$1" -C "$2"; fi
}
fetch_ffmpeg() {
  echo "Downloading FFmpeg from: $1"
  curl -fL --retry 3 --retry-delay 5 "$1" -o "$TEMP_DIR/ffmpeg.zip" &&
    zip_test "$TEMP_DIR/ffmpeg.zip"
}
if ! fetch_ffmpeg "$FFMPEG_URL"; then
  echo "Primary FFmpeg source failed or served a non-zip; trying fallback..."
  fetch_ffmpeg "$FFMPEG_FALLBACK_URL"
fi
echo "Extracting FFmpeg..."
zip_extract "$TEMP_DIR/ffmpeg.zip" "$TEMP_DIR"
cp "$TEMP_DIR"/ffmpeg-*/bin/ffmpeg.exe "$SCRIPT_DIR/"
cp "$TEMP_DIR"/ffmpeg-*/bin/ffprobe.exe "$SCRIPT_DIR/"

# --- UnRAR ---
echo "Downloading UnRAR from: $UNRAR_URL"
curl -L "$UNRAR_URL" -o "$TEMP_DIR/unrar-installer.exe"
echo "Extracting UnRAR.exe from installer..."
# Convert to a Windows path for the SFX so it can find the destination.
WIN_TARGET="$(cygpath -w "$TEMP_DIR/unrar-out" 2>/dev/null || echo "$TEMP_DIR/unrar-out")"
mkdir -p "$TEMP_DIR/unrar-out"
# -s2 = silent (no UI), -d<dir> = destination, -y = yes to all prompts.
"$TEMP_DIR/unrar-installer.exe" -s2 -d"$WIN_TARGET" -y || true
# The SFX exits non-zero in some headless environments even when extraction
# succeeds, so verify the binary landed instead of trusting the exit code.
if [ ! -f "$TEMP_DIR/unrar-out/UnRAR.exe" ]; then
  echo "Error: UnRAR.exe not found after running installer." >&2
  echo "If the SFX requires interactive consent in this environment," >&2
  echo "extract it manually and copy UnRAR.exe to $SCRIPT_DIR/unrar.exe" >&2
  exit 1
fi
cp "$TEMP_DIR/unrar-out/UnRAR.exe" "$SCRIPT_DIR/unrar.exe"

echo "✓ Windows binaries installed successfully!"
echo "  - ffmpeg.exe:  $(file "$SCRIPT_DIR/ffmpeg.exe" | cut -d: -f2-)"
echo "  - ffprobe.exe: $(file "$SCRIPT_DIR/ffprobe.exe" | cut -d: -f2-)"
echo "  - unrar.exe:   $(file "$SCRIPT_DIR/unrar.exe" | cut -d: -f2-)"
