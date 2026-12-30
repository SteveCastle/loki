# Building and packaging Lowkey

Run commands from the repository root. **Always set `LOKI_DREAM=1` before
building or packaging.** Webpack compiles the image generation flag into
the renderer. The media server build uses it to enable the Go `dream` tag.
Set it again in each new shell.

## Package the Electron app

For local packages set `LOKI_AUTO_UPDATE=0` to disable background updates.
Manual checks still work. Builds without this flag and CI builds keep auto
updates enabled.

On Windows, run these commands together in PowerShell.

```powershell
$env:LOKI_DREAM = '1'
$env:LOKI_AUTO_UPDATE = '0'
npm.cmd run package
```

On macOS or Linux, run `LOKI_DREAM=1 LOKI_AUTO_UPDATE=0 npm run package`.

- Use the default output directory, `release/build/`. Overwriting previous
  packaged builds is expected and authorized. Do not create backups,
  versioned directories, or alternate output paths.
- The package script checks binaries, cleans build outputs, builds the app,
  and runs electron-builder locally with publishing disabled. A separate
  build is unnecessary.
- The Windows cleanup script force-closes all Electron and Lowkey Media
  Viewer processes. Check for running apps first and avoid terminating
  unrelated sessions. If a file is locked, resolve the lock and retry in
  the same directory.
- Verify the new installer and unpacked app exist. On Windows, link the
  user to `release/build/win-unpacked/Lowkey Media Viewer.exe` and
  `release/build/Lowkey.Media.Viewer.Setup.<version>.exe`. Read the actual
  installer filename from the output directory.

## Other builds

With `LOKI_DREAM=1` set in the same shell, use `npm run build` for the
Electron bundles, `npm run build:web` for the web renderer, or
`npm run build:server` for the media server. Packaging Electron already
includes `studio/`. After changing Studio runtime files, run
`npm run studio:publish` to sync the separate `docs/studio/` copy.
