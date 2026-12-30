import path from 'path';
import fs from 'fs';
import os from 'os';
import {
  app,
  BrowserWindow,
  shell,
  ipcMain,
  protocol,
  dialog,
  net,
  IpcMainInvokeEvent,
} from 'electron';
import invariant from 'tiny-invariant';
import Store from 'electron-store';
import { ManagedPreviews } from './managed-previews';
import MenuBuilder from './menu';
import { resolveHtmlPath } from './util';
import { openExternalLink } from './open-external';
import {
  registerSessionStoreHandlers,
  setupSessionStoreLifecycle,
} from './sessionStore';
import { cleanupArchives } from './archives';
import { registerSubtitleHandlers } from './subtitles';
import { logEvent, installGlobalErrorHandlers } from './errorLog';
import { withTimeout } from './async-timeout';
import { isValidFilePath, filePathFromArgv } from './file-handling';
import { registerStudioProtocol, openStudioWindow } from './studio-window';
import { openSceneWindow, registerScenePickRelay } from './scene-window';
import { registerPickWindows } from './pick-window';
import { registerWallpaperHandlers } from './wallpaper';
import {
  autoStartServer,
  registerServerInstallHandlers,
} from './server-install';
import { registerServerLoginHandlers } from './server-login';
import { heicDisplayFile, isHeicPath } from './heic';
import { registerPlayableVideos } from './playable-video';
import {
  mark,
  getBootId,
  appVersion,
  startLoopLagSampler,
  finishLaunchTrace,
  traceMediaRead,
  describeLaunch,
} from './startup-trace';

import type { Database } from './database';

// Prevent hard crashes from unhandled errors in the main process, and persist
// them to <userData>/app-log.jsonl so field hangs/crashes can be diagnosed.
installGlobalErrorHandlers();

// One PROCESS only — but as many windows as the user wants. Every process
// shares the same userData dir, and the first process's storage service holds
// the profile's Local Storage leveldb EXCLUSIVELY for its whole lifetime — a
// second process can't open it, so its renderer's first localStorage read
// blocked ~5.6s in Chromium's locked-file retry loop (stalling first media
// behind it) and then fell back to in-memory storage whose writes were
// silently lost. (Two processes also fight over dream.sqlite, config.json,
// and session.json.) So a second launch quits itself and the running process
// opens a NEW WINDOW for it instead — same one-window-per-open UX, one
// storage service.
const gotSingleInstanceLock = app.requestSingleInstanceLock();
if (!gotSingleInstanceLock) {
  app.quit();
}

app.on('second-instance', (_event, argv) => {
  // Skip the exe (packaged) or the exe + app path (dev), same as the boot
  // path's process.argv handling.
  const forwardedPath = filePathFromArgv(argv, app.isPackaged ? 1 : 2);
  logEvent({
    level: 'info',
    scope: 'main:second-instance',
    message: 'second launch opens a new window in the running instance',
    data: { forwardedPath },
  });
  // A launch can race our own startup; whenReady is settled in the common case.
  app.whenReady().then(() => createWindow({ launchFile: forwardedPath }));
});

// Register custom protocol schemes as privileged (must be done before app ready)
protocol.registerSchemesAsPrivileged([
  {
    scheme: 'gsm',
    privileges: {
      standard: true,
      secure: true,
      supportFetchAPI: true,
      stream: true,
      bypassCSP: true,
    },
  },
  {
    // Serves the bundled Lowkey Studio app (see studio-window.ts). `secure`
    // matters: the studio needs a secure context for WebGPU + ES modules.
    scheme: 'studio',
    privileges: {
      standard: true,
      secure: true,
      supportFetchAPI: true,
      stream: true,
      bypassCSP: true,
    },
  },
]);

// Expose HTMLMediaElement.audioTracks / videoTracks to renderer code.
// Without this flag Chromium leaves these collections empty even on
// MP4 files that contain multiple audio streams.
app.commandLine.appendSwitch('enable-blink-features', 'AudioVideoTracks');

// Heavy modules (database implementation, media, taxonomy, metadata, load-files)
// are dynamically imported when needed to speed up cold start.

// app.commandLine.appendSwitch('remote-debugging-port', '8315');

let db: Database | null = null;
let macPath = '';

// Launch-path timing lives in startup-trace.ts; see the header there for what
// is measured and why. Start the event-loop sampler immediately: the stalls
// worth catching happen during module loading and DB init, before any window
// exists.
const markLaunch = (name: string, data?: Record<string, unknown>) =>
  mark(name, data);
startLoopLagSampler();

// Imported on use, not at module load. electron-updater drags in ~580KB of
// dependencies (js-yaml, semver, fs-extra, builder-util-runtime, sax,
// electron-log) — about a third of the main bundle — and every byte of it was
// being parsed before the app could create a window, for a check that
// deliberately doesn't run until 1.5s after first paint. Nothing on the path to
// showing the user their file needs any of it.
async function checkForUpdatesInBackground() {
  try {
    const [{ autoUpdater }, { default: log }] = await Promise.all([
      import('electron-updater'),
      import('electron-log'),
    ]);
    log.transports.file.level = 'info';
    autoUpdater.logger = log;
    // checkForUpdatesAndNotify rejects when the release has no update manifest
    // (e.g. a 404 on latest.yml for a build published without one). Swallow it:
    // a failed update check is non-fatal and shouldn't pollute the error log.
    await autoUpdater.checkForUpdatesAndNotify();
  } catch (err) {
    logEvent({
      level: 'warn',
      scope: 'main:autoUpdater',
      message: 'update check failed',
      error: err,
    });
  }
}

// The FIRST window. Windows opened later (a second launch, macOS open-file)
// are tracked only by the OS; window-scoped IPC must resolve the sender's
// window, never assume this one.
let mainWindow: BrowserWindow | null = null;

// Launch file per secondary window, keyed by webContents id. An entry exists
// for EVERY secondary window — '' means "opened with nothing" — so
// get-boot-args can tell them apart from the primary window, whose file comes
// from process.argv/macPath.
const windowLaunchFiles = new Map<number, string>();

// The window an IPC request came from. Frameless windows drive their own
// chrome (close/minimize/fullscreen) over IPC, so acting on `mainWindow` here
// would let window B's buttons operate window A.
const senderWindow = (event: { sender: Electron.WebContents }) =>
  BrowserWindow.fromWebContents(event.sender);

// Persist renderer-side errors and load failures to the same app-log.jsonl as
// main-process errors. The renderer forwards window.onerror, unhandled
// rejections, and failed IPC invokes here (see preload + platform.ts).
ipcMain.on('log-event', (_event, entry) => {
  try {
    logEvent({
      level: entry?.level ?? 'error',
      scope: `renderer:${entry?.scope ?? 'unknown'}`,
      message: String(entry?.message ?? ''),
      data: entry?.data ?? null,
      error: entry?.error ?? null,
    });
  } catch {
    // never let logging throw
  }
});

// Make Main Process Args available to renderer process.
ipcMain.handle('get-main-args', () => {
  return process.argv;
});

ipcMain.handle('get-mac-path', () => {
  return macPath;
});

// Boot args in ONE synchronous call. The preload used to assemble
// window.appArgs from three sequential `invoke`s, which (a) cost three IPC
// round trips on the critical path and (b) raced the renderer bundle: appArgs
// is read at module-eval time, so a late reply meant `initialFile` came up
// empty and the file the user double-clicked never opened. sendSync runs
// before the page's own scripts, so the value is always there in time.
ipcMain.on('get-boot-args', (event) => {
  // Secondary windows (a forwarded second launch, macOS open-file) have their
  // own launch file — possibly '' for "opened with nothing", which must NOT
  // fall back to the primary launch's argv. `undefined` means primary.
  const launchFile = windowLaunchFiles.get(event.sender.id);
  event.returnValue = {
    argv: process.argv,
    macPath,
    appUserData: app.getPath('userData'),
    // Lets the renderer's startup marks join the main process's timeline.
    // Secondary windows get a derived id so their marks can't garble the real
    // launch's merged report.
    bootId:
      launchFile === undefined
        ? getBootId()
        : `${getBootId()}-w${event.sender.id}`,
    appVersion: appVersion(),
    launchFile,
  };
});

// A job result's "open" link (renderer platform.openInNewWindow): show that
// file in a NEW window, leaving the requesting window's view alone. Same
// secondary-window path as a forwarded second launch.
ipcMain.on('open-media-window', (_event, args) => {
  const raw = Array.isArray(args) ? args[0] : undefined;
  if (typeof raw !== 'string' || !raw) return;
  const launchFile = path.normalize(raw);
  if (!isValidFilePath(launchFile)) return;
  createWindow({ launchFile });
});

// The renderer reports when the user can actually see their media (or that it
// gave up waiting), which is the only true end of the launch. `args` is the
// array the preload's sendMessage wraps around its payload.
ipcMain.on('startup-first-media', (event, args) => {
  // Only the primary window's first media ends THE launch trace; a window
  // opened mid-session reporting in must not append a second trace-end.
  if (windowLaunchFiles.has(event.sender.id)) return;
  const reason = Array.isArray(args) ? args[0]?.reason : undefined;
  finishLaunchTrace(typeof reason === 'string' ? reason : 'first-media');
});

ipcMain.handle('capture-region', async (event, [rect]) => {
  // rect is in renderer CSS pixels; capturePage expects the same space.
  const r = {
    x: Math.round(rect.x),
    y: Math.round(rect.y),
    width: Math.round(rect.width),
    height: Math.round(rect.height),
  };
  if (r.width <= 0 || r.height <= 0) return null;
  const image = await event.sender.capturePage(r);
  return image.toPNG(); // Buffer; serialized to the renderer as a Uint8Array
});

// Window Controls
ipcMain.on('shutdown', async (event) => {
  // The close button closes ITS window; the app quits with the last one
  // (window-all-closed handles non-darwin; quitting explicitly here keeps the
  // historical close-button-quits behavior on macOS too).
  const win = senderWindow(event);
  if (win && BrowserWindow.getAllWindows().length > 1) {
    win.close();
  } else {
    app.quit();
  }
});

ipcMain.on('minimize', async (event) => {
  const win = senderWindow(event);
  if (os.platform() === 'darwin') {
    if (win?.isFullScreen()) {
      win.once('leave-full-screen', function () {
        win?.minimize();
      });
      win?.setFullScreen(false);
    } else {
      win?.minimize();
    }
  } else {
    win?.minimize();
  }
});

registerWallpaperHandlers();
registerScenePickRelay();
registerPickWindows({
  preload: app.isPackaged
    ? path.join(__dirname, 'preload.js')
    : path.join(__dirname, '../../.erb/dll/preload.js'),
  icon: app.isPackaged
    ? path.join(process.resourcesPath, 'assets', 'icon-window.png')
    : path.join(__dirname, '../../assets', 'icon-window.png'),
  // Not the primary window: no launch file (it restores the last session) and
  // its marks stay out of the launch trace.
  onCreate: (win) => {
    const id = win.webContents.id;
    windowLaunchFiles.set(id, '');
    win.on('closed', () => windowLaunchFiles.delete(id));
  },
});

ipcMain.on('open-external', async (event, args) => {
  const url = args[0];
  shell.openExternal(url);
});

ipcMain.on('show-item-in-folder', async (event, args) => {
  const filePath = args[0];
  if (filePath) shell.showItemInFolder(filePath);
});

// Launch Lowkey Studio in its own window with the given media auto-imported.
ipcMain.on('open-studio', async (_event, args) => {
  openStudioWindow(Array.isArray(args) ? args.filter((p) => typeof p === 'string') : []);
});

// Open the Scene editor (mask regions of a still, edit and animate them) in
// its own window: args = [mediaPath, videoTimeSeconds].
ipcMain.on('open-scene-editor', async (_event, args) => {
  const [mediaPath, time] = Array.isArray(args) ? args : [];
  if (typeof mediaPath !== 'string' || !mediaPath) return;
  openSceneWindow(mediaPath, Number(time) || 0, {
    preload: app.isPackaged
      ? path.join(__dirname, 'preload.js')
      : path.join(__dirname, '../../.erb/dll/preload.js'),
    icon: app.isPackaged
      ? path.join(process.resourcesPath, 'assets', 'icon-window.png')
      : path.join(__dirname, '../../assets', 'icon-window.png'),
    // Not the primary window: get-boot-args must not hand it the launch file
    // (or let its marks join the launch trace).
    onCreate: (win) => {
      const id = win.webContents.id;
      windowLaunchFiles.set(id, '');
      win.on('closed', () => windowLaunchFiles.delete(id));
    },
  });
});

ipcMain.on('toggle-fullscreen', async (event) => {
  const win = senderWindow(event);
  win?.setFullScreen(!win?.isFullScreen());
});

ipcMain.on('set-always-on-top', async (event, args) => {
  const win = senderWindow(event);
  const alwaysOnTop = args[0];
  const wasFullScreen = win?.isFullScreen();
  const wasFocused = win?.isFocused();

  console.log(
    `Setting always-on-top to: ${alwaysOnTop}, fullscreen: ${wasFullScreen}`
  );

  // Always apply the setting, even in fullscreen mode
  win?.setAlwaysOnTop(alwaysOnTop);

  // If the window was focused before and we're enabling always-on-top, ensure it stays focused
  if (wasFocused && alwaysOnTop) {
    win?.focus();
  }
});

// Electron Store Provider (for settings/config)
const store = new Store();
registerServerInstallHandlers(store);
registerServerLoginHandlers();

// Session Store Provider (for ephemeral session data like library, cursor, etc.)
registerSessionStoreHandlers();
registerSubtitleHandlers();
setupSessionStoreLifecycle();
// These are SYNCHRONOUS from the renderer (sendSync), and the batched one runs
// before the state machine exists — getInitialContext is built from it. A throw
// here (electron-store re-parses config.json on access, so a file truncated by
// a crash or a force-quit mid-write throws "Unexpected end of JSON input")
// leaves returnValue unset, which silently hands the renderer `undefined` for
// every setting INCLUDING dbPath — and the app then boots a different database
// with no visible error. Log loudly rather than fail quietly.
const storeReadFailed = (scope: string, err: unknown) => {
  logEvent({
    scope: `ipc:${scope}`,
    message:
      'reading config.json failed — settings will fall back to defaults ' +
      '(is the file truncated?)',
    error: err,
  });
};

ipcMain.on('electron-store-get', async (event, key, defaultValue) => {
  try {
    event.returnValue = store.get(key, defaultValue);
  } catch (err) {
    storeReadFailed('electron-store-get', err);
    event.returnValue = defaultValue;
  }
});
let previewService: ManagedPreviews | undefined;
ipcMain.on('cancel-media-preview', (event, requestId: string) => {
  previewService?.unsubscribe(event.sender.id + ':' + requestId);
});
ipcMain.on('media-preview-access', (_, items) => {
  if (Array.isArray(items)) previewService?.touch(items);
});
ipcMain.on('electron-store-set', async (event, key, val) => {
  try {
    store.set(key, val);
    if (key === 'authToken' || key === 'regenerateMediaCache') previewService?.invalidateSettings();
  } catch (err) {
    storeReadFailed('electron-store-set', err);
  }
});

// Batched synchronous get to reduce startup IPC roundtrips
ipcMain.on('electron-store-get-many', async (event, keyDefaultPairs) => {
  const pairs: [string, any][] = Array.isArray(keyDefaultPairs)
    ? keyDefaultPairs
    : [];
  const result: { [key: string]: any } = {};
  try {
    for (const [k, def] of pairs) {
      result[k] = store.get(k, def);
    }
  } catch (err) {
    // Fall back to the defaults the renderer asked for rather than an empty
    // object: `undefined` settings are worse than the documented defaults.
    for (const [k, def] of pairs) {
      if (!(k in result)) result[k] = def;
    }
    storeReadFailed('electron-store-get-many', err);
  }
  event.returnValue = result;
});

ipcMain.handle('get-user-data-path', async () => {
  return app.getPath('userData');
});

registerPlayableVideos();

// Check for updates from GitHub releases
ipcMain.handle('check-for-updates', async () => {
  const currentVersion = app.getVersion();

  try {
    const response = await net.fetch(
      'https://api.github.com/repos/stevecastle/loki/releases/latest',
      {
        headers: {
          'User-Agent': 'Lowkey-Media-Viewer',
          Accept: 'application/vnd.github.v3+json',
        },
      }
    );

    if (!response.ok) {
      return {
        currentVersion,
        latestVersion: null,
        updateAvailable: false,
        error: `GitHub API error: ${response.status}`,
      };
    }

    const data = (await response.json()) as { tag_name?: string };
    const latestTag = data.tag_name || '';
    // Remove 'v' prefix if present for comparison
    const latestVersion = latestTag.replace(/^v/, '');

    // Compare versions (simple semver comparison)
    const current = currentVersion.split('.').map(Number);
    const latest = latestVersion.split('.').map(Number);

    let updateAvailable = false;
    for (let i = 0; i < Math.max(current.length, latest.length); i++) {
      const c = current[i] || 0;
      const l = latest[i] || 0;
      if (l > c) {
        updateAvailable = true;
        break;
      } else if (c > l) {
        // Current version is ahead (dev build)
        break;
      }
    }

    return {
      currentVersion,
      latestVersion,
      updateAvailable,
      error: null,
    };
  } catch (err) {
    return {
      currentVersion,
      latestVersion: null,
      updateAvailable: false,
      error: err instanceof Error ? err.message : 'Unknown error',
    };
  }
});

// Initialize a new DB
ipcMain.handle('load-db', async (event, args) => {
  const dbPath = args[0];
  console.log('LOADING DB:', dbPath);
  //create path if it doesn't exist

  const dir = path.dirname(dbPath);
  await fs.promises.mkdir(dir, { recursive: true });
  markLaunch('load-db-invoked');
  // Lazy import database implementation to reduce cold-start cost
  const dbModule = await import('./database');
  const { retryAsync, isDatabaseLockedError } = await import('./db-retry');
  markLaunch('db-module-loaded');

  // The Go media-server can hold a write lock on the same dream.sqlite while
  // the app starts. busy_timeout (set in Database) waits each attempt out;
  // this retry rides out a lock that outlasts a single busy_timeout window so
  // a transient lock never leaves the renderer stuck on a blank loading screen.
  //
  // Overall timeout: a lock SQLite never resolves (or a busy_timeout the driver
  // ignores for certain lock types) would otherwise leave this promise pending
  // forever — the renderer's loadingDB state has an onError escape but no way to
  // react to a hang. The timeout converts that hang into a rejection so the
  // renderer falls back to manual DB selection instead of spinning forever.
  // 60s comfortably covers 5 retries (each up to a 5s busy_timeout + backoff).
  const LOAD_DB_TIMEOUT_MS = 60_000;
  logEvent({ level: 'info', scope: 'ipc:load-db', message: 'load-db start', data: { dbPath } });
  try {
    db = await withTimeout(
      retryAsync(
        async () => {
          const candidate = new dbModule.Database(dbPath);
          try {
            await candidate.ready; // open + busy_timeout + WAL before migrating
            await dbModule.initDB(candidate);
            return candidate;
          } catch (e) {
            // Drop the half-open handle before retrying so we don't leak the
            // connection or hold our own lock across attempts.
            await candidate.close().catch(() => undefined);
            throw e;
          }
        },
        {
          retries: 5,
          isRetryable: isDatabaseLockedError,
          baseDelayMs: 300,
          onRetry: (err, attempt, delayMs) => {
            console.warn(
              `[load-db] database locked, retry ${attempt} in ${delayMs}ms:`,
              (err as Error)?.message
            );
            logEvent({
              level: 'warn',
              scope: 'ipc:load-db',
              message: `database locked, retry ${attempt} in ${delayMs}ms`,
              error: err,
            });
          },
        }
      ),
      LOAD_DB_TIMEOUT_MS,
      'load-db'
    );
  } catch (err) {
    // Surface to the renderer (onError -> manualSetup) and record why.
    logEvent({ scope: 'ipc:load-db', message: 'load-db failed', data: { dbPath }, error: err });
    throw err;
  }
  logEvent({ level: 'info', scope: 'ipc:load-db', message: 'load-db ready', data: { dbPath } });
  ipcMain.removeHandler('load-media-by-tags');
  ipcMain.removeHandler('refresh-library');
  ipcMain.removeHandler('load-media-by-description-search');
  ipcMain.removeHandler('load-tags-by-media-path');
  ipcMain.removeHandler('copy-file-into-clipboard');
  ipcMain.removeHandler('load-taxonomy');
  ipcMain.removeHandler('load-categories');
  ipcMain.removeHandler('load-category-tags');
  ipcMain.removeHandler('load-all-tags');
  ipcMain.removeHandler('get-tag');
  ipcMain.removeHandler('get-tag-count');
  ipcMain.removeHandler('get-category-count');
  ipcMain.removeHandler('create-tag');
  ipcMain.removeHandler('create-category');
  ipcMain.removeHandler('create-assignment');
  ipcMain.removeHandler('delete-assignment');
  ipcMain.removeHandler('update-assignment-weight');
  ipcMain.removeHandler('update-tag-weight');
  ipcMain.removeHandler('fetch-tag-preview');
  ipcMain.removeHandler('update-timestamp');
  ipcMain.removeHandler('remove-timestamp');
  ipcMain.removeHandler('fetch-media-preview');
  previewService?.close();
  previewService = new ManagedPreviews(dbPath, store);
  ipcMain.removeHandler('add-media');
  ipcMain.removeHandler('record-battle');
  ipcMain.removeHandler('update-description');
  ipcMain.removeHandler('update-transcript');
  ipcMain.removeHandler('select-new-path');
  ipcMain.removeHandler('rename-category');
  ipcMain.removeHandler('delete-category');
  ipcMain.removeHandler('rename-tag');
  ipcMain.removeHandler('move-tag');
  ipcMain.removeHandler('order-tags');
  ipcMain.removeHandler('delete-tag');
  ipcMain.removeHandler('create-job');
  ipcMain.removeHandler('list-thumbnails');
  ipcMain.removeHandler('regenerate-thumbnail');
  ipcMain.removeHandler('delete-file');
  ipcMain.removeHandler('forget-media');
  ipcMain.removeHandler('merge-item-metadata');
  ipcMain.removeHandler('move-media');
  ipcMain.removeHandler('load-files');
  ipcMain.removeHandler('load-file-metadata');
  ipcMain.removeHandler('load-gif-metadata');
  ipcMain.removeHandler('import-files');
  ipcMain.removeHandler('update-tag-description');
  ipcMain.removeHandler('update-category-description');
  ipcMain.removeHandler('update-category-tag-view-mode');
  ipcMain.removeHandler('update-category-tag-grouping');
  ipcMain.removeHandler('update-category-thumbnail-shape');
  ipcMain.removeHandler('load-tag-groups');
  ipcMain.removeHandler('create-tag-group');
  ipcMain.removeHandler('rename-tag-group');
  ipcMain.removeHandler('delete-tag-group');
  ipcMain.removeHandler('update-tag-group-weight');
  ipcMain.removeHandler('update-tag-group-hidden');
  ipcMain.removeHandler('update-tag-group-view-mode');
  ipcMain.removeHandler('set-tag-group');
  ipcMain.removeHandler('apply-elo-ordering');
  ipcMain.removeHandler('consolidate-tag-files');
  ipcMain.removeHandler('consolidate-category-files');
  ipcMain.removeHandler('load-media-by-query');

  // Dynamically import heavy modules in parallel and register handlers
  const [mediaModule, taxonomyModule, metadataModule, loadFilesModule] =
    await Promise.all([
      import('./media'),
      import('./taxonomy'),
      import('./metadata'),
      import('./load-files'),
    ]);
  markLaunch('handler-modules-loaded');

  // Register Media Events
  ipcMain.handle('load-files', loadFilesModule.loadFiles(db));
  ipcMain.removeAllListeners('cancel-load-files');
  ipcMain.on('cancel-load-files', loadFilesModule.cancelLoadFiles);
  ipcMain.handle('refresh-library', loadFilesModule.refreshLibrary(db));
  ipcMain.handle('load-media-by-tags', mediaModule.loadMediaByTags(db));
  ipcMain.handle(
    'load-media-by-description-search',
    mediaModule.loadMediaByDescriptionSearch(db)
  );
  ipcMain.handle('load-media-by-query', mediaModule.loadMediaByQuery(db));
  // Library queries run on per-window interruptible lanes against this DB.
  const queryLanes = await import('./media-query-lanes');
  queryLanes.setMediaQueryDbPath(dbPath);
  const { setCountDbPath } = await import('./count-lane');
  setCountDbPath(dbPath);
  ipcMain.removeHandler('cancel-media-query');
  ipcMain.handle('cancel-media-query', (event) =>
    queryLanes.cancelMediaQuery(event.sender)
  );
  ipcMain.handle('record-battle', mediaModule.recordBattle(db));
  ipcMain.handle('update-description', mediaModule.updateDescription(db));
  ipcMain.handle('update-transcript', mediaModule.updateTranscript(db));
  ipcMain.handle(
    'copy-file-into-clipboard',
    mediaModule.copyFileIntoClipboard()
  );
  ipcMain.handle('delete-file', mediaModule.deleteMedia(db));
  ipcMain.handle('forget-media', mediaModule.forgetMedia(db));
  ipcMain.handle('merge-item-metadata', mediaModule.mergeItemMetadata(db));
  ipcMain.handle('move-media', mediaModule.moveMedia(db));
  ipcMain.handle('import-files', mediaModule.importFiles(db));

  // Register Metadata/Taxonomy Events
  ipcMain.handle(
    'load-tags-by-media-path',
    taxonomyModule.loadTagsByMediaPath(db)
  );
  ipcMain.handle('load-categories', taxonomyModule.loadCategories(db));
  ipcMain.handle('load-category-tags', taxonomyModule.loadCategoryTags(db));
  ipcMain.handle('load-all-tags', taxonomyModule.loadAllTags(db));
  ipcMain.handle('get-tag', taxonomyModule.getTag(db));
  ipcMain.handle('get-tag-count', taxonomyModule.getTagCount(db));
  ipcMain.handle('get-category-count', taxonomyModule.getCategoryCount(db));
  ipcMain.handle('create-tag', taxonomyModule.createTag(db));
  ipcMain.handle('create-category', taxonomyModule.createCategory(db));
  const previews = previewService;
  const fetchPreview = mediaModule.fetchMediaPreview(db, store, previews);
  const assignmentChange = <T extends unknown[], R>(handler: (...args: T) => Promise<R>) =>
    async (...args: T) => {
      const result = await handler(...args);
      previews.tagsChanged();
      return result;
    };
  ipcMain.handle(
    'create-assignment',
    assignmentChange(taxonomyModule.createAssignment(db, fetchPreview))
  );
  ipcMain.handle('delete-assignment', assignmentChange(taxonomyModule.deleteAssignment(db)));
  ipcMain.handle(
    'update-assignment-weight',
    assignmentChange(taxonomyModule.updateAssignmentWeight(db))
  );
  ipcMain.handle('update-tag-weight', taxonomyModule.updateTagWeight(db));
  ipcMain.handle('fetch-tag-preview', taxonomyModule.fetchTagPreview(db));
  ipcMain.handle('update-timestamp', assignmentChange(taxonomyModule.updateTimestamp(db)));
  ipcMain.handle('remove-timestamp', assignmentChange(taxonomyModule.removeTimestamp(db)));
  ipcMain.handle(
    'fetch-media-preview',
    fetchPreview
  );
  ipcMain.handle('list-thumbnails', mediaModule.listThumbnails(store, previews));
  ipcMain.handle(
    'regenerate-thumbnail',
    mediaModule.regenerateThumbnail(store, previewService)
  );
  ipcMain.handle('load-file-metadata', metadataModule.loadFileMetaData(db));
  ipcMain.handle('load-gif-metadata', metadataModule.loadGifMetadata());

  ipcMain.handle(
    'select-new-path',
    taxonomyModule.selectNewPath(mainWindow)
  );
  ipcMain.handle('rename-category', taxonomyModule.renameCategory(db));
  ipcMain.handle('delete-category', assignmentChange(taxonomyModule.deleteCategory(db)));
  ipcMain.handle('rename-tag', taxonomyModule.renameTag(db));
  ipcMain.handle('move-tag', taxonomyModule.moveTag(db));
  ipcMain.handle('order-tags', taxonomyModule.orderTags(db));
  ipcMain.handle('delete-tag', assignmentChange(taxonomyModule.deleteTag(db)));
  ipcMain.handle(
    'update-tag-description',
    taxonomyModule.updateTagDescription(db)
  );
  ipcMain.handle(
    'update-category-description',
    taxonomyModule.updateCategoryDescription(db)
  );
  ipcMain.handle(
    'update-category-tag-view-mode',
    taxonomyModule.updateCategoryTagViewMode(db)
  );
  ipcMain.handle(
    'update-category-tag-grouping',
    taxonomyModule.updateCategoryTagGrouping(db)
  );
  ipcMain.handle(
    'update-category-thumbnail-shape',
    taxonomyModule.updateCategoryThumbnailShape(db)
  );
  ipcMain.handle('load-tag-groups', taxonomyModule.loadTagGroups(db));
  ipcMain.handle('create-tag-group', taxonomyModule.createTagGroup(db));
  ipcMain.handle('rename-tag-group', taxonomyModule.renameTagGroup(db));
  ipcMain.handle('delete-tag-group', taxonomyModule.deleteTagGroup(db));
  ipcMain.handle(
    'update-tag-group-weight',
    taxonomyModule.updateTagGroupWeight(db)
  );
  ipcMain.handle(
    'update-tag-group-hidden',
    taxonomyModule.updateTagGroupHidden(db)
  );
  ipcMain.handle(
    'update-tag-group-view-mode',
    taxonomyModule.updateTagGroupViewMode(db)
  );
  ipcMain.handle('set-tag-group', taxonomyModule.setTagGroup(db));
  ipcMain.handle('apply-elo-ordering', taxonomyModule.applyEloOrdering(db));
  ipcMain.handle(
    'consolidate-tag-files',
    taxonomyModule.consolidateTagFiles(db)
  );
  ipcMain.handle(
    'consolidate-category-files',
    taxonomyModule.consolidateCategoryFiles(db)
  );
  if (!mainWindow) return;
  // Job creation removed - now handled by external job runner service
});

type SelectDBInput = [string | undefined];
ipcMain.handle(
  'select-db',
  async (event: IpcMainInvokeEvent, args: SelectDBInput) => {
    const win = senderWindow(event) ?? mainWindow;
    invariant(win, 'no window to parent the dialog to');
    const defaultPath = args[0];
    const result = await dialog.showOpenDialog(win, {
      properties: ['openFile', 'promptToCreate', 'dontAddToRecent'],
      defaultPath,
      filters: [{ name: 'Lowkey Media Database', extensions: ['sqlite'] }],
    });

    if (!result.canceled) {
      console.log('SELECTED FILE PATH:', result);
      return result.filePaths[0];
    } else {
      return null;
    }
  }
);

// Handle file selection event from renderer process
type SelectFileInput = [string | undefined];
ipcMain.handle(
  'select-file',
  async (event: IpcMainInvokeEvent, args: SelectFileInput) => {
    const win = senderWindow(event) ?? mainWindow;
    invariant(win, 'no window to parent the dialog to');
    const defaultPath = args[0];
    const result = await dialog.showOpenDialog(win, {
      properties: ['openFile'],
      defaultPath,
      filters: [
        {
          name: 'Media',
          extensions: [
            'jpg',
            'jpeg',
            'png',
            'gif',
            'bmp',
            'svg',
            'jfif',
            'pjpeg',
            'pjp',
            'webp',
            'avif',
            'heic',
            'heif',
            'mp4',
            'mov',
            'mkv',
            'webm',
            'cbz',
            'zip',
          ],
        },

        {
          name: 'Images',
          extensions: [
            'jpg',
            'jpeg',
            'png',
            'gif',
            'bmp',
            'svg',
            'jfif',
            'pjpeg',
            'pjp',
            'webp',
            'avif',
            'heic',
            'heif',
          ],
        },
        { name: 'Movies', extensions: ['mp4', 'mkv', 'webm', 'mov'] },
        { name: 'Archives', extensions: ['cbz', 'zip'] },
        { name: 'All Files', extensions: ['*'] },
      ],
    });

    if (!result.canceled) {
      return result.filePaths[0];
    } else {
      return null;
    }
  }
);

// The Scene editor's voice reference: an audio file, or a video whose
// soundtrack holds the voice.
ipcMain.handle('select-voice-file', async (event: IpcMainInvokeEvent) => {
  const win = senderWindow(event) ?? mainWindow;
  invariant(win, 'no window to parent the dialog to');
  const result = await dialog.showOpenDialog(win, {
    title: 'Choose a voice',
    properties: ['openFile'],
    filters: [
      { name: 'Audio or video', extensions: ['wav', 'mp3', 'm4a', 'aac', 'flac', 'ogg', 'opus', 'mp4', 'mov', 'mkv', 'webm'] },
      { name: 'All Files', extensions: ['*'] },
    ],
  });
  return result.canceled ? null : result.filePaths[0];
});

// Handle directory selection event from renderer process
type SelectDirectoryInput = [string | undefined];
ipcMain.handle(
  'select-directory',
  async (event: IpcMainInvokeEvent, args: SelectDirectoryInput) => {
    const win = senderWindow(event) ?? mainWindow;
    invariant(win, 'no window to parent the dialog to');
    const defaultPath = args[0];
    const result = await dialog.showOpenDialog(win, {
      properties: ['openDirectory'],
      defaultPath,
    });

    if (!result.canceled) {
      return result.filePaths[0];
    } else {
      return null;
    }
  }
);

if (process.env.NODE_ENV === 'production') {
  const sourceMapSupport = require('source-map-support');
  sourceMapSupport.install();
}

const isDebug =
  process.env.NODE_ENV === 'development' || process.env.DEBUG_PROD === 'true';

if (isDebug) {
  require('electron-debug')();
  app.commandLine.appendSwitch('inspect');
}

// Opens an app window. The first window of the process is the PRIMARY: it
// owns the launch trace and reads its file from process.argv/macPath. Later
// calls (a forwarded second launch, macOS open-file) open SECONDARY windows
// whose launch file — including '' for "nothing" — arrives via
// `options.launchFile` and reaches the renderer through get-boot-args.
const createWindow = async (options?: { launchFile?: string }) => {
  if (isDebug) {
    // await installExtensions();
  }
  const primary = mainWindow === null;

  const RESOURCES_PATH = app.isPackaged
    ? path.join(process.resourcesPath, 'assets')
    : path.join(__dirname, '../../assets');

  const getAssetPath = (...paths: string[]): string => {
    return path.join(RESOURCES_PATH, ...paths);
  };

  // Launch-trace marks describe THE launch; a window opened mid-session
  // logging them would append stale marks to a finished trace.
  if (primary) markLaunch('creating-window');
  const win = new BrowserWindow({
    show: false,
    width: 1024,
    height: 728,
    fullscreen: true,
    frame: false,
    titleBarStyle: 'hidden',
    // A 256px icon, NOT assets/icon.png. That file is 1849x1850 (it exists at
    // that size because electron-builder needs a large source to generate .icns
    // / .ico at package time), and BrowserWindow decodes and rescales whatever
    // it is handed SYNCHRONOUSLY: measured at ~180ms of blocked main process on
    // every single launch — a quarter of the time to first media, and blocking
    // exactly when the preload's media read and the renderer's first IPC need
    // the main process. At 256px the same work is a couple of milliseconds and
    // the window/taskbar icon looks identical.
    icon: getAssetPath('icon-window.png'),
    webPreferences: {
      webSecurity: true,
      nodeIntegration: true,
      nodeIntegrationInWorker: true,
      preload: app.isPackaged
        ? path.join(__dirname, 'preload.js')
        : path.join(__dirname, '../../.erb/dll/preload.js'),
    },
  });

  if (primary) {
    mainWindow = win;
    markLaunch('window-created', { packaged: app.isPackaged });
    // What this launch was asked to open — a file (and how big, on which root),
    // a directory, or nothing. Without it the timings can't be compared.
    describeLaunch(isValidFilePath(process.argv[1]) ? process.argv[1] : macPath);
  } else {
    windowLaunchFiles.set(win.webContents.id, options?.launchFile ?? '');
  }
  const wcId = win.webContents.id;
  win.loadURL(resolveHtmlPath(`index.html`));
  if (primary) markLaunch('load-url-called');

  if (primary) {
    win.webContents.on('did-finish-load', () => markLaunch('did-finish-load'));
  }

  win.on('ready-to-show', () => {
    if (primary) markLaunch('ready-to-show');
    if (process.env.START_MINIMIZED) {
      win.minimize();
    } else {
      win.show();
    }
    // Defer auto updates until after first paint (once per process)
    if (primary) {
      if (process.env.LOKI_AUTO_UPDATE !== '0') {
        setTimeout(() => {
          checkForUpdatesInBackground();
        }, 1500);
      }
      // Same for the media server ("Start media server with the viewer"):
      // its boot opens the shared SQLite library, so let the viewer's own
      // load-db get there first.
      setTimeout(() => {
        autoStartServer(store);
      }, 4000);
    }
  });

  win.on('closed', () => {
    windowLaunchFiles.delete(wcId);
    if (mainWindow === win) mainWindow = null;
  });

  // Handle fullscreen state changes to keep always-on-top in sync
  win.on('leave-full-screen', () => {
    // Re-apply always-on-top setting when exiting fullscreen
    // Use a small delay to ensure the window has fully transitioned out of fullscreen
    setTimeout(() => {
      const alwaysOnTop = store.get('alwaysOnTop', false) as boolean;
      console.log('Exiting fullscreen, alwaysOnTop setting:', alwaysOnTop);

      // Always re-apply the setting to ensure sync, whether true or false
      if (!win.isDestroyed()) win.setAlwaysOnTop(alwaysOnTop);
      console.log(
        `Applied always-on-top: ${alwaysOnTop} after exiting fullscreen`
      );

      // Ensure window stays focused if always-on-top was enabled
      if (alwaysOnTop) {
        setTimeout(() => {
          if (!win.isDestroyed()) win.focus();
        }, 50);
      }
    }, 200);
  });

  win.on('enter-full-screen', () => {
    // When entering fullscreen, the always-on-top state might be overridden
    // but we don't need to do anything special here as fullscreen takes precedence
  });

  // Every window gets a builder (it also wires the dev context menu for that
  // window); the application menu itself is global and its actions target the
  // focused window (see MenuBuilder).
  const menuBuilder = new MenuBuilder(win);
  menuBuilder.buildMenu();
  if (primary) markLaunch('menu-built');

  // Open urls in the user's browser
  win.webContents.setWindowOpenHandler((edata) => {
    openExternalLink(edata.url);
    return { action: 'deny' };
  });

  win.webContents.on('render-process-gone', (_event, details) => {
    console.error(
      `Renderer process gone: reason=${details.reason}, exitCode=${details.exitCode}`
    );
    if (details.reason === 'crashed' || details.reason === 'oom') {
      if (!win.isDestroyed()) win.reload();
    }
  });

  // Auto updater initialized after first paint (see ready-to-show)
};

/**
 * Add event listeners...
 */
app.on('open-file', (event, path) => {
  event.preventDefault();
  console.log('OPEN FILE:', path);
  macPath = path;
  // A Finder open while the app is already running lands here (macOS never
  // spawns a second instance for it) — open a new window for it, same as a
  // forwarded second launch. Before ready, macPath feeds the primary boot.
  if (app.isReady() && BrowserWindow.getAllWindows().length > 0) {
    createWindow({ launchFile: path });
  }
});

const gsmMimeTypes: Record<string, string> = {
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.mov': 'video/quicktime',
  '.mkv': 'video/x-matroska',
  '.avi': 'video/x-msvideo',
  '.m4v': 'video/x-m4v',
  '.flv': 'video/x-flv',
  '.mp3': 'audio/mpeg',
  '.wav': 'audio/wav',
  '.flac': 'audio/flac',
  '.m4a': 'audio/mp4',
  '.ogg': 'audio/ogg',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.jfif': 'image/jpeg',
  '.png': 'image/png',
  '.gif': 'image/gif',
  '.webp': 'image/webp',
  '.avif': 'image/avif',
  '.bmp': 'image/bmp',
  '.svg': 'image/svg+xml',
};

app.on('ready', async () => {
  registerStudioProtocol();
  protocol.handle('gsm', async (request) => {
    try {
      // Parse URL to file path
      const parsed = new URL(request.url);
      let filePath = decodeURIComponent(parsed.pathname);
      if (process.platform === 'win32' && parsed.host) {
        filePath = `${parsed.host.toUpperCase()}:${filePath}`;
      } else if (process.platform === 'win32' && filePath.startsWith('/')) {
        filePath = filePath.slice(1);
      } else if (process.platform !== 'win32' && parsed.host) {
        filePath = `/${parsed.host}${filePath}`;
      }
      filePath = path.normalize(filePath);

      // Times the opening reads only (see traceMediaRead) — this is the actual
      // delivery of the bytes the user is waiting to see.
      const trace = traceMediaRead(filePath, !!request.headers.get('Range'));

      // Get file info
      let stats: fs.Stats;
      try {
        stats = await fs.promises.stat(filePath);
        trace.stat(true, stats.size);
      } catch {
        trace.stat(false);
        return new Response('Not Found', { status: 404 });
      }

      // Chromium can't decode HEIC: serve a cached JPEG rendering instead.
      // Everything below (ranges, ETag) then applies to the JPEG.
      if (isHeicPath(filePath)) {
        try {
          filePath = await heicDisplayFile(filePath, stats);
          stats = await fs.promises.stat(filePath);
        } catch (err) {
          logEvent({ scope: 'heic', message: 'display conversion failed', data: { filePath }, error: err });
          trace.responding(415);
          trace.done('error', 0);
          return new Response('HEIC conversion failed', { status: 415 });
        }
      }

      const fileSize = stats.size;
      const ext = path.extname(filePath).toLowerCase();
      const contentType = gsmMimeTypes[ext] || 'application/octet-stream';
      const rangeHeader = request.headers.get('Range');

      // Handle range requests (for video seeking)
      if (rangeHeader) {
        const match = rangeHeader.match(/bytes=(\d+)-(\d*)/);
        if (match) {
          const start = parseInt(match[1], 10);
          const end = match[2] ? parseInt(match[2], 10) : fileSize - 1;

          if (start >= fileSize) {
            trace.responding(416);
            trace.done('error', 0);
            return new Response('Range Not Satisfiable', {
              status: 416,
              headers: { 'Content-Range': `bytes */${fileSize}` },
            });
          }

          const clampedEnd = Math.min(end, fileSize - 1);
          const chunkSize = clampedEnd - start + 1;

          const stream = fs.createReadStream(filePath, { start, end: clampedEnd });
          let sent = 0;
          trace.responding(206, { chunkSize });
          return new Response(
            new ReadableStream({
              start(controller) {
                stream.on('data', (chunk: Buffer) => {
                  sent += chunk.length;
                  controller.enqueue(new Uint8Array(chunk));
                });
                stream.on('end', () => {
                  trace.done('end', sent);
                  controller.close();
                });
                stream.on('error', (e) => {
                  trace.done('error', sent);
                  controller.error(e);
                });
              },
              cancel() {
                trace.done('cancel', sent);
                stream.destroy();
              },
            }),
            {
              status: 206,
              headers: {
                'Content-Type': contentType,
                'Content-Length': chunkSize.toString(),
                'Content-Range': `bytes ${start}-${clampedEnd}/${fileSize}`,
                'Accept-Ranges': 'bytes',
              },
            }
          );
        }
      }

      // Full file request - stream with ETag for cache revalidation
      const etag = `"${stats.mtimeMs.toString(36)}-${fileSize.toString(36)}"`;
      const ifNoneMatch = request.headers.get('If-None-Match');
      if (ifNoneMatch === etag) {
        // Revalidation hit: Chromium already holds the bytes. Worth seeing —
        // it's how the preload's warm-up pays off on the real <img>.
        trace.responding(304);
        trace.done('end', 0);
        return new Response(null, { status: 304 });
      }

      const stream = fs.createReadStream(filePath);
      let sent = 0;
      trace.responding(200);
      return new Response(
        new ReadableStream({
          start(controller) {
            stream.on('data', (chunk: Buffer) => {
              sent += chunk.length;
              controller.enqueue(new Uint8Array(chunk));
            });
            stream.on('end', () => {
              trace.done('end', sent);
              controller.close();
            });
            stream.on('error', (e) => {
              trace.done('error', sent);
              controller.error(e);
            });
          },
          cancel() {
            trace.done('cancel', sent);
            stream.destroy();
          },
        }),
        {
          status: 200,
          headers: {
            'Content-Type': contentType,
            'Content-Length': fileSize.toString(),
            'Accept-Ranges': 'bytes',
            'ETag': etag,
            'Cache-Control': 'no-cache',
          },
        }
      );
    } catch (error) {
      console.error('GSM protocol error:', error);
      return new Response('Internal Error', { status: 500 });
    }
  });
});

app.on('before-quit', async () => {
  try {
    const { closeAllMediaQueryLanes } = await import('./media-query-lanes');
    await closeAllMediaQueryLanes();
  } catch (err) {
    console.error('Error closing media query lanes on quit:', err);
  }
  try {
    const { closeCountLane } = await import('./count-lane');
    await closeCountLane();
  } catch (err) {
    console.error('Error closing the count connection on quit:', err);
  }
  if (db) {
    try {
      await db.close();
    } catch (err) {
      console.error('Error closing database on quit:', err);
    }
    db = null;
  }
  try {
    await cleanupArchives();
  } catch (err) {
    console.error('Error cleaning up archive cache on quit:', err);
  }
});

app.on('window-all-closed', () => {
  // Respect the OSX convention of having the application in memory even
  // after all windows have been closed
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

app
  .whenReady()
  .then(() => {
    // Belt over the app.quit() above: a losing instance must never open a
    // window even if 'ready' sneaks in before the quit is processed.
    if (!gotSingleInstanceLock) return;
    markLaunch('app-ready');
    createWindow();
    app.on('activate', () => {
      // On macOS it's common to re-create a window in the app when the
      // dock icon is clicked and there are no other windows open.
      if (mainWindow === null) createWindow();
    });
  })
  .catch(console.log);
