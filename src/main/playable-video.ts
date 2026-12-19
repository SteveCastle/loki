// Playable copies of videos Chromium can't decode (Motion JPEG in an MKV, for
// one). The renderer asks for a copy only after its <video> has failed, so a
// file that plays is never touched, and nothing here needs to know which codecs
// this machine supports.
//
// Copies are cached under userData keyed by source path + mtime + size, as the
// HEIC renderings are (see heic.ts): an edited file converts again, an unchanged
// one is converted once. The original is only ever read.
import { app, ipcMain } from 'electron';
import { execFile } from 'child_process';
import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { logEvent } from './errorLog';

export type PlayableVideo =
  | { status: 'ready'; path: string }
  // The two failures lead to different screens: only a missing file should be
  // offered for removal from the library.
  | { status: 'missing' }
  | { status: 'failed' };

type Convert = (src: string, out: string, signal: AbortSignal) => Promise<void>;

// The cache is pruned back under this, least recently played first.
const CACHE_MAX_BYTES = 4 * 1024 ** 3;
// A film takes minutes and stops when the user leaves it; this only ends an
// ffmpeg that has hung.
const CONVERT_TIMEOUT_MS = 30 * 60 * 1000;

// Mirrors metadata.ts's getBinaryPath.
function ffmpegPath(): string {
  const platformDir = ['darwin', 'win32'].includes(process.platform)
    ? process.platform
    : 'linux';
  const binaryFile = process.platform === 'win32' ? 'ffmpeg.exe' : 'ffmpeg';
  return app.isPackaged
    ? path.join(__dirname, '../../../bin', binaryFile)
    : path.join(__dirname, 'resources/bin', platformDir, binaryFile);
}

export function ffmpegArgs(src: string, out: string): string[] {
  return [
    '-nostdin',
    '-hide_banner',
    '-loglevel', 'error',
    '-y',
    '-i', src,
    // Capital V leaves out cover art, which is stored as a video stream.
    '-map', '0:V:0',
    '-map', '0:a?',
    '-c:v', 'libx264',
    '-preset', 'veryfast',
    '-crf', '16',
    // 4:2:0 can't hold an odd width or height, which these files often have,
    // and would blur the hard colour edges of drawn animation.
    '-pix_fmt', 'yuv444p',
    // Motion JPEG is full range, which Chromium shows too bright in H.264.
    '-vf', 'scale=out_range=tv',
    '-c:a', 'aac',
    '-b:a', '192k',
    '-movflags', '+faststart',
    '-f', 'mp4',
    out,
  ];
}

const runFfmpeg: Convert = (src, out, signal) =>
  new Promise((resolve, reject) => {
    execFile(
      ffmpegPath(),
      ffmpegArgs(src, out),
      { signal, timeout: CONVERT_TIMEOUT_MS, windowsHide: true, maxBuffer: 16 * 1024 * 1024 },
      (err, _stdout, stderr) => {
        if (err) reject(new Error(stderr?.toString().trim().slice(0, 2000) || err.message));
        else resolve();
      }
    );
  });

export function createPlayableVideos({
  dir,
  convert = runFfmpeg,
  maxBytes = CACHE_MAX_BYTES,
}: {
  dir: () => string;
  convert?: Convert;
  maxBytes?: number;
}) {
  // One per source being worked on, with how many windows are waiting for it.
  const jobs = new Map<
    string,
    { users: number; stop: AbortController; result: Promise<PlayableVideo> }
  >();

  async function make(src: string, signal: AbortSignal): Promise<PlayableVideo> {
    let st: fs.Stats;
    try {
      st = await fs.promises.stat(src);
    } catch {
      return { status: 'missing' };
    }
    const key = crypto
      .createHash('sha256')
      .update(`${src}|${st.mtimeMs}|${st.size}`)
      .digest('hex');
    const out = path.join(dir(), `${key}.mp4`);
    try {
      // atime records when it was last played, since most filesystems no longer
      // update it on read. mtime is left alone: it backs the gsm:// ETag.
      const cached = await fs.promises.stat(out);
      await fs.promises.utimes(out, new Date(), cached.mtime).catch(() => undefined);
      return { status: 'ready', path: out };
    } catch {
      // not cached yet
    }

    const tmp = `${out}.${crypto.randomBytes(4).toString('hex')}.tmp`;
    const started = Date.now();
    try {
      signal.throwIfAborted();
      await fs.promises.mkdir(dir(), { recursive: true });
      await convert(src, tmp, signal);
      await fs.promises.rename(tmp, out);
    } catch (error) {
      await fs.promises.rm(tmp, { force: true, maxRetries: 5 }).catch(() => undefined);
      if (!signal.aborted) {
        logEvent({ level: 'warn', scope: 'playable-video', message: 'conversion failed', data: { path: src }, error });
      }
      return { status: 'failed' };
    }
    logEvent({
      level: 'info',
      scope: 'playable-video',
      message: 'converted',
      data: { path: src, ms: Date.now() - started },
    });
    prune(out).catch((error) =>
      logEvent({ level: 'warn', scope: 'playable-video', message: 'cache prune failed', error })
    );
    return { status: 'ready', path: out };
  }

  async function prune(justMade: string) {
    const files: Array<{ file: string; size: number; used: number }> = [];
    let total = 0;
    for (const name of await fs.promises.readdir(dir())) {
      const file = path.join(dir(), name);
      const st = await fs.promises.stat(file).catch(() => null);
      if (!st) continue;
      total += st.size;
      // About to play, and possibly over the limit all by itself.
      if (file === justMade) continue;
      files.push({ file, size: st.size, used: Math.max(st.atimeMs, st.mtimeMs) });
    }
    files.sort((a, b) => a.used - b.used);
    for (const f of files) {
      if (total <= maxBytes) break;
      await fs.promises.unlink(f.file).then(
        () => (total -= f.size),
        () => undefined // in use (Windows): the next prune tries again
      );
    }
  }

  return {
    /** A copy of `src` the browser can play, converting it on first use. */
    open(src: string): Promise<PlayableVideo> {
      const running = jobs.get(src);
      if (running) {
        running.users++;
        return running.result;
      }
      const stop = new AbortController();
      const job = {
        users: 1,
        stop,
        result: make(src, stop.signal).finally(() => {
          if (jobs.get(src) === job) jobs.delete(src);
        }),
      };
      jobs.set(src, job);
      return job.result;
    },

    /** A window that was waiting for `src` has moved on. */
    cancel(src: string) {
      const job = jobs.get(src);
      if (!job || --job.users > 0) return;
      // Forgotten at once, so opening it again starts afresh instead of joining
      // the conversion that is being stopped.
      jobs.delete(src);
      job.stop.abort();
    },

    stopAll() {
      for (const job of jobs.values()) job.stop.abort();
      jobs.clear();
    },
  };
}

// Registered at startup rather than with the database handlers: a file opened
// from Explorer is on screen before the database is.
export function registerPlayableVideos() {
  const videos = createPlayableVideos({
    dir: () => path.join(app.getPath('userData'), 'playable-video'),
  });
  ipcMain.handle('playable-video', (_event, args: unknown[]) => videos.open(String(args[0])));
  ipcMain.handle('cancel-playable-video', (_event, args: unknown[]) => {
    videos.cancel(String(args[0]));
  });
  // Windows keeps a child process running after its parent has exited.
  app.on('will-quit', () => videos.stopAll());
}
