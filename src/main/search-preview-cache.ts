import fs from 'fs';
import path from 'path';

// Only this namespace is disposable. Persistent thumbnails and old previews
// share filenames, so scanning the library's original tiers is unsafe.
export const thumbnailTiers = [
  'thumbnail_path_100',
  'thumbnail_path_600',
  'thumbnail_path_1200',
] as const;

const HOUR = 60 * 60 * 1000;
const WRITE_GRACE = 5 * 60 * 1000;
const PREVIEW_NAME = /^[0-9a-f]{64}\.mp4$/;

export function searchPreviewBase(libraryDir: string) {
  return path.join(libraryDir, 'search-previews');
}

async function existing(file: string) {
  try {
    return await fs.promises.lstat(file);
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'ENOENT') return undefined;
    throw err;
  }
}

// lstat deliberately rejects symlinks, including Windows directory junctions.
// Missing directories are created by the normal thumbnail worker.
export async function checkSearchPreviewPath(
  libraryDir: string,
  tier: string,
  preview: string
) {
  const root = searchPreviewBase(libraryDir);
  const dir = path.join(root, tier);
  if (
    !thumbnailTiers.some((name) => name === tier) ||
    path.resolve(path.dirname(preview)) !== path.resolve(dir) ||
    !PREVIEW_NAME.test(path.basename(preview))
  ) {
    throw new Error('Invalid search preview destination');
  }
  for (const folder of [root, dir]) {
    const entry = await existing(folder);
    if (entry && !entry.isDirectory()) {
      throw new Error('Invalid search preview directory');
    }
  }
  const file = await existing(preview);
  if (file && (!file.isFile() || file.nlink > 1)) {
    throw new Error('Invalid search preview file');
  }
  return !!file && Date.now() - file.mtimeMs < 24 * HOUR;
}

type Candidate = { file: string; size: number; mtimeMs: number; ino: number };

export async function pruneSearchPreviews(
  libraryDir: string,
  now: number,
  active: ReadonlySet<string>,
  budget = 1024 ** 3
) {
  const root = searchPreviewBase(libraryDir);
  const isDir = async (dir: string) =>
    (await fs.promises.lstat(dir).catch(() => undefined))?.isDirectory();
  if (!(await isDir(root))) return;
  const files: Candidate[] = [];
  let total = 0;
  for (const tier of thumbnailTiers) {
    const dir = path.join(root, tier);
    if (!(await isDir(dir))) continue;
    try {
      for await (const entry of await fs.promises.opendir(dir)) {
        if (!entry.isFile() || !PREVIEW_NAME.test(entry.name)) continue;
        const file = path.join(dir, entry.name);
        const stat = await fs.promises.lstat(file).catch(() => undefined);
        if (!stat?.isFile()) continue;
        total += stat.size;
        if (now - stat.mtimeMs >= WRITE_GRACE) {
          files.push({
            file,
            size: stat.size,
            mtimeMs: stat.mtimeMs,
            ino: stat.ino,
          });
        }
      }
    } catch {
      // A locked or offline tier must not block cleanup of the others.
    }
  }
  files.sort((a, b) => a.mtimeMs - b.mtimeMs);
  for (const { file, size, mtimeMs, ino } of files) {
    if (now - mtimeMs < 24 * HOUR && total <= budget) break;
    try {
      // Another process may have replaced the file since the directory scan.
      if (!(await isDir(root)) || !(await isDir(path.dirname(file)))) continue;
      const current = await fs.promises.lstat(file);
      if (
        !current.isFile() ||
        current.ino !== ino ||
        current.mtimeMs !== mtimeMs ||
        current.size !== size ||
        active.has(path.resolve(file))
      )
        continue;
      await fs.promises.unlink(file);
      total -= size;
    } catch {
      // Busy or already gone. Leave it for the next sweep.
    }
  }
}

type Sweep = { started: number; active: Set<string>; running?: Promise<void> };
const sweeps = new Map<string, Sweep>();

// Never wait for a directory walk before showing a preview. Protect paths
// requested during this sweep without changing their on-disk write times.
export function scheduleSearchPreviewCleanup(
  libraryDir: string,
  preview: string
) {
  const key = path.resolve(libraryDir);
  const last = sweeps.get(key);
  if (last?.running) {
    last.active.add(path.resolve(preview));
    return last.running;
  }
  const now = Date.now();
  if (last && now - last.started < HOUR) return;
  const sweep: Sweep = {
    started: now,
    active: new Set([path.resolve(preview)]),
  };
  sweeps.set(key, sweep);
  sweep.running = pruneSearchPreviews(key, now, sweep.active)
    .catch(() => undefined)
    .finally(() => {
      sweep.active.clear();
      sweep.running = undefined;
    });
  return sweep.running;
}
