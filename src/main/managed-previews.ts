import crypto from 'crypto';
import fs from 'fs';
import os from 'os';
import path from 'path';
import type Store from 'electron-store';
import { getFileType } from '../file-types';
import { detectMediaServerBase } from './media-server-base';
import { thumbnailTiers } from './search-preview-cache';

export type PreviewItem = {
  path: string;
  cache: string;
  timeStamp: number;
  searchPreview?: boolean;
};

export function objectPaths(dbPath: string, item: PreviewItem): string[] {
  const video = getFileType(item.path, true) === 'video';
  const size = item.cache.split('_').pop();
  const profile = video ? (size === '100' ? 'v100' : 'v448') : 'i' + size;
  const ms =
    !video || item.timeStamp === 0
      ? -1
      : Math.max(0, Math.round(item.timeStamp * 1000));
  const hash = crypto
    .createHash('sha256')
    .update([profile, ms, item.path].join('\n'))
    .digest('hex');
  const base = path.join(
    path.dirname(dbPath),
    'thumbnails',
    'objects',
    hash.slice(0, 2),
    hash.slice(2, 4),
    hash
  );
  return video ? [base + '.mp4'] : [base + '.webp', base + '.png'];
}

export async function existingObject(files: string[]) {
  for (const file of files) {
    try {
      const stat = await fs.promises.lstat(file);
      if (stat.isFile() && stat.size) return file;
    } catch {
      /* Try the alternate format or a legacy thumbnail. */
    }
  }
  return undefined;
}

function samePath(a: string, b: unknown): boolean {
  return (
    typeof b === 'string' && path.isAbsolute(b) && path.relative(a, b) === ''
  );
}

const accessEndpoint = '/api/thumbnails/access';

// Mirrors Go's os.UserCacheDir and openPreviews for a network library.
function userCacheRoot(dbPath: string) {
  const local =
    process.platform === 'win32'
      ? process.env.LOCALAPPDATA
      : process.platform === 'darwin'
      ? path.join(os.homedir(), 'Library', 'Caches')
      : process.env.XDG_CACHE_HOME || path.join(os.homedir(), '.cache');
  if (!local || !path.isAbsolute(local)) return;
  const dir = crypto
    .createHash('sha256')
    .update(path.dirname(dbPath))
    .digest('hex');
  return path.join(local, 'Lowkey', dir, 'thumbnails');
}

// One connection per loaded library. An old server may ignore dbPath, so
// check support and library identity before sending any paths.
export class ManagedPreviews {
  private token = '';
  private base = '';
  private check?: Promise<boolean>;
  private checkUntil = 0;
  private pending = new Map<string, PreviewItem>();
  private tagChanges = 0;
  private flushing = false;
  private retry?: NodeJS.Timeout;
  private force = false;
  private settingsUntil = 0;
  private alternateRoot?: string;
  private closed = false;
  private consumers = new Map<string, AbortController>();

  constructor(readonly dbPath: string, private store: Store) {}

  subscribe(id: string) {
    const consumer = new AbortController();
    this.consumers.set(id, consumer);
    return consumer.signal;
  }

  unsubscribe(id: string) {
    this.consumers.get(id)?.abort();
    this.consumers.delete(id);
  }

  invalidateSettings() {
    this.settingsUntil = 0;
  }

  private settings() {
    if (Date.now() < this.settingsUntil) return;
    this.settingsUntil = Date.now() + 1000;
    this.force = this.store.get('regenerateMediaCache', false) === true;
    const token = this.store.get('authToken', '');
    if (this.token !== token) {
      this.token = typeof token === 'string' ? token : '';
      this.checkUntil = 0;
    }
  }

  get regenerate() {
    this.settings();
    return this.force;
  }

  private request(endpoint: string, signal: AbortSignal, body?: unknown) {
    return fetch(this.base + endpoint, {
      method: body ? 'POST' : 'GET',
      headers: {
        Authorization: 'Bearer ' + this.token,
        'Content-Type': 'application/json',
      },
      redirect: 'error',
      body: body ? JSON.stringify(body) : undefined,
      signal,
    });
  }

  private async available() {
    this.settings();
    if (!this.token || this.closed) return false;
    if (!this.check || this.checkUntil <= Date.now()) {
      this.base = detectMediaServerBase();
      this.checkUntil = Date.now() + 10000;
      this.check = this.request(accessEndpoint, AbortSignal.timeout(1800))
        .then(async (response) => {
          if (!response.ok) return false;
          const info = await response.json();
          if (info?.version !== 1 || !samePath(this.dbPath, info.dbPath))
            return false;
          const alternate = userCacheRoot(this.dbPath);
          this.alternateRoot =
            alternate && samePath(alternate, info.root) ? alternate : undefined;
          return true;
        })
        .catch(() => false);
    }
    return this.check;
  }

  candidates(files: string[]) {
    const root = this.alternateRoot;
    if (!root) return files;
    const base = path.join(path.dirname(this.dbPath), 'thumbnails');
    const alt = files
      .filter((file) => file.startsWith(path.join(base, 'objects') + path.sep))
      .map((file) => path.join(root, path.relative(base, file)));
    return [...alt, ...files];
  }

  async list(file: string, valid: (tier: string) => string[]) {
    try {
      if (!(await this.available())) return;
      const response = await this.request(
        '/api/thumbnails',
        AbortSignal.timeout(3500),
        { path: file, dbPath: this.dbPath }
      );
      if (!response.ok) return;
      const result = await response.json();
      if (!Array.isArray(result)) return;
      const list = [];
      for (const cache of thumbnailTiers) {
        const info = result.find((row) => row?.cache === cache);
        const file = this.candidates(valid(cache)).find((p) =>
          samePath(p, info?.path)
        );
        if (!file || !Number.isFinite(info.size)) return;
        list.push({
          cache,
          path: file,
          exists: !!info.exists,
          size: Number(info.size),
        });
      }
      return list;
    } catch {
      return;
    }
  }

  async resolve(
    item: PreviewItem,
    candidates: string[],
    signal: AbortSignal,
    background: boolean,
    regenerate: boolean
  ): Promise<string | undefined> {
    if (!(await this.available()) || signal.aborted) return;
    const endpoint = regenerate
      ? '/api/thumbnails/regenerate'
      : '/api/media/preview';
    const controller = new AbortController();
    const cancel = () => controller.abort();
    const timeout = setTimeout(cancel, 90000);
    signal.addEventListener('abort', cancel, { once: true });
    let response: Response;
    try {
      response = await this.request(endpoint, controller.signal, {
        dbPath: this.dbPath,
        ...item,
        priority: background ? 'background' : undefined,
      });
    } catch (error) {
      if (signal.aborted) return;
      if (controller.signal.aborted) throw error;
      this.check = Promise.resolve(false);
      return;
    } finally {
      clearTimeout(timeout);
      signal.removeEventListener('abort', cancel);
    }
    if ([401, 403, 409].includes(response.status)) {
      this.check = Promise.resolve(false);
      return;
    }
    // Avoid a second simultaneous transcode if a compatible server is busy.
    if (response.status === 503 && response.headers?.has('Retry-After')) {
      throw new Error('Thumbnail queue is busy');
    }
    if (!response.ok) return;
    const result = await response.json();
    // Only return a locally derived name. In particular, never pass an
    // arbitrary server-provided path through to playback or the clipboard.
    return this.candidates(candidates).find((file) => samePath(file, result));
  }

  tagsChanged() {
    this.tagChanges++;
    this.scheduleFlush(1000);
  }

  // Keep recent offline reads for reconnection, never crossing a DB switch.
  touch(items: PreviewItem[]) {
    for (const item of items.slice(0, 512)) {
      if (
        !item ||
        typeof item.path !== 'string' ||
        !Number.isFinite(item.timeStamp) ||
        !thumbnailTiers.some((tier) => tier === item.cache)
      )
        continue;
      const key = JSON.stringify([
        item.path,
        item.cache,
        item.timeStamp,
        !!item.searchPreview,
      ]);
      this.pending.delete(key);
      this.pending.set(key, item);
      if (this.pending.size > 1024)
        this.pending.delete(this.pending.keys().next().value!);
    }
    this.scheduleFlush(1000);
  }

  private scheduleFlush(delay: number) {
    if (
      this.closed ||
      (!this.pending.size && !this.tagChanges) ||
      this.retry ||
      this.flushing
    )
      return;
    this.retry = setTimeout(() => {
      this.retry = undefined;
      void this.flush();
    }, delay);
    this.retry.unref();
  }

  async flush() {
    if (this.flushing || (!this.pending.size && !this.tagChanges)) return;
    this.flushing = true;
    let sent = false;
    try {
      if (!(await this.available())) return;
      const batch = Array.from(this.pending).slice(0, 128);
      const changes = this.tagChanges;
      const response = await this.request(
        accessEndpoint,
        AbortSignal.timeout(5000),
        {
          dbPath: this.dbPath,
          items: batch.map(([, item]) => item),
          tagsChanged: changes ? true : undefined,
        }
      );
      if (!response.ok) return;
      sent = true;
      this.tagChanges -= changes;
      for (const [key, item] of batch) {
        if (this.pending.get(key) === item) this.pending.delete(key);
      }
    } catch {
      /* Access accounting must not hold up playback. */
    } finally {
      this.flushing = false;
      this.scheduleFlush(sent ? 250 : 30000);
    }
  }

  close() {
    this.closed = true;
    for (const id of this.consumers.keys()) this.unsubscribe(id);
    this.pending.clear();
    clearTimeout(this.retry);
  }
}
