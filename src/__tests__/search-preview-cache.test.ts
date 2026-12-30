/** @jest-environment node */
import crypto from 'crypto';
import { contextBridge, ipcRenderer } from 'electron';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { asyncCreateThumbnail } from '../main/image-processing';
import { fetchMediaPreview } from '../main/media';
import {
  checkSearchPreviewPath,
  pruneSearchPreviews,
  scheduleSearchPreviewCleanup,
  searchPreviewBase,
  thumbnailTiers,
} from '../main/search-preview-cache';

jest.mock('electron', () => ({
  contextBridge: { exposeInMainWorld: jest.fn() },
  ipcRenderer: {
    sendSync: jest.fn(() => ({ launchFile: '' })),
    invoke: jest.fn(),
    send: jest.fn(),
  },
}));
jest.mock('../main/media-server-base', () => ({
  detectMediaServerBase: () => '',
}));
jest.mock('../main/image-processing', () => ({
  asyncCreateThumbnail: jest.fn(),
}));
jest.mock('../main/network-drive-cache', () => ({
  isNetworkPath: () => false,
}));
jest.mock('../main/media-query-lanes', () => ({}));

const tier = thumbnailTiers[1];
const HOUR = 3600_000;
const now = Date.now();
const prefix = path.resolve(os.tmpdir(), 'lowkey-search-preview-test-');
let root: string;

beforeEach(async () => {
  root = await fs.promises.mkdtemp(prefix);
});

afterEach(async () => {
  jest.restoreAllMocks();
  jest.clearAllMocks();
  if (path.resolve(root).startsWith(prefix)) {
    await fs.promises.rm(root, { recursive: true, force: true });
  }
});

async function fixture(dir: string, name: string, age: number) {
  const file = path.join(dir, name);
  await fs.promises.mkdir(dir, { recursive: true });
  // A minimal valid mdat box, 9 bytes per file.
  await fs.promises.writeFile(
    file,
    Buffer.from([0, 0, 0, 9, 109, 100, 97, 116, 1])
  );
  const written = new Date(now - age);
  await fs.promises.utimes(file, written, written);
  return file;
}

it('sends the optional IPC flag only for search previews', async () => {
  await import('../main/preload');
  const calls = (contextBridge.exposeInMainWorld as jest.Mock).mock.calls;
  const bridge = calls.find(([name]) => name === 'electron')![1];
  await bridge.fetchMediaPreview('a.mp4', tier, 0);
  await bridge.fetchMediaPreview('a.mp4', tier, 0, false);
  await bridge.fetchMediaPreview('a.mp4', tier, -1, true);
  expect((ipcRenderer.invoke as jest.Mock).mock.calls).toEqual([
    ['fetch-media-preview', ['a.mp4', tier, 0]],
    ['fetch-media-preview', ['a.mp4', tier, 0]],
    ['fetch-media-preview', ['a.mp4', tier, -1, true]],
  ]);
});

it('keeps ordinary and tagged MP4s separate from the same search timestamp', async () => {
  const source = path.join(root, 'movie.mp4');
  const stamp = 4.25;
  const hash =
    crypto
      .createHash('sha256')
      .update(source + stamp)
      .digest('hex') + '.mp4';
  const persistent = await fixture(path.join(root, tier), hash, 96 * HOUR);
  const store = {
    get: (key: string) => (key === 'dbPath' ? path.join(root, 'a.db') : false),
  };
  const fetch = fetchMediaPreview({} as never, store as never);
  const request = (search: boolean) =>
    fetch({} as never, [source, tier, stamp, search]);
  expect(path.normalize(await request(false))).toBe(persistent);
  expect(asyncCreateThumbnail).not.toHaveBeenCalled();
  const preview = await request(true);
  await scheduleSearchPreviewCleanup(root, preview);
  expect(path.normalize(preview)).toBe(
    path.join(root, 'search-previews', tier, hash)
  );
  expect(asyncCreateThumbnail).toHaveBeenCalledWith(
    source,
    searchPreviewBase(root),
    tier,
    stamp
  );
  const local = await fixture(
    path.join(searchPreviewBase(root), tier),
    hash,
    HOUR
  );
  const mtime = fs.statSync(local).mtimeMs;
  expect(await request(true)).toBe(preview);
  expect(fs.statSync(local).mtimeMs).toBe(mtime);
  expect(asyncCreateThumbnail).toHaveBeenCalledTimes(1);
  await fixture(path.dirname(local), hash, 26 * HOUR);
  await request(true);
  expect(asyncCreateThumbnail).toHaveBeenCalledTimes(2);
  await fetch({} as never, [source, tier, 0, true]);
  expect(asyncCreateThumbnail).toHaveBeenLastCalledWith(
    source,
    searchPreviewBase(root),
    tier,
    -1
  );
  expect(fs.existsSync(persistent)).toBe(true);
});

it('enforces a combined oldest-first budget with a five-minute write grace', async () => {
  const base = searchPreviewBase(root);
  const files = await Promise.all(
    [2 * HOUR, 8 * HOUR, 4 * 60_000].map((age, i) =>
      fixture(path.join(base, thumbnailTiers[i]), 'a'.repeat(64) + '.mp4', age)
    )
  );
  await pruneSearchPreviews(root, now, new Set(), 18);
  expect(files.map((file) => fs.existsSync(file))).toEqual([true, false, true]);
  await pruneSearchPreviews(root, now, new Set(), 0);
  expect(files.map((file) => fs.existsSync(file))).toEqual([
    false,
    false,
    true,
  ]);
});

it('prunes only known MP4s once an hour for each library and protects active paths', async () => {
  const name = 'b'.repeat(64) + '.mp4';
  const dir = path.join(searchPreviewBase(root), tier);
  const old = await fixture(dir, name, 30 * HOUR);
  const active = await fixture(dir, 'c'.repeat(64) + '.mp4', 30 * HOUR);
  const keep = await Promise.all([
    fixture(dir, 'notes.mp4', 30 * HOUR),
    fixture(dir, 'd'.repeat(64) + '.png', 30 * HOUR),
    fixture(path.join(searchPreviewBase(root), 'unknown'), name, 30 * HOUR),
    fixture(path.join(root, tier), name, 30 * HOUR),
  ]);
  const clock = jest.spyOn(Date, 'now').mockReturnValue(now);
  const sweep = scheduleSearchPreviewCleanup(root, 'other');
  expect(scheduleSearchPreviewCleanup(root, active)).toBe(sweep);
  await sweep;
  expect(fs.existsSync(old)).toBe(false);
  clock.mockReturnValue(now + HOUR - 1);
  await scheduleSearchPreviewCleanup(root, 'other');
  expect(fs.existsSync(active)).toBe(true);
  const second = path.join(root, 'second-library');
  const another = await fixture(
    path.join(searchPreviewBase(second), tier),
    name,
    30 * HOUR
  );
  await scheduleSearchPreviewCleanup(second, 'other');
  expect(fs.existsSync(another)).toBe(false);
  clock.mockReturnValue(now + HOUR);
  await scheduleSearchPreviewCleanup(root, 'other');
  expect(fs.existsSync(active)).toBe(false);
  expect(keep.every((file) => fs.existsSync(file))).toBe(true);
});

it('refuses path traversal and never follows a directory junction', async () => {
  const name = 'e'.repeat(64) + '.mp4';
  const persistent = await fixture(path.join(root, tier), name, 48 * HOUR);
  const base = searchPreviewBase(root);
  await fs.promises.mkdir(base);
  await fs.promises.symlink(
    path.dirname(persistent),
    path.join(base, tier),
    'junction'
  );
  await pruneSearchPreviews(root, now, new Set());
  expect(fs.existsSync(persistent)).toBe(true);
  await expect(
    checkSearchPreviewPath(root, tier, path.join(base, tier, name))
  ).rejects.toThrow();
  await expect(
    checkSearchPreviewPath(root, '../' + tier, persistent)
  ).rejects.toThrow();
});

it('keeps going after an inaccessible file and skips a linked search root', async () => {
  const dir = path.join(searchPreviewBase(root), tier);
  const locked = await fixture(dir, 'a'.repeat(64) + '.mp4', 48 * HOUR);
  const old = await fixture(dir, 'b'.repeat(64) + '.mp4', 36 * HOUR);
  jest.spyOn(fs.promises, 'unlink').mockRejectedValueOnce(new Error('busy'));
  await pruneSearchPreviews(root, now, new Set());
  expect(fs.existsSync(locked)).toBe(true);
  expect(fs.existsSync(old)).toBe(false);
  const second = path.join(root, 'linked-library');
  await fs.promises.mkdir(second);
  await fs.promises.symlink(
    searchPreviewBase(root),
    searchPreviewBase(second),
    'junction'
  );
  await pruneSearchPreviews(second, now, new Set());
  expect(fs.existsSync(locked)).toBe(true);
});
