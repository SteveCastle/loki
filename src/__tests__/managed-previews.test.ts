/** @jest-environment node */
import path from 'path';
import fs from 'fs';
import os from 'os';
import crypto from 'crypto';
import { ManagedPreviews, objectPaths } from '../main/managed-previews';
import {
  fetchMediaPreview,
  regenerateThumbnail,
  listThumbnails,
} from '../main/media';
import { asyncCreateThumbnail } from '../main/image-processing';
import { PreviewScheduler } from '../preview-scheduler';
import { thumbnailTiers } from '../main/search-preview-cache';

jest.mock('electron', () => ({}));
jest.mock('../main/media-server-base', () => ({
  detectMediaServerBase: () => 'http://localhost:10111',
}));
jest.mock('../main/image-processing', () => ({
  asyncCreateThumbnail: jest.fn(),
}));
jest.mock('../main/network-drive-cache', () => ({
  isNetworkPath: () => false,
}));
jest.mock('../main/media-query-lanes', () => ({}));

const previous = global.fetch;
const cache = 'thumbnail_path_600';
const prefix = path.resolve(os.tmpdir(), 'lowkey-managed-preview-test-');
const event = { sender: { id: 5 } } as never;
let root: string;
let dbPath: string;
let source: string;
let service: ManagedPreviews;
let request: ReturnType<typeof fetchMediaPreview>;
let http: jest.Mock;

function json(value: unknown, status = 200) {
  return { ok: status === 200, status, json: async () => value };
}

beforeEach(async () => {
  root = await fs.promises.mkdtemp(prefix);
  dbPath = path.join(root, 'a.sqlite');
  source = path.join(root, '🍏 + #1.mp4');
  const store = {
    get: (key: string) => (key === 'authToken' ? 'secret' : false),
  } as never;
  service = new ManagedPreviews(dbPath, store);
  request = fetchMediaPreview({} as never, store, service);
  http = jest.fn();
  global.fetch = http;
});

afterEach(async () => {
  service.close();
  global.fetch = previous;
  jest.clearAllMocks();
  if (path.resolve(root).startsWith(prefix))
    await fs.promises.rm(root, { recursive: true, force: true });
});

it('uses the shared profile, exact source string and first frame protocol', async () => {
  const hash = crypto
    .createHash('sha256')
    .update('v448\n0\n' + source)
    .digest('hex');
  const file = path.join(
    root,
    'thumbnails',
    'objects',
    hash.slice(0, 2),
    hash.slice(2, 4),
    hash + '.mp4'
  );
  http
    .mockResolvedValueOnce(json({ dbPath, version: 1 }))
    .mockResolvedValueOnce(json(file));
  const results = await Promise.all([
    request(event, [source, cache, 0, true, 'a']),
    request(event, [source, 'thumbnail_path_1200', -1, true, 'b']),
  ]);
  expect(results).toEqual([file, file]);
  expect(http).toHaveBeenCalledTimes(2);
  const [url, options] = http.mock.calls[1];
  expect(url).toMatch(/api\/media\/preview$/);
  expect(options.headers.Authorization).toEqual('Bearer secret');
  expect(JSON.parse(options.body)).toEqual({
    dbPath,
    path: source,
    cache,
    timeStamp: -1,
    searchPreview: true,
  });
  expect(asyncCreateThumbnail).not.toHaveBeenCalled();
  expect(
    objectPaths(dbPath, { path: source, cache, timeStamp: 0 })
  ).not.toContain(file);
});

it.each([undefined, 0])(
  'routes an untimed tag (%s) to the midpoint object on the server',
  async (time) => {
    const item = { path: source, cache, timeStamp: 0 };
    const [midpoint] = objectPaths(dbPath, item);
    http
      .mockResolvedValueOnce(json({ dbPath, version: 1 }))
      .mockResolvedValueOnce(json(midpoint));
    expect(await request(event, [source, cache, time])).toBe(midpoint);
    expect(JSON.parse(http.mock.calls[1][1].body)).toMatchObject(item);
    expect(asyncCreateThumbnail).not.toHaveBeenCalled();
  }
);

it.each([
  [undefined, false, 0],
  [0, false, 0],
  [-1, false, -1],
  [0, true, -1],
  [12.25, false, 12.25],
] as const)(
  'passes tag or search timestamp %s (search %s) to the offline Electron worker as %s',
  async (time, search, expected) => {
    http.mockRejectedValueOnce(new Error('offline'));
    await request(event, [source, cache, time, search]);
    expect(asyncCreateThumbnail).toHaveBeenCalledWith(
      source, expect.any(String), cache, expected
    );
  }
);

it('uses offline managed PNGs and catches up with deduplicated access and tag notifications', async () => {
  const image = path.join(root, 'test.jpg');
  const item = { path: image, cache, timeStamp: 0 };
  const file = objectPaths(dbPath, item)[1];
  await fs.promises.mkdir(path.dirname(file), { recursive: true });
  await fs.promises.writeFile(file, 'png');
  const clock = jest.spyOn(Date, 'now');
  try {
    http.mockRejectedValueOnce(new Error('offline'));
    expect(await request(event, [image, cache])).toBe(file);
    expect(asyncCreateThumbnail).not.toHaveBeenCalled();
    service.touch([item, item]);
    service.tagsChanged();
    service.tagsChanged();
    clock.mockReturnValue(Date.now() + 11000);
    http
      .mockResolvedValueOnce(json({ dbPath, version: 1 }))
      .mockResolvedValueOnce(json({}));
    await service.flush();
    expect(JSON.parse(http.mock.calls[2][1].body)).toEqual({
      dbPath,
      tagsChanged: true,
      items: [item],
    });
  } finally {
    clock.mockRestore();
  }
});

it.each(['older', 'mismatch', 'outside'])(
  'rejects %s server and reuses legacy alternate video size',
  async (mode) => {
    http.mockResolvedValueOnce(
      json({
        dbPath: mode === 'mismatch' ? dbPath + '2' : dbPath,
        version: mode === 'older' ? 0 : 1,
      })
    );
    http.mockResolvedValueOnce(json(path.join(root, 'other.mp4')));
    const hash = crypto
      .createHash('sha256')
      .update(source + '1.2')
      .digest('hex');
    const file = path.join(root, 'thumbnail_path_1200', hash + '.mp4');
    await fs.promises.mkdir(path.dirname(file));
    await fs.promises.writeFile(
      file,
      Buffer.from([0, 0, 0, 9, 109, 100, 97, 116, 1])
    );
    expect(path.normalize(await request(event, [source, cache, 1.2]))).toBe(
      file
    );
    expect(http).toHaveBeenCalledTimes(mode === 'outside' ? 2 : 1);
    expect(asyncCreateThumbnail).not.toHaveBeenCalled();
  }
);

it('asks the correct server to regenerate and list thumbnails', async () => {
  const list = thumbnailTiers.map((cache) => ({
    cache,
    path: objectPaths(dbPath, { path: source, cache, timeStamp: 0 })[0],
    exists: true,
    size: 3,
  }));
  http
    .mockResolvedValueOnce(json({ dbPath, version: 1 }))
    .mockResolvedValueOnce(json(list[1].path))
    .mockResolvedValueOnce(json(list));
  expect(
    await regenerateThumbnail({} as never, service)(event, [source, cache])
  ).toBe(list[1].path);
  expect(await listThumbnails({} as never, service)(event, [source])).toEqual(
    list
  );
  expect(http.mock.calls[1][0]).toMatch(/api\/thumbnails\/regenerate$/);
  expect(http.mock.calls[2][0]).toMatch(/api\/thumbnails$/);
  expect(asyncCreateThumbnail).not.toHaveBeenCalled();
});

it('leaves the old file in place for the offline worker to replace atomically', async () => {
  http.mockRejectedValueOnce(new Error('offline'));
  const hash = crypto.createHash('sha256').update(source).digest('hex');
  const old = path.join(root, cache, hash + '.mp4');
  await fs.promises.mkdir(path.dirname(old));
  await fs.promises.writeFile(
    old,
    Buffer.from([0, 0, 0, 9, 109, 100, 97, 116, 1])
  );
  (asyncCreateThumbnail as jest.Mock).mockRejectedValueOnce(
    new Error('encode failed')
  );
  await expect(
    regenerateThumbnail({} as never, service)(event, [source, cache])
  ).rejects.toThrow('encode failed');
  expect((await fs.promises.stat(old)).size).toBe(9);
});

it('keeps using the server after a missing source and recognizes promoted tag previews', async () => {
  const hash = crypto
    .createHash('sha256')
    .update(source + '2')
    .digest('hex');
  const promoted = path.join(root, cache, hash + '.mp4');
  http
    .mockResolvedValueOnce(json({ dbPath, version: 1 }))
    .mockResolvedValueOnce(json({}, 404))
    .mockResolvedValueOnce(json(promoted));
  await request(event, [source, cache, 1]);
  expect(path.normalize(await request(event, [source, cache, 2, true]))).toBe(
    promoted
  );
  expect(http).toHaveBeenCalledTimes(3);
  expect(asyncCreateThumbnail).toHaveBeenCalledTimes(1);
});

it('cancels the HTTP request only when the last viewer leaves', async () => {
  http.mockResolvedValueOnce(json({ dbPath, version: 1 }));
  let notify!: (signal: AbortSignal) => void;
  const started = new Promise<AbortSignal>((resolve) => {
    notify = resolve;
  });
  http.mockImplementationOnce(
    (_, { signal }) =>
      new Promise((_, reject) => {
        notify(signal);
        signal.addEventListener('abort', () => reject(new Error('aborted')));
      })
  );
  const a = request(event, [source, cache, 1, false, 'a']);
  const b = request(event, [source, cache, 1, false, 'b']);
  const signal = await started;
  service.unsubscribe('5:a');
  expect(signal.aborted).toBe(false);
  service.unsubscribe('5:b');
  expect(signal.aborted).toBe(true);
  expect(await Promise.all([a, b])).toEqual(['', '']);
  expect(asyncCreateThumbnail).not.toHaveBeenCalled();
});

it('promotes visible work ahead of copy and drops aborted queued work', async () => {
  const queue = new PreviewScheduler(1, 1);
  const order: string[] = [];
  let release!: (file: string) => void;
  const first = queue.request(
    '1',
    undefined,
    () =>
      new Promise<string>((resolve) => {
        release = resolve;
      })
  );
  const stale = new AbortController();
  const fresh = new AbortController();
  const jobs = [
    ['background', undefined],
    ['stale', stale.signal],
    ['visible', fresh.signal],
  ] as const;
  const rest = jobs.map(([key, signal]) =>
    queue.request(key, signal, async () => {
      order.push(key);
      return key;
    })
  );
  stale.abort();
  expect(order).toEqual([]);
  release('1');
  await Promise.all([first, ...rest]);
  expect(order).toEqual(['visible', 'background']);
});
