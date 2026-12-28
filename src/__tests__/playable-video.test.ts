/** @jest-environment node */
import fs from 'fs';
import os from 'os';
import path from 'path';

jest.mock('electron', () => ({ app: {}, ipcMain: {} }), { virtual: true });
jest.mock('../main/errorLog', () => ({ logEvent: jest.fn() }));

import { resolveHtmlPath } from '../main/util';
import { createPlayableVideos, ffmpegArgs, isViewerRequest } from '../main/playable-video';

let root: string;
let cache: string;
let source: string;

beforeEach(() => {
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'playable-'));
  cache = path.join(root, 'cache');
  source = path.join(root, 'clip.mkv');
  fs.writeFileSync(source, 'original');
});
afterEach(() => fs.rmSync(root, { recursive: true, force: true }));

const writes = (body: string) =>
  jest.fn(async (_src: string, out: string, _signal: AbortSignal) => {
    fs.writeFileSync(out, body);
  });

// Runs until it is told to stop, as a long film would.
const endless = () =>
  jest.fn(
    (_src: string, out: string, signal: AbortSignal) =>
      new Promise<void>((_resolve, reject) => {
        fs.writeFileSync(out, 'half');
        signal.addEventListener('abort', () => reject(new Error('stopped')));
      })
  );

const until = async (done: () => boolean) => {
  for (let i = 0; i < 200 && !done(); i++) {
    await new Promise((r) => setTimeout(r, 5));
  }
  expect(done()).toBe(true);
};

describe('playable copies of videos', () => {
  it('accepts only the viewer main frame, including viewer query parameters', () => {
    const mainFrame = { url: resolveHtmlPath('index.html', '?pick=1') };
    const sender = { mainFrame };
    const event = { sender, senderFrame: mainFrame };
    expect(isViewerRequest(event as any)).toBe(true);
    expect(isViewerRequest({ sender, senderFrame: { ...mainFrame } } as any)).toBe(false);
    mainFrame.url = 'https://example.org/index.html';
    expect(isViewerRequest(event as any)).toBe(false);
  });

  it('limits conversion to standalone media files', async () => {
    const convert = writes('converted');
    const videos = createPlayableVideos({ dir: () => cache, convert });
    for (const bad of ['clip.mkv', 'https://example.org/file.mp4', path.join(root, 'list.m3u8')]) {
      expect(await videos.open(bad)).toEqual({ status: 'failed' });
    }
    expect(convert).not.toHaveBeenCalled();
    const args = ffmpegArgs(source, 'out.tmp');
    const input = args.slice(0, args.indexOf('-i'));
    expect(input[input.indexOf('-protocol_whitelist') + 1]).toBe('file');
    const formats = input[input.indexOf('-format_whitelist') + 1].split(',');
    expect(formats).toContain('matroska');
    for (const format of ['concat', 'hls', 'dash']) expect(formats).not.toContain(format);
  });

  it('pads odd sizes, and writes the range the browser shows correctly', () => {
    const args = ffmpegArgs('in.mkv', 'out.tmp').join(' ');
    expect(args).toContain('-pix_fmt yuv420p');
    expect(args).toContain('pad=ceil(iw/2)*2:ceil(ih/2)*2');
    expect(args).toContain('-vf scale=out_range=tv');
  });

  it('converts once, then answers from the cache', async () => {
    const convert = writes('converted');
    const videos = createPlayableVideos({ dir: () => cache, convert });
    expect((await videos.lookup(source)).status).toBe('needed');
    expect(convert).not.toHaveBeenCalled();
    const first = await videos.open(source);
    expect(await videos.lookup(source)).toEqual(first);
    const second = await videos.open(source);
    expect(first).toEqual(second);
    expect(first.status).toBe('ready');
    expect(fs.readFileSync((first as any).path, 'utf8')).toBe('converted');
    expect((first as any).path).toMatch(/\.mp4$/);
    expect(convert).toHaveBeenCalledTimes(1);
    expect(fs.readFileSync(source, 'utf8')).toBe('original');
  });

  it('converts again when the file has changed', async () => {
    const convert = writes('converted');
    const videos = createPlayableVideos({ dir: () => cache, convert });
    await videos.open(source);
    fs.writeFileSync(source, 'a longer original');
    await videos.open(source);
    expect(convert).toHaveBeenCalledTimes(2);
  });

  it('shares one conversion between two windows', async () => {
    const convert = writes('converted');
    const videos = createPlayableVideos({ dir: () => cache, convert });
    await Promise.all([videos.open(source), videos.open(source)]);
    expect(convert).toHaveBeenCalledTimes(1);
  });

  it('tells a missing file from one that will not convert', async () => {
    const convert = jest.fn(async (_s: string, out: string) => {
      fs.writeFileSync(out, 'half');
      throw new Error('not a video');
    });
    const videos = createPlayableVideos({ dir: () => cache, convert });
    expect(await videos.open(path.join(root, 'gone.mkv'))).toEqual({ status: 'missing' });
    expect(convert).not.toHaveBeenCalled();
    expect(await videos.open(source)).toEqual({ status: 'failed' });
    // A half-written copy must not be taken for a finished one next time.
    expect(fs.readdirSync(cache)).toEqual([]);
  });

  it('stops converting when the last window leaves the video', async () => {
    const convert = endless();
    const videos = createPlayableVideos({ dir: () => cache, convert });
    const a = videos.open(source);
    const b = videos.open(source);
    await until(() => convert.mock.calls.length === 1);
    const signal = convert.mock.calls[0][2];
    videos.cancel(source);
    expect(signal.aborted).toBe(false);
    videos.cancel(source);
    expect(signal.aborted).toBe(true);
    expect((await a).status).toBe('failed');
    expect((await b).status).toBe('failed');
    expect(fs.readdirSync(cache)).toEqual([]);
  });

  it('starts over when a video is reopened right after it was left', async () => {
    const convert = endless();
    const videos = createPlayableVideos({ dir: () => cache, convert });
    const left = videos.open(source);
    await until(() => convert.mock.calls.length === 1);
    videos.cancel(source);
    const again = videos.open(source);
    await left;
    await until(() => convert.mock.calls.length === 2);
    expect(convert.mock.calls[1][2].aborted).toBe(false);
    videos.stopAll();
    await again;
  });

  it('drops the copies played longest ago, never the one just made', async () => {
    const convert = writes('0123456789');
    const videos = createPlayableVideos({ dir: () => cache, convert, maxBytes: 15 });
    const old = await videos.open(source);
    const long = new Date(Date.now() - 86400000);
    fs.utimesSync((old as any).path, long, long);
    const other = path.join(root, 'other.mkv');
    fs.writeFileSync(other, 'another');
    const recent = await videos.open(other);
    await until(() => !fs.existsSync((old as any).path));
    expect(fs.existsSync((recent as any).path)).toBe(true);
  });
});
