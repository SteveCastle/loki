/** @jest-environment node */
import { createHash } from 'crypto';
import path from 'path';
import { worker } from 'workerpool';

jest.mock('child_process', () => ({ execFile: jest.fn() }));
jest.mock('workerpool', () => ({ worker: jest.fn() }));
jest.mock('electron-log', () => ({ error: jest.fn() }));
jest.mock('fs', () => ({
  promises: {
    mkdir: jest.fn(),
    rename: jest.fn(),
    unlink: jest.fn(async () => undefined),
    readFile: async () => Buffer.from([0, 0, 0, 9, 109, 100, 97, 116, 1]), // one mdat box
  },
}));

let createThumbnail: (
  source: string,
  base: string,
  cache: string,
  time: number
) => Promise<string>;

beforeAll(() => {
  // Prevent the worker's process-level error handlers affecting Jest.
  const on = jest.spyOn(process, 'on').mockReturnValue(process);
  try {
    require('../main/image-processing-worker.js');
    ({ createThumbnail } = (worker as jest.Mock).mock.calls[0][0]);
  } finally {
    on.mockRestore();
  }
});

it.each([
  ['video.mp4', 0, 10, 600, '3.000', 448],
  ['video.mp4', -1, 10, 1200, undefined, 448],
  ['video.mp4', 1.25, 10, 600, undefined, 448],
  ['video.mp4', 6.625, 10, 100, '4.625', 100],
  ['video.mp4', 9.9, 10, 600, '6.000', 448],
  ['animation.gif', 1.2, 2, 600, undefined, 448],
  ['still.gif', 0, 0.04, 100, undefined, 100],
])('centers %s at %s seconds', async (source, time, duration, tier, seek, size) => {
  const run: jest.Mock = jest.requireMock('child_process').execFile;
  const stdout = JSON.stringify({
    streams: [{ duration: String(duration) }],
    format: { duration: '30' }, // e.g. a longer audio track
  });
  run.mockReset().mockImplementation((_cmd, _args, _options, cb) => cb(null, { stdout }));
  const cache = 'thumbnail_path_' + tier;
  const preview = await createThumbnail(source, 'cache', cache, time);
  const key = createHash('sha256').update(source + (time || '')).digest('hex');
  expect(preview).toBe(path.join('cache', cache, key + '.mp4'));
  expect(run).toHaveBeenCalledTimes(2);
  const args: string[] = run.mock.calls[1][1];
  if (seek) {
    expect(args.slice(args.indexOf('-ss'), args.indexOf('-ss') + 4)).toEqual(['-ss', seek, '-i', source]);
  } else {
    expect(args).not.toContain('-ss');
  }
  expect(args[args.indexOf('-t') + 1]).toBe('4');
  expect(args).toContain('-an');
  expect(args.at(-1)).not.toBe(preview);
  expect(jest.requireMock('fs').promises.rename).toHaveBeenCalledWith(args.at(-1), preview);
  expect(args[args.indexOf('-c:v') + 1]).toBe('libx264');
  expect(args[args.indexOf('-preset') + 1]).toBe('veryfast');
  expect(args).not.toContain('-r');
  const filter = args[args.indexOf('-vf') + 1];
  expect(filter).toContain(`min(${size},iw)`);
  expect(filter).toContain(`min(${size},ih)`);
  expect(filter).toContain('format=yuv420p');
});
