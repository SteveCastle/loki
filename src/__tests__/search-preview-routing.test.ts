import { fetchMediaPreview, searchPreviewUrl } from '../renderer/platform';

const path = 'C:/media/film + #1.mp4';
const cache = 'thumbnail_path_600';

it('streams web search hits through the source thumbnail route', () => {
  expect(searchPreviewUrl?.(path, cache, -1, 42)).toBe(
    '/media/thumbnail?path=C%3A%2Fmedia%2Ffilm%20%2B%20%231.mp4&cache=thumbnail_path_600&ts=-1&searchPreview=1&v=42'
  );
});

it('opts in only search preview requests on the web', async () => {
  const previous = global.fetch;
  const mock = jest.fn().mockResolvedValue({ ok: true, text: async () => 'null' });
  global.fetch = mock;
  try {
    await fetchMediaPreview(path, cache, 2);
    await fetchMediaPreview(path, cache, 2, undefined, true);
    expect(mock.mock.calls.map(([, options]) => JSON.parse(options.body))).toEqual([
      { path, cache, timeStamp: 2 }, { path, cache, timeStamp: 2, searchPreview: true },
    ]);
  } finally {
    global.fetch = previous;
  }
});

it('passes only the opt-in flag, never the AbortSignal, across Electron IPC', () => {
  const previous = window.electron;
  const mock = jest.fn();
  (window as any).electron = { fetchMediaPreview: mock };
  try {
    jest.isolateModules(() => {
      const platform = require('../renderer/platform');
      const { signal } = new AbortController();
      expect(platform.searchPreviewUrl).toBeNull();
      platform.fetchMediaPreview(path, cache, 2, signal);
      platform.fetchMediaPreview(path, cache, 2, signal, true);
      expect(mock.mock.calls).toEqual([[path, cache, 2], [path, cache, 2, true]]);
    });
  } finally {
    (window as any).electron = previous;
  }
});
