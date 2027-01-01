import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { refreshThumbnails } from '../renderer/thumbnail-revision';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

// A format the browser can't decode errors the <video>. The player then asks
// the main process for a converted copy and plays that instead.

const mockLookup = jest.fn();
const mockOpen = jest.fn();
const mockCancel = jest.fn();
const mockPreview = jest.fn();
let mockConverts = true;

const mockState = {
  context: {
    videoPlayer: { timeStamp: 0, loopLength: 0, loopStartTime: 0, playing: true, playbackRate: 2, eventId: 'e' },
    availableSubtitle: null,
    settings: { subtitlesEnabled: false },
    selectedAudioTrackIndex: 0,
  },
};
jest.mock('@xstate/react', () => ({
  useSelector: (_s: any, selector: any) => selector(mockState),
}));
jest.mock('../renderer/state', () => {
  const React = require('react');
  return {
    __esModule: true,
    GlobalStateContext: React.createContext({ libraryService: { send: () => undefined } }),
  };
});
jest.mock('../renderer/platform', () => ({
  __esModule: true,
  mediaUrl: (p: string, v?: number) => `media:${p}${v ? `?v=${v}` : ''}`,
  hlsUrl: null,
  get playableVideo() {
    return mockConverts
      ? { lookup: mockLookup, open: (p: string) => mockOpen(p), cancel: (p: string) => mockCancel(p) }
      : null;
  },
  fetchMediaPreview: (...args: unknown[]) => mockPreview(...args),
  findSubtitle: async () => null,
}));
jest.mock('../renderer/components/media-viewers/image', () => ({
  __esModule: true,
  Image: ({ path }: { path: string }) => <div data-testid="fallback">{path}</div>,
}));
jest.mock('settings', () => ({ clampVolume: (v: number) => v }), { virtual: true });

import { createRef } from 'react';
import { Video } from '../renderer/components/media-viewers/video';

const show = (path: string, settable = true) => {
  const ref = createRef<HTMLVideoElement>();
  const ui = (p: string) => (
    <QueryClientProvider client={client}>
      <Video path={p} orientation="landscape" settable={settable} mediaRef={ref} />
    </QueryClientProvider>
  );
  const client = new QueryClient();
  const r = render(ui(path));
  return { ...r, ref, go: (p: string) => r.rerender(ui(p)) };
};
const video = () => document.querySelector('video') as HTMLVideoElement;
const settle = () => act(async () => undefined);

beforeAll(() => {
  HTMLMediaElement.prototype.play = jest.fn(async () => undefined);
  HTMLMediaElement.prototype.pause = jest.fn();
});
beforeEach(() => {
  mockLookup.mockReset().mockResolvedValue({ status: 'needed' });
  mockOpen.mockReset();
  mockCancel.mockReset();
  mockConverts = true;
});

async function chooseConversion() {
  await settle();
  expect(mockOpen).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Convert for playback' }));
}

it('seeks between moment hits from the same source including the first frame', () => {
  const client = new QueryClient();
  const ref = createRef<HTMLVideoElement>();
  const player = (time: number) => (
    <QueryClientProvider client={client}>
      <Video path="moments.mp4" orientation="landscape" mediaRef={ref} startTime={time} isMoment />
    </QueryClientProvider>
  );
  const r = render(player(12.375));
  fireEvent.loadedData(video());
  expect(video().currentTime).toBe(12.375);
  r.rerender(player(34.5));
  expect(video().currentTime).toBe(34.5);
  r.rerender(player(0));
  expect(video().currentTime).toBe(0);
});

it('uses midpoint for zero and omitted tags, keeping first-frame tags and search hits distinct', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: Infinity } } });
  const ref = createRef<HTMLVideoElement>();
  mockPreview.mockClear().mockResolvedValue('preview.mp4');
  const tile = (time: number | undefined, moment: boolean) => (
    <QueryClientProvider client={client}>
      <Video path="moments.mp4" orientation="landscape" mediaRef={ref} startTime={time}
        cache="thumbnail_path_600" isMoment={moment} />
    </QueryClientProvider>
  );
  const r = render(tile(undefined, false));
  await settle();
  r.rerender(tile(0, false));
  await settle();
  expect(mockPreview).toHaveBeenCalledTimes(1);
  r.rerender(tile(-1, false));
  await settle();
  r.rerender(tile(0, true));
  await settle();
  r.rerender(tile(3.125, true));
  await settle();
  r.rerender(tile(3.125, false));
  await settle();
  expect(mockPreview.mock.calls.map((args) => [args[2], args[4]])).toEqual([
    [0, undefined], [-1, undefined], [-1, true], [3.125, true], [3.125, undefined],
  ]);
});

it.each([
  [0, true, 0],
  [1.25, true, 1.25],
  [27.5, true, 2],
  [27.5, false, 0],
] as const)('starts the cached preview for %s seconds (frame match %s) at %s', async (time, frameMatch, offset) => {
  mockPreview.mockResolvedValue('frame.mp4');
  render(
    <QueryClientProvider client={new QueryClient()}>
      <Video path="hit.mp4" orientation="landscape" cache="thumbnail_path_600"
        isMoment startTime={time} frameMatch={frameMatch} />
    </QueryClientProvider>
  );
  await waitFor(() => expect(video()?.getAttribute('src')).toBe('media:frame.mp4'));
  Object.defineProperty(video(), 'duration', { value: 4 });
  fireEvent.loadedMetadata(video());
  expect(video().currentTime).toBe(offset);
});

it('can cancel without accepting a late response', async () => {
  let ready: (r: unknown) => void = () => undefined;
  mockOpen.mockReturnValue(new Promise((r) => (ready = r)));
  show('a.mkv');
  fireEvent.error(video());
  await chooseConversion();
  fireEvent.click(screen.getByText('Cancel conversion'));
  expect(mockCancel).toHaveBeenCalledWith('a.mkv');
  await act(async () => ready({ status: 'ready', path: 'old.mp4' }));
  expect(screen.getByTestId('fallback')).toBeTruthy();
});

it('plays an existing copy without converting again', async () => {
  mockLookup.mockResolvedValue({ status: 'ready', path: 'cache/1.mp4' });
  show('a.mkv');
  fireEvent.error(video());
  await settle();
  expect(mockOpen).not.toHaveBeenCalled();
  expect(video().getAttribute('src')).toBe('media:cache/1.mp4');
});

it('plays the converted copy in the same player', async () => {
  let ready: (r: unknown) => void = () => undefined;
  mockOpen.mockReturnValue(new Promise((r) => (ready = r)));
  const { ref } = show('a.mkv');
  const player = video();
  fireEvent.error(player);
  await chooseConversion();
  expect(mockOpen).toHaveBeenCalledWith('a.mkv');
  expect(screen.getByText(/Converting/)).toBeTruthy();
  await act(async () => ready({ status: 'ready', path: 'cache/1.mp4' }));
  // The same element: its listeners (time, frame rate, tracks) are still on it.
  expect(video()).toBe(player);
  expect(player.getAttribute('src')).toBe('media:cache/1.mp4');
  expect(screen.queryByText(/Converting/)).toBeNull();
  expect(ref.current).toBe(player);
});

it('keeps the chosen speed on the converted copy', async () => {
  mockOpen.mockResolvedValue({ status: 'ready', path: 'cache/1.mp4' });
  show('a.mkv');
  // A real element goes back to 1x when its source changes.
  video().playbackRate = 1;
  fireEvent.error(video());
  await chooseConversion();
  await settle();
  expect(video().playbackRate).toBe(2);
});

it.each(['missing', 'failed'])('falls back when the answer is %s', async (status) => {
  mockOpen.mockResolvedValue({ status });
  show('a.mkv');
  fireEvent.error(video());
  await chooseConversion();
  await settle();
  expect(screen.getByTestId('fallback')).toBeTruthy();
});

it('does not convert a copy that itself fails to play', async () => {
  mockOpen.mockResolvedValue({ status: 'ready', path: 'cache/1.mp4' });
  show('a.mkv');
  fireEvent.error(video());
  await chooseConversion();
  await settle();
  fireEvent.error(video());
  await settle();
  expect(mockOpen).toHaveBeenCalledTimes(1);
  expect(screen.getByTestId('fallback')).toBeTruthy();
});

it('ignores a copy that arrives after moving on, and stops making it', async () => {
  let ready: (r: unknown) => void = () => undefined;
  mockOpen.mockReturnValue(new Promise((r) => (ready = r)));
  const { go } = show('a.mkv');
  fireEvent.error(video());
  await chooseConversion();
  go('b.mp4');
  expect(mockCancel).toHaveBeenCalledWith('a.mkv');
  await act(async () => ready({ status: 'ready', path: 'cache/1.mp4' }));
  expect(video().getAttribute('src')).toBe('media:b.mp4');
});

it('converts only for the main player, and only where it can', async () => {
  const list = show('a.mkv', false);
  fireEvent.error(video());
  await settle();
  expect(mockOpen).not.toHaveBeenCalled();
  list.unmount();
  mockConverts = false;
  show('a.mkv');
  fireEvent.error(video());
  await settle();
  expect(mockOpen).not.toHaveBeenCalled();
  expect(screen.getByTestId('fallback')).toBeTruthy();
});

// Undecodable video with sound the browser knows: it plays the sound, shows
// nothing, and reports no error.
describe('a video that loads without a picture', () => {
  const loadWithWidth = (width: number) => {
    Object.defineProperty(video(), 'videoWidth', { value: width, configurable: true });
    fireEvent.loadedData(video());
  };

  it('plays from a converted copy', async () => {
    mockOpen.mockResolvedValue({ status: 'ready', path: 'cache/1.mp4' });
    show('a.mkv');
    loadWithWidth(0);
    await chooseConversion();
    await settle();
    expect(video().getAttribute('src')).toBe('media:cache/1.mp4');
  });

  it('keeps playing when there is no picture to convert', async () => {
    mockOpen.mockResolvedValue({ status: 'failed' });
    show('sound-only.mp4');
    loadWithWidth(0);
    await chooseConversion();
    await settle();
    expect(screen.queryByTestId('fallback')).toBeNull();
    expect(video().getAttribute('src')).toBe('media:sound-only.mp4');
  });

  it('leaves a video with a picture alone', async () => {
    show('a.mp4');
    loadWithWidth(640);
    await settle();
    expect(mockOpen).not.toHaveBeenCalled();
  });
});

it('reloads a rewritten thumbnail URL and retains that version when remounted', async () => {
  const client = new QueryClient();
  mockPreview.mockClear().mockResolvedValue('same-preview.mp4');
  const tile = () => render(
    <QueryClientProvider client={client}>
      <Video path="clip.mp4" orientation="landscape" cache="thumbnail_path_600" isMoment startTime={0} />
    </QueryClientProvider>
  );
  const { unmount } = tile();
  await waitFor(() => expect(video()?.getAttribute('src')).toBe('media:same-preview.mp4'));
  act(() => refreshThumbnails(['clip.mp4']));
  await waitFor(() => expect(video()?.getAttribute('src')).toMatch(/^media:same-preview\.mp4\?v=\d+$/));
  expect(mockPreview.mock.calls.map((args) => args[2])).toEqual([-1, -1]);
  const revised = video().getAttribute('src');
  unmount();
  tile();
  await waitFor(() => expect(video()?.getAttribute('src')).toBe(revised));
});

it('resolves an expired search preview once without requesting a permanent thumbnail', async () => {
  mockPreview.mockClear().mockResolvedValue('expired.mp4');
  render(
    <QueryClientProvider client={new QueryClient()}>
      <Video path="expired-source.mp4" orientation="landscape" cache="thumbnail_path_600"
        isMoment startTime={2} />
    </QueryClientProvider>
  );
  await waitFor(() => expect(video()?.getAttribute('src')).toBe('media:expired.mp4'));
  fireEvent.error(video());
  await waitFor(() => expect(video()?.getAttribute('src')).toMatch(/\?v=\d+$/));
  fireEvent.error(video());
  expect(screen.getByText('Preview unavailable')).toBeTruthy();
  expect(mockPreview.mock.calls.map((args) => args[4])).toEqual([true, true]);
});
