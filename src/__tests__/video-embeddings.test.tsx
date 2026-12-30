import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { TextEncoder } from 'util';
import VideoEmbeddings, {
  type VideoTrack,
} from '../renderer/components/metadata/video-embeddings';
import { DINO, SIGLIP, INDEX_OPTIONS_KEY } from '../renderer/query/moments';
import type { PathJob } from '../renderer/job-status';

const mockFetch = jest.fn();
// Supply the two browser APIs missing from jsdom.
Object.assign(global, { TextEncoder });
AbortSignal.timeout ??= () => new AbortController().signal;
const mockNote = jest.fn();
let mockJobs: PathJob[] = [];
jest.mock('../renderer/hooks/useJobsForPath', () => () => ({
  jobs: mockJobs,
  noteJob: mockNote,
}));
jest.mock('../renderer/platform', () => ({ mediaServerBase: 'http://local' }));
const path = 'C:\\α, video --query=all.mp4';
const frame: VideoTrack = {
  kind: 'frames',
  model: SIGLIP,
  supported: true,
  complete: true,
  stale: false,
  fps: 2,
  windowMs: 0,
  samples: 30,
  dim: 768,
  lastEndMs: 14500,
  bytes: 23040,
};
const motion: VideoTrack = {
  ...frame,
  kind: 'motion',
  model: 'clipstral-1b-bfdaf7bd',
  windowMs: 8000,
  dim: 1024,
  samples: 2,
  fps: 0,
  complete: false,
};
const speech: VideoTrack = {
  ...motion,
  kind: 'transcript',
  model: motion.model + '/transcript-v1',
  windowMs: 0,
  complete: true,
  samples: 1,
};
const oldFetch = global.fetch;
const oldConfirm = window.confirm;
beforeEach(() => {
  jest.clearAllMocks();
  mockJobs = [];
  window.confirm = jest.fn(() => true);
  global.fetch = mockFetch;
  mockFetch.mockImplementation(async (url: string) => ({
    ok: true,
    json: async () =>
      url.endsWith('/create')
        ? { id: 'new' }
        : { id: 'new', command: 'video-embed', state: 'completed' },
  }));
});
afterEach(() => {
  global.fetch = oldFetch;
  window.confirm = oldConfirm;
  localStorage.removeItem(INDEX_OPTIONS_KEY);
});
function panel(
  tracks: VideoTrack[] = [frame, motion, speech],
  hasTranscript = true
) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, cacheTime: Infinity } },
  });
  client.setQueryData(['embeddings', path], {});
  render(
    <QueryClientProvider client={client}>
      <VideoEmbeddings
        tracks={tracks}
        path={path}
        token="abc"
        hasTranscript={hasTranscript}
      />
    </QueryClientProvider>
  );
  return client;
}
const click = (name: RegExp) =>
  fireEvent.click(screen.getByRole('button', { name }));
async function job() {
  await waitFor(() => expect(mockNote).toHaveBeenCalled());
  const [url, opts] = mockFetch.mock.calls[0];
  expect(url).toBe('http://local/create');
  expect(opts.headers.Authorization).toBe('Bearer abc');
  const [cmd, payload] = JSON.parse(opts.body).input.split(' --target64=');
  const target = JSON.parse(Buffer.from(payload, 'base64').toString('utf8'));
  expect(target.path).toBe(path);
  return { cmd, model: target.model };
}

it('shows all timed types, coverage and independent frame model controls', () => {
  panel([frame, { ...frame, model: DINO, stale: true }, motion, speech]);
  expect(screen.getByText('1 cue · Timed transcript')).toBeTruthy();
  expect(screen.getByText('2 clips · 8s window')).toBeTruthy();
  expect(screen.getByText('Partial')).toBeTruthy();
  const frames = within(screen.getByRole('group', { name: 'Frames · DINOv2' }));
  expect(frames.getByText('Outdated')).toBeTruthy();
  expect(frames.getByText('30 frames · 2 fps')).toBeTruthy();
  expect(frames.getByText(/Last at 0:14.500 · 768D · 23 KB/)).toBeTruthy();
  expect(frames.queryByText('Resume')).toBeNull();
  expect(screen.queryByRole('checkbox')).toBeNull();
});

it('confirms a per-track clear and refetches on completion even if the event is missed', async () => {
  const client = panel();
  (window.confirm as jest.Mock).mockReturnValueOnce(false);
  click(/^Clear Speech/);
  expect(mockFetch).not.toHaveBeenCalled();
  click(/^Clear Speech/);
  expect(await job()).toEqual({
    cmd: 'video-embed --mode=transcript --clear',
    model: speech.model,
  });
  await waitFor(() =>
    expect(client.getQueryState(['embeddings', path])?.isInvalidated).toBe(true)
  );
});

it.each([
  [
    /^Regenerate Frames/,
    'video-embed --mode=frames --model=' + SIGLIP + ' --fps=2 --overwrite',
    frame.model,
  ],
  [
    /^Regenerate Motion/,
    'video-embed --mode=motion --window=8 --overwrite',
    motion.model,
  ],
  [/^Resume Motion/, 'video-embed --mode=motion --window=8', motion.model],
  [
    /^Regenerate Speech/,
    'video-embed --mode=transcript --overwrite',
    speech.model,
  ],
] as const)('targets the stored settings for %s', async (name, cmd, model) => {
  panel();
  click(name);
  expect(await job()).toEqual({ cmd, model });
});

it('offers missing tracks with the saved indexing preferences and optional transcription', async () => {
  localStorage.setItem(
    INDEX_OPTIONS_KEY,
    JSON.stringify({ fps: 0.5, model: DINO, window: 2 })
  );
  panel([], false);
  expect(screen.getByText('Not indexed · 0.5 fps')).toBeTruthy();
  expect(screen.getByText('Not indexed · 2s window')).toBeTruthy();
  expect(screen.queryByText('Clear')).toBeNull();
  fireEvent.click(screen.getByLabelText('Transcribe if missing'));
  click(/^Generate Speech/);
  expect((await job()).cmd).toBe(
    'video-embed --mode=transcript --generate-missing'
  );
});
it('allows clearing a legacy track without trying to load the old encoder', async () => {
  panel([{ ...frame, model: 'retired', supported: false }]);
  expect(
    screen.queryByRole('button', { name: /^Regenerate Frames/ })
  ).toBeNull();
  click(/^Clear Frames · retired/);
  expect(await job()).toEqual({
    cmd: 'video-embed --mode=frames --clear',
    model: 'retired',
  });
});
it('disables competing writes while a server task for the file is active', () => {
  mockJobs = [{ id: 'other', command: 'video-embed', state: 'paused' }];
  panel();
  expect(screen.getByRole('status').textContent).toBe('Paused');
  expect(
    screen.getAllByRole('button').every((b) => b.hasAttribute('disabled'))
  ).toBe(true);
});
it('surfaces submission errors without changing the current index', async () => {
  mockFetch.mockResolvedValueOnce({
    ok: false,
    text: async () => 'Queue unavailable',
  });
  panel();
  click(/^Regenerate Motion/);
  expect((await screen.findByRole('alert')).textContent).toBe(
    'Queue unavailable'
  );
  expect(mockNote).not.toHaveBeenCalled();
  expect(screen.getByText('2 clips · 8s window')).toBeTruthy();
});
