import { render, act, fireEvent, screen } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { TextEncoder } from 'util';

// jsdom has no TextEncoder; the palette base64-encodes job queries with it.
(global as any).TextEncoder = (global as any).TextEncoder || TextEncoder;
// ...nor AbortSignal.timeout, which every palette fetch passes as its signal.
// Without this the job POST throws before reaching fetch and is swallowed by
// its own try/catch, so the test would see "no request" and blame the feature.
if (typeof (AbortSignal as any).timeout !== 'function') {
  (AbortSignal as any).timeout = () => new AbortController().signal;
}

// The context palette's scope toggle.
//
// Right-clicking a list item targets THAT file (and whatever was shift/ctrl-
// clicked into the selection), which is submitted as an explicit path list.
// Widening the scope to the library must instead submit the base64 query for
// the current view — the only form that can address media the client hasn't
// loaded, and how a job runs over a whole tag/filter/directory.

const mockSend = jest.fn();

const mockContext: any = {};

const FILE = 'C:/media/a.jpg';

function resetContext() {
  Object.assign(mockContext, {
    contextPalette: {
      display: true,
      position: { x: 10, y: 10 },
      target: { type: 'file', path: FILE },
      selection: [FILE],
      anchorIdx: 0,
    },
    commandPalette: { display: false, position: {} },
    currentStateType: 'db',
    dbQuery: { tags: ['cats'] },
    query: {
      predicates: [{ type: 'tag', value: 'cats', exclude: false, join: 'AND' }],
    },
    textFilter: '',
    initialFile: FILE,
    settings: {
      filteringMode: 'EXCLUSIVE',
      recursive: false,
      filters: 'all',
      sortBy: 'name',
    },
    library: [{ path: FILE }, { path: 'C:/media/b.jpg' }, { path: 'C:/media/c.jpg' }],
    // Distinct per test run so filter()'s single-entry memo never serves a
    // stale list from a previous test.
    libraryLoadId: `load-${Math.random()}`,
    streaming: false,
    authToken: 'token',
    canWrite: true,
  });
}

jest.mock('@xstate/react', () => ({
  useSelector: (_service: any, selector: any) =>
    selector({ context: mockContext }),
}));

jest.mock('../renderer/state', () => {
  const React = require('react');
  return {
    __esModule: true,
    GlobalStateContext: React.createContext({
      libraryService: {
        send: mockSend,
        getSnapshot: () => ({ context: mockContext, matches: () => false }),
      },
    }),
  };
});

jest.mock('../renderer/platform', () => ({
  __esModule: true,
  capabilities: {},
  mediaServerBase: 'http://server',
  isElectron: false,
  invoke: jest.fn(),
  send: jest.fn(),
  store: { get: (_k: string, d: unknown) => d, set: jest.fn() },
}));

jest.mock('../renderer/stream-bus', () => ({
  __esModule: true,
  subscribeStream: () => () => undefined,
  streamConnected: () => true, // server reads as available without a probe
}));

jest.mock('../renderer/first-paint', () => ({
  __esModule: true,
  // In prod the chip-selection hydration waits for first paint; tests hydrate
  // synchronously so the localStorage seeding in beforeEach is visible at mount.
  onIdleAfterFirstPaint: (cb: () => void) => {
    cb();
    return () => undefined;
  },
}));

jest.mock('@rehooks/component-size', () => ({
  __esModule: true,
  default: () => ({ width: 300, height: 200 }),
}));

jest.mock('../renderer/components/controls/login-widget', () => ({
  __esModule: true,
  default: () => null,
}));

jest.mock('../renderer/onboarding/api', () => ({
  __esModule: true,
  // Never settles: a resolution would setState after the test's last render
  // and trip React's not-wrapped-in-act warning; deps aren't under test here.
  fetchStatus: jest.fn(() => new Promise(() => undefined)),
  startModelDownload: jest.fn(),
  isDownloadableState: () => false,
  isDownloadingState: () => false,
}));

jest.mock('../renderer/onboarding/requirements', () => ({
  __esModule: true,
  TASK_REQUIREMENTS: {
    Transcripts: { depId: 'faster-whisper', feature: 'Transcription', kind: 'downloadable' },
  },
  depsApiBase: 'http://server/api/deps',
  fmtSize: (n: number) => String(n),
}));

import ContextPalette from '../renderer/components/controls/context-palette';
import { previewKey } from '../renderer/context-selection';
import { SEARCH_OPTIONS_KEY } from '../renderer/query/search-preferences';

jest.mock('../renderer/components/controls/concept-actions', () => ({
  __esModule: true,
  default: ({ samples }: { samples: unknown[] }) => (
    <div data-testid="concept-samples">{JSON.stringify(samples)}</div>
  ),
}));

function choose(name: string) {
  fireEvent.click(screen.getByRole('tab', { name }));
}

let client: QueryClient;

function renderPalette() {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <ContextPalette />
    </QueryClientProvider>
  );
}

// The input of the last POST /create the palette made.
function lastJobInput(): string {
  const calls = (global.fetch as jest.Mock).mock.calls.filter(([url]) =>
    String(url).endsWith('/create')
  );
  expect(calls.length).toBeGreaterThan(0);
  return JSON.parse(calls[calls.length - 1][1].body).input;
}

function decodeQuery64(input: string): string {
  const m = /--query64=(\S+)/.exec(input);
  expect(m).not.toBeNull();
  return atob(m![1]);
}

describe('context palette scope toggle', () => {
  beforeEach(() => {
    resetContext();
    localStorage.removeItem('loki.contextPalette.tab');
    localStorage.removeItem(SEARCH_OPTIONS_KEY);
    localStorage.removeItem('loki.video.indexOptions');
    mockSend.mockClear();
    // One chip pre-selected so Run is enabled without extra clicks.
    localStorage.setItem('loki.contextPalette.selectedTypes', '["Tags"]');
    // Only the job POST is under test; the palette's background polls (jobs
    // list, workflows) fail silently so they can't setState mid-assertion.
    global.fetch = jest.fn((url: string) =>
      String(url).endsWith('/create')
        ? Promise.resolve({ ok: true, json: () => Promise.resolve({}) })
        : Promise.reject(new Error('offline'))
    ) as any;
  });

  it('keeps Studio and group similarity available in the header on other tabs', () => {
    const platform = jest.requireMock('../renderer/platform');
    platform.isElectron = true;
    const files = [FILE, 'C:/media/b.jpg'];
    mockContext.videoPlayer = { playing: true };
    mockContext.contextPalette.selection = files;
    try {
      renderPalette();
      choose('Metadata');
      const studio = screen.getByRole('button', { name: 'Studio' });
      expect(studio.closest('.context-palette-header')).toBeTruthy();
      expect(studio.getAttribute('title')).toBe('Open 2 items in Studio');
      fireEvent.click(studio);
      expect(mockSend).toHaveBeenCalledWith('TOGGLE_PLAY_PAUSE');
      expect(platform.send).toHaveBeenCalledWith('open-studio', files);
      const similar = screen.getByRole('button', { name: 'Similarity search' });
      expect(similar.closest('.context-palette-header')).toBeTruthy();
      fireEvent.click(similar);
      expect(mockSend).toHaveBeenCalledWith({
        type: 'ADD_PREDICATE',
        data: { predicate: expect.objectContaining({ type: 'similar', value: FILE }) },
      });
      expect(mockSend).toHaveBeenCalledWith('HIDE_CONTEXT_PALETTE');
    } finally {
      platform.isElectron = false;
    }
  });

  it('remembers the tab across opens and temporary fallbacks while resetting scope', () => {
    const { rerender } = renderPalette();
    fireEvent.click(screen.getByText('Entire library'));
    choose('Cleanup');

    for (const display of [false, true]) {
      mockContext.contextPalette.display = display;
      rerender(
        <QueryClientProvider client={client}>
          <ContextPalette />
        </QueryClientProvider>
      );
    }
    expect(screen.queryByRole('tab', { name: 'Cleanup' })).toBeNull();
    expect(screen.getByRole('tab', { name: 'Search', selected: true })).toBeTruthy();
    fireEvent.click(screen.getByText('Entire library'));
    expect(screen.getByRole('tab', { name: 'Cleanup', selected: true })).toBeTruthy();
  });

  it('remembers keyboard tab choices across mounts', () => {
    const { unmount } = renderPalette();
    fireEvent.keyDown(screen.getByRole('tab', { name: 'Search' }), { key: 'ArrowDown' });
    unmount();
    renderPalette();
    expect(screen.getByRole('tab', { name: 'Metadata', selected: true })).toBeTruthy();
  });

  it('navigates applicable tabs by keyboard and preserves unfinished index options', () => {
    renderPalette();
    const search = screen.getByRole('tab', { name: 'Search', selected: true });
    expect(screen.queryByRole('tab', { name: 'Cleanup' })).toBeNull();
    fireEvent.click(screen.getByTitle('Search index options and coverage'));
    fireEvent.click(screen.getByLabelText('Rebuild existing embeddings'));
    fireEvent.keyDown(search, { key: 'ArrowDown' });
    const metadata = screen.getByRole('tab', { name: 'Metadata', selected: true });
    expect(document.activeElement).toBe(metadata);
    expect(screen.getByRole('tabpanel', { name: 'Metadata' })).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Rebuild index' })).toBeNull();
    fireEvent.keyDown(metadata, { key: 'End' });
    const jobs = screen.getByRole('tab', { name: 'Jobs', selected: true });
    fireEvent.keyDown(jobs, { key: 'ArrowDown' });
    expect(document.activeElement).toBe(search);
    expect(screen.getByRole('button', { name: 'Rebuild index' })).toBeTruthy();
  });

  it('passes a single photo to Train without requiring an explicit selection', () => {
    mockContext.contextPalette.selection = [];
    renderPalette();
    choose('Train');
    expect(JSON.parse(screen.getByTestId('concept-samples').textContent!)).toEqual([{ path: FILE }]);
    fireEvent.click(screen.getByText('Entire library'));
    expect(screen.queryByTestId('concept-samples')).toBeNull();
  });

  it.each([0, 1.25])('trains on the current playback position at %s seconds', (momentTime) => {
    const path = 'C:/media/film.mp4';
    Object.assign(mockContext.contextPalette, {
      target: { type: 'file', path, momentTime },
      anchorIdx: null,
      selection: [path],
    });
    renderPalette();
    choose('Train');
    expect(JSON.parse(screen.getByTestId('concept-samples').textContent!)).toEqual([{ path, timeStamp: momentTime }]);
  });

  it('retains distinct search hits from one video as separate training examples', () => {
    const path = 'C:/media/film.mp4';
    const frame = { mode: 'photo', model: 'siglip', startMs: 0, endMs: 0 };
    const clip = { mode: 'video', model: 'clipstral', startMs: 10000, endMs: 14000 };
    mockContext.query.predicates.push({ type: 'visual', value: 'wave', exclude: false });
    mockContext.library = [
      { path, timeStamp: 0, momentStart: 0, conceptMatch: frame, momentConcept: 'wave' },
      { path, timeStamp: 12.5, momentStart: 10, conceptMatch: clip },
    ];
    Object.assign(mockContext.contextPalette, {
      target: { type: 'file', path, momentTime: 0, searchPreview: true },
      selection: [path],
      previewSelection: [previewKey(path, 0, true), previewKey(path, 12.5, true), ''],
    });
    renderPalette();
    choose('Train');
    expect(JSON.parse(screen.getByTestId('concept-samples').textContent!)).toEqual([
      { path, timeStamp: 0, searchPreview: true, conceptMatch: frame, momentConcept: 'wave' },
      { path, timeStamp: 12.5, searchPreview: true, conceptMatch: clip },
    ]);
  });

  it('regenerates only selected video previews, preserving every distinct moment', async () => {
    const path = 'C:/media/東京 film.mp4';
    const gif = 'C:/media/loop.GIF';
    mockContext.contextPalette.selection = [FILE, path, gif];
    mockContext.contextPalette.previewSelection = [
      FILE, previewKey(path, 0, true), previewKey(path, 5.25), previewKey(path, 0, true),
      previewKey(path, 5.25, true), path, gif,
    ];
    renderPalette();
    choose('Previews');
    await act(async () => {
      fireEvent.click(screen.getByText('Regenerate thumbnails (5)'));
    });
    const input = lastJobInput();
    expect(input).toMatch(/^thumbnail-regenerate --items64=\S+$/);
    const encoded = input.split('--items64=')[1];
    expect(JSON.parse(Buffer.from(encoded, 'base64').toString('utf8'))).toEqual([
      { path, timeStamp: 0, searchPreview: true }, { path, timeStamp: 5.25 },
      { path, timeStamp: 5.25, searchPreview: true }, { path }, { path: gif },
    ]);
    expect(mockSend).toHaveBeenCalledWith('HIDE_CONTEXT_PALETTE');

    await act(async () => {
      fireEvent.click(screen.getByText('Entire library'));
    });
    expect(screen.queryByText(/Regenerate thumbnails/)).toBeNull();
  });

  it.each(['pin', 'unpin'])('can %s individual moments and images but never a whole query', async (action) => {
    const path = 'C:/media/film.mp4';
    mockContext.contextPalette.selection = [FILE, path];
    mockContext.contextPalette.previewSelection = [
      FILE, previewKey(path, 0, true), previewKey(path, 5.25), path,
    ];
    (global.fetch as jest.Mock).mockImplementation(async (url: string) => {
      if (!url.endsWith('/api/thumbnails/cache')) throw new Error('offline');
      return { ok: true, json: async () => ({ message: 'Updated 4 previews' }) };
    });
    renderPalette();
    choose('Previews');
    await act(async () => {
      fireEvent.click(screen.getByText(action === 'pin' ? 'Pin previews (4)' : 'Unpin previews'));
    });
    expect(global.fetch).toHaveBeenCalledWith('http://server/api/thumbnails/cache', expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({
        action, items: [{ path: FILE }, { path, timeStamp: 0, searchPreview: true }, { path, timeStamp: 5.25 }, { path }],
      }),
    }));
    expect(mockSend).toHaveBeenCalledWith('HIDE_CONTEXT_PALETTE');
    fireEvent.click(screen.getByText('Entire library'));
    expect(screen.queryByText(/pin previews/i)).toBeNull();
  });

  it('runs on the explicit path list by default, and on the library query once widened', async () => {
    renderPalette();
    choose('Previews');
    expect(screen.queryByText(/Regenerate thumbnails/)).toBeNull();
    choose('Metadata');

    // Default scope: the right-clicked file only.
    expect(screen.getByText('1 file')).toBeTruthy();

    await act(async () => {
      fireEvent.click(screen.getByText('Run'));
    });
    const fileInput = lastJobInput();
    expect(fileInput).toBe(`autotag "${FILE}"`);
    expect(fileInput).not.toContain('--query64');

    // Widen to the whole current view.
    await act(async () => {
      fireEvent.click(screen.getByText('Entire library'));
    });

    // The header now describes the library context, not the file.
    expect(screen.getByText('3 items')).toBeTruthy();
    expect(screen.getByText('1 filter selected')).toBeTruthy();

    await act(async () => {
      fireEvent.click(screen.getByText('Run'));
    });
    const libraryInput = lastJobInput();
    expect(decodeQuery64(libraryInput)).toBe('tag:"cats"');
    // --query64 must stay the LAST token — the server takes the final token
    // as the job input.
    expect(libraryInput.trim().endsWith(libraryInput.split(' ').pop()!)).toBe(
      true
    );
    expect(libraryInput.split(' ').pop()).toMatch(/^--query64=/);
  });

  it('widens past a multi-item selection rather than combining with it', async () => {
    mockContext.contextPalette.selection = [FILE, 'C:/media/b.jpg'];
    renderPalette();

    expect(screen.getByText('2 files')).toBeTruthy();
    expect(screen.getByText('2 selected')).toBeTruthy();
    choose('Metadata');

    await act(async () => {
      fireEvent.click(screen.getByText('Entire library'));
    });

    await act(async () => {
      fireEvent.click(screen.getByText('Run'));
    });
    const input = lastJobInput();
    expect(decodeQuery64(input)).toBe('tag:"cats"');
    expect(input).not.toContain('C:/media/b.jpg');

    // The multi-item actions widen with the scope: Merge now targets the
    // whole filtered view (3 items), not the 2-file selection it set aside.
    choose('Cleanup');
    expect(screen.getByText('Merge 3 items into first')).toBeTruthy();
  });

  it('falls back to a path query for a filesystem directory view', async () => {
    mockContext.currentStateType = 'fs';
    mockContext.dbQuery = { tags: [] };
    mockContext.query = { predicates: [] };
    renderPalette();
    choose('Metadata');

    await act(async () => {
      fireEvent.click(screen.getByText('Entire library'));
    });
    await act(async () => {
      fireEvent.click(screen.getByText('Run'));
    });

    // No representable predicates: the query matches the directory being
    // browsed, and Tags-alone in `missing` mode skips already-tagged media.
    expect(decodeQuery64(lastJobInput())).toBe(
      'pathdir:"C:/media" tagcount:<3'
    );
  });

  it('is not offered for tag targets, which are already library-wide queries', () => {
    mockContext.contextPalette.target = { type: 'tag', tag: 'cats' };
    mockContext.contextPalette.selection = [];
    renderPalette();

    expect(screen.queryByText('Entire library')).toBeNull();
  });

  it('submits video embeddings for the video selection or the filtered library', async () => {
    const path = 'C:/media/foo, bar.mp4';
    mockContext.contextPalette.selection = [FILE, path, path];
    renderPalette();
    await act(async () => {
      fireEvent.click(screen.getByText('Start indexing'));
    });
    const input = lastJobInput();
    expect(input).toMatch(/^video-embed --mode=everything /);
    expect(input.split('"')).toEqual([expect.any(String), `${FILE}\n${path}`, '']);
    expect(input).not.toContain('--generate-missing');
    fireEvent.click(screen.getByRole('button', { name: 'Photo' }));
    await act(async () => {
      fireEvent.click(screen.getByText('Start indexing'));
    });
    expect(lastJobInput()).toBe(`embed "${FILE}\n${path}"`);
    fireEvent.click(screen.getByRole('button', { name: 'Video' }));
    await act(async () => {
      fireEvent.click(screen.getByText('Start indexing'));
    });
    expect(lastJobInput()).toMatch(/^video-embed --mode=all /);
    expect(lastJobInput().split('"')).toEqual([expect.any(String), path, '']);
    fireEvent.click(screen.getByText('Entire library'));
    await act(async () => {
      fireEvent.click(screen.getByText('Start indexing'));
    });
    expect(decodeQuery64(lastJobInput())).toBe('tag:"cats"');
  });

  it('uses the exact files for a visual view and preserves a zero-second reference', async () => {
    const path = 'C:/media/example.mp4';
    mockContext.contextPalette.selection = [path];
    mockContext.contextPalette.target = { type: 'file', path };
    mockContext.query.predicates.push({ type: 'visual', value: 'sunset', exclude: false });
    mockContext.library = [{ path, timeStamp: 0, momentStart: 0 }, { path, timeStamp: 5 }];
    renderPalette();
    fireEvent.click(screen.getByText('This motion'));
    expect(mockSend).toHaveBeenCalledWith({
      type: 'APPLY_QUERY_STATE',
      data: { predicates: [expect.objectContaining({ type: 'similar', value: path, scope: 'motion', momentTime: 0 })] },
    });
    // Generic Find similar should reuse both the remembered motion scope and
    // the exact reference, even at the first frame.
    fireEvent.click(screen.getByRole('button', { name: 'Find visually similar' }));
    expect(mockSend).toHaveBeenCalledWith({
      type: 'ADD_PREDICATE',
      data: { predicate: expect.objectContaining({ value: path, scope: 'motion', momentTime: 0 }) },
    });
    mockSend.mockClear();
    expect(screen.queryByRole('button', { name: 'Studio' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Similarity search' }));
    expect(mockSend).toHaveBeenCalledWith({
      type: 'ADD_PREDICATE',
      data: { predicate: expect.objectContaining({ value: path, scope: 'motion', momentTime: 0 }) },
    });
    fireEvent.click(screen.getByText('Entire library'));
    await act(async () => {
      fireEvent.click(screen.getByText('Start indexing'));
    });
    expect(lastJobInput().split('"')).toEqual([expect.any(String), path, '']);
    expect(lastJobInput()).not.toContain('--query64');
  });

  it('passes the chosen frame model and sample rate to a targeted rebuild', async () => {
    mockContext.contextPalette.target = { type: 'tag', tag: 'cats' };
    mockContext.contextPalette.selection = [];
    renderPalette();
    fireEvent.click(screen.getByRole('button', { name: 'Video' }));
    await act(async () => {
      fireEvent.click(screen.getByTitle('Search index options and coverage'));
    });
    fireEvent.change(screen.getByLabelText('Include'), { target: { value: 'frames' } });
    fireEvent.change(screen.getByLabelText('Frame model'), { target: { value: 'dinov2-base' } });
    fireEvent.change(screen.getByLabelText('Sample rate'), { target: { value: '2' } });
    fireEvent.click(screen.getByLabelText('Rebuild existing embeddings'));
    await act(async () => {
      fireEvent.click(screen.getByText('Rebuild index'));
    });
    expect(lastJobInput()).toContain('--mode=frames --model=dinov2-base --fps=2');
    expect(lastJobInput()).toContain('--overwrite --query64=');
    expect(decodeQuery64(lastJobInput())).toBe('tag:"cats"');
  });

  it.each(['transcript', 'all', 'everything'])('only generates missing transcripts by request in %s mode', async (mode) => {
    mockContext.contextPalette.target = { type: 'tag', tag: 'cats' };
    mockContext.contextPalette.selection = [];
    renderPalette();
    if (mode !== 'everything') fireEvent.click(screen.getByRole('button', { name: 'Video' }));
    await act(async () => {
      fireEvent.click(screen.getByTitle('Search index options and coverage'));
    });
    if (mode !== 'everything') {
      fireEvent.change(screen.getByLabelText('Include'), { target: { value: mode } });
    } else {
      expect(screen.queryByText(/Clear video index/)).toBeNull();
    }
    const index = async () => act(async () => {
      fireEvent.click(screen.getByText('Start indexing'));
    });
    await index();
    expect(lastJobInput()).toContain(`--mode=${mode} `);
    expect(lastJobInput()).not.toContain('--generate-missing');
    expect(decodeQuery64(lastJobInput())).toBe('tag:"cats"');
    fireEvent.click(screen.getByLabelText('Generate missing transcripts'));
    await index();
    expect(lastJobInput()).toContain('--generate-missing');
    fireEvent.click(screen.getByRole('button', { name: 'Photo' }));
    await index();
    expect(lastJobInput()).not.toContain('--generate-missing');
  });

  it('is not offered when no job can be launched (signed out)', () => {
    mockContext.authToken = null;
    renderPalette();

    expect(screen.queryByText('Entire library')).toBeNull();
    // ...and the file context still renders normally.
    expect(screen.getByText('1 file')).toBeTruthy();
  });
});
