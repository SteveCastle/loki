import { render, act, fireEvent, screen, within } from '@testing-library/react';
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
  mediaUrl: (path: string, version: number) => path + '?v=' + version,
  listThumbnails: jest.fn(() => new Promise(() => {})),
  regenerateThumbnail: jest.fn(),
  reportThumbnailAccess: jest.fn(),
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
    localStorage.removeItem('loki.contextPalette.videoTracks');
    localStorage.removeItem('loki.video.indexOptions');
    mockSend.mockClear();
    // One chip pre-selected so Run is enabled without extra clicks.
    localStorage.setItem('loki.contextPalette.selectedTypes', '["Tags"]');
    // Only the job POST is under test; the palette's background polls (jobs
    // list, workflows) fail silently so they can't setState mid-assertion.
    global.fetch = jest.fn((url: string) =>
      (String(url).endsWith('/create') || String(url).endsWith('/workflow'))
        ? Promise.resolve({ ok: true, json: () => Promise.resolve({}) })
        : Promise.reject(new Error('offline'))
    ) as any;
  });

  it('combines indexing and metadata and keeps quick actions in the header', () => {
    localStorage.setItem('loki.contextPalette.tab', 'Metadata');
    renderPalette();
    const search = screen.getByRole('tabpanel', { name: 'Search' });
    expect(within(search).getByRole('checkbox', { name: 'Index' })).toBeTruthy();
    expect(screen.queryByText('Photo index')).toBeNull();
    expect(screen.queryByText('Start indexing')).toBeNull();
    expect(screen.queryByLabelText('Video indexing options')).toBeNull();
    expect(within(search).getByRole('checkbox', { name: /Descriptions/ })).toBeTruthy();
    expect(screen.queryByRole('tab', { name: 'Metadata' })).toBeNull();
    expect(screen.queryByText('Match')).toBeNull();
    choose('Create');
    const person = screen.getByRole('button', { name: 'Find person' });
    const scene = screen.getByRole('button', { name: 'Scene editor' });
    expect(person.closest('.context-palette-header')).toBeTruthy();
    expect(scene.closest('.context-palette-header')).toBeTruthy();
    fireEvent.click(person);
    expect(mockSend).toHaveBeenCalledWith({
      type: 'ADD_PREDICATE',
      data: { predicate: expect.objectContaining({ type: 'face', value: FILE }) },
    });
  });

  it('uses the tagged moment for Scene editor and for a filtered reference search', () => {
    const platform = jest.requireMock('../renderer/platform');
    platform.isElectron = true;
    const path = 'C:/media/example.mp4';
    mockContext.contextPalette.selection = [path];
    mockContext.contextPalette.target = { type: 'file', path, momentTime: 7.25 };
    mockContext.settings.filteringMode = 'AND';
    mockContext.query.predicates.push({ type: 'visual', value: 'sky', exclude: false });
    try {
      renderPalette();
      fireEvent.click(screen.getByRole('button', { name: 'Scene editor' }));
      expect(platform.send).toHaveBeenCalledWith('open-scene-editor', [path, 7.25]);
      fireEvent.click(screen.getByRole('button', { name: 'Similarity search' }));
      expect(mockSend).toHaveBeenCalledWith({
        type: 'APPLY_QUERY_STATE',
        data: { predicates: [
          mockContext.query.predicates[0],
          expect.objectContaining({ type: 'similar', value: path, momentTime: 7.25 }),
        ] },
      });
    } finally {
      platform.isElectron = false;
    }
  });

  it('uses the chosen mode when adding a photo to a blended query', () => {
    mockContext.settings.filteringMode = 'OR';
    mockContext.query.predicates.push({ type: 'visual', value: 'sky', scope: 'motion', exclude: false });
    renderPalette();
    fireEvent.click(screen.getByRole('button', { name: 'Search options, Everything' }));
    fireEvent.click(screen.getByRole('button', { name: 'Photo' }));
    fireEvent.click(screen.getByRole('button', { name: 'Similarity search' }));
    expect(mockSend).toHaveBeenCalledWith({
      type: 'APPLY_QUERY_STATE',
      data: { predicates: [
        mockContext.query.predicates[0],
        { type: 'visual', value: 'sky', exclude: false, nodes: [{ kind: 'image', value: FILE }] },
      ] },
    });
  });

  it('hides visual actions on an audio file', () => {
    const path = 'C:/media/audio.mp3';
    mockContext.contextPalette.selection = [path];
    mockContext.contextPalette.target = { type: 'file', path };
    renderPalette();
    for (const name of ['Similarity search', 'Scene editor', 'Find person']) {
      expect(screen.queryByRole('button', { name })).toBeNull();
    }
  });

  it('keeps Studio and group similarity available in the header on other tabs', () => {
    const platform = jest.requireMock('../renderer/platform');
    platform.isElectron = true;
    const files = [FILE, 'C:/media/b.jpg'];
    mockContext.videoPlayer = { playing: true };
    mockContext.contextPalette.selection = files;
    try {
      renderPalette();
      choose('Jobs');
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
    fireEvent.click(screen.getByText('Current view'));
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
    fireEvent.click(screen.getByText('Current view'));
    expect(screen.getByRole('tab', { name: 'Cleanup', selected: true })).toBeTruthy();
  });

  it('remembers keyboard tab choices across mounts', () => {
    const { unmount } = renderPalette();
    fireEvent.keyDown(screen.getByRole('tab', { name: 'Search' }), { key: 'ArrowDown' });
    unmount();
    renderPalette();
    expect(screen.getByRole('tab', { name: 'Previews', selected: true })).toBeTruthy();
  });

  it('navigates applicable tabs by keyboard and preserves unfinished index options', () => {
    renderPalette();
    const search = screen.getByRole('tab', { name: 'Search', selected: true });
    expect(screen.queryByRole('tab', { name: 'Cleanup' })).toBeNull();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Index' }));
    fireEvent.click(screen.getByRole('radio', { name: 'Replace all' }));
    fireEvent.keyDown(search, { key: 'ArrowDown' });
    const previews = screen.getByRole('tab', { name: 'Previews', selected: true });
    expect(document.activeElement).toBe(previews);
    expect(screen.getByRole('tabpanel', { name: 'Previews' })).toBeTruthy();
    expect(screen.queryByRole('radio', { name: 'Replace all', checked: true })).toBeNull();
    fireEvent.keyDown(previews, { key: 'End' });
    const jobs = screen.getByRole('tab', { name: 'Jobs', selected: true });
    fireEvent.keyDown(jobs, { key: 'ArrowDown' });
    expect(document.activeElement).toBe(search);
    expect(screen.getByRole('radio', { name: 'Replace all', checked: true })).toBeTruthy();
  });

  it('passes a single photo to Train without requiring an explicit selection', () => {
    mockContext.contextPalette.selection = [];
    renderPalette();
    choose('Train');
    expect(JSON.parse(screen.getByTestId('concept-samples').textContent!)).toEqual([{ path: FILE }]);
    fireEvent.click(screen.getByText('Current view'));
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

  it('only inspects cached sizes on Previews and refreshes the regenerated size', async () => {
    const platform = jest.requireMock('../renderer/platform');
    const small = { cache: 'thumbnail_path_100', path: 'small.webp', exists: true, size: 2048 };
    const medium = { cache: 'thumbnail_path_600', path: 'medium.webp', exists: false, size: 0 };
    platform.listThumbnails.mockClear().mockResolvedValueOnce([small, medium])
      .mockResolvedValueOnce([small, { ...medium, exists: true, size: 4096 }]);
    platform.regenerateThumbnail.mockResolvedValueOnce('medium.webp');
    renderPalette();
    expect(platform.listThumbnails).not.toHaveBeenCalled();
    choose('Previews');
    expect(await screen.findByText('2 KB')).toBeTruthy();
    expect(screen.getAllByRole('img')).toHaveLength(1);
    expect(platform.regenerateThumbnail).not.toHaveBeenCalled();
    fireEvent.click(screen.getByLabelText('Generate 600 px thumbnail'));
    expect(await screen.findByText('4 KB')).toBeTruthy();
    expect(platform.regenerateThumbnail).toHaveBeenCalledWith(FILE, 'thumbnail_path_600');
    expect(screen.getAllByRole('img')).toHaveLength(2);
    choose('Search');
    expect(screen.queryByLabelText('File thumbnails')).toBeNull();
  });

  it('shows one copy of a shared clip and never loads the whole multi-selection', async () => {
    const platform = jest.requireMock('../renderer/platform');
    platform.listThumbnails.mockClear().mockResolvedValueOnce(['600', '1200'].map(size => ({
      cache: 'thumbnail_path_' + size, exists: true, size: 5120, path: 'shared.mp4',
    })));
    const { unmount } = renderIndex([video]);
    choose('Previews');
    expect(await screen.findByText('5 KB')).toBeTruthy();
    expect(document.querySelectorAll('video')).toHaveLength(1);
    unmount();
    renderIndex([video, FILE]);
    choose('Previews');
    expect(screen.queryByLabelText('File thumbnails')).toBeNull();
    expect(platform.listThumbnails).toHaveBeenCalledTimes(1);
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
      fireEvent.click(screen.getByText('Current view'));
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
    fireEvent.click(screen.getByText('Current view'));
    expect(screen.queryByText(/pin previews/i)).toBeNull();
  });

  it('runs on the explicit path list by default, and on the library query once widened', async () => {
    renderPalette();
    choose('Previews');
    expect(screen.queryByText(/Regenerate thumbnails/)).toBeNull();
    choose('Search');

    // Default scope: the right-clicked file only.
    expect(screen.getByText('a.jpg')).toBeTruthy();

    await act(async () => {
      fireEvent.click(screen.getByText('Generate'));
    });
    const fileInput = lastJobInput();
    expect(fileInput).toBe(`autotag "${FILE}"`);
    expect(fileInput).not.toContain('--query64');

    // Widen to the whole current view.
    await act(async () => {
      fireEvent.click(screen.getByText('Current view'));
    });

    // The header now describes the library context, not the file.
    expect(screen.getByText('3 items')).toBeTruthy();
    expect(screen.getByText('1 filter selected')).toBeTruthy();

    await act(async () => {
      fireEvent.click(screen.getByText('Generate'));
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

    expect(screen.getByText('2 files selected')).toBeTruthy();
    expect(screen.getByRole('radio', { name: 'Selection' })).toBeTruthy();
    choose('Search');

    await act(async () => {
      fireEvent.click(screen.getByText('Current view'));
    });

    await act(async () => {
      fireEvent.click(screen.getByText('Generate'));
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
    choose('Search');

    await act(async () => {
      fireEvent.click(screen.getByText('Current view'));
    });
    await act(async () => {
      fireEvent.click(screen.getByText('Generate'));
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

    expect(screen.queryByText('Current view')).toBeNull();
  });

  const video = 'C:/media/foo, bar.mp4';
  function renderIndex(paths: string[]) {
    mockContext.contextPalette.selection = paths;
    mockContext.contextPalette.target = { type: 'file', path: paths[0] };
    localStorage.setItem('loki.contextPalette.selectedTypes', '["Embeddings"]');
    return renderPalette();
  }

  const generate = async () => act(async () => {
    fireEvent.click(screen.getByText('Generate'));
  });
  const optionsMenu = () => {
    fireEvent.click(screen.getByLabelText('Video indexing options'));
    return within(screen.getByRole('dialog', { name: 'Video indexing' }));
  };
  function lastWorkflow() {
    const calls = (global.fetch as jest.Mock).mock.calls.filter(([url]) => String(url).endsWith('/workflow'));
    expect(calls.length).toBeGreaterThan(0);
    return JSON.parse(calls[calls.length - 1][1].body).tasks;
  }

  it('folds photo indexing into the normal metadata job', async () => {
    renderIndex([FILE]);
    await generate();
    expect(lastJobInput()).toBe(`embed "${FILE}"`);
    fireEvent.click(screen.getByRole('checkbox', { name: 'Tags' }));
    await generate();
    expect(lastJobInput()).toBe(`process --ops=autotag,embed "${FILE}"`);
  });

  it('indexes photos and videos once and remembers midpoint only across opens', async () => {
    const { unmount } = renderIndex([FILE, video, video]);
    await generate();
    expect(lastJobInput()).toMatch(/^video-embed --mode=everything /);
    expect(lastJobInput().split('"')).toEqual([expect.any(String), `${FILE}\n${video}`, '']);
    expect(lastJobInput()).not.toContain('--generate-missing');
    const options = optionsMenu();
    fireEvent.click(options.getByText('Midpoint only'));
    fireEvent.keyDown(options.getByText('Done'), { key: 'Escape' });
    expect(screen.queryByRole('dialog')).toBeNull();
    unmount();
    renderIndex([FILE, video]);
    await generate();
    expect(lastJobInput()).toBe(`embed "${FILE}\n${video}"`);
  });

  it('routes the same mixed selection to photo and motion indexing and metadata in one submission', async () => {
    renderIndex([FILE, video, video]);
    const options = optionsMenu();
    for (const name of ['Midpoint', 'Frames', 'Speech']) fireEvent.click(options.getByLabelText(name));
    fireEvent.click(options.getByText('Done'));
    fireEvent.click(screen.getByRole('checkbox', { name: 'Tags' }));
    fireEvent.click(screen.getByRole('radio', { name: 'Replace all' }));
    await generate();
    expect(lastWorkflow()).toEqual([
      { command: 'autotag', arguments: ['--overwrite'], input: FILE + '\n' + video },
      { command: 'embed', arguments: ['--overwrite'], input: FILE },
      { command: 'video-embed', arguments: ['--mode=motion', '--window=4', '--overwrite'], input: video },
    ]);
  });

  it('indexes new transcripts after transcription with the original video as input', async () => {
    renderIndex([video]);
    fireEvent.click(screen.getByRole('checkbox', { name: 'Transcripts' }));
    await generate();
    const [transcribe, index] = lastWorkflow();
    expect(transcribe.arguments).toContain('--ops=transcribe,capture-text');
    expect(transcribe.id).toBeTruthy();
    expect(index.dependencies).toEqual([transcribe.id]);
    expect(index.final).toBe('keep');
    expect(index.input).toBe(video);
    expect(index.arguments).not.toContain('--generate-missing');
  });

  it('uses the exact files for a visual view and preserves a zero-second reference', async () => {
    const path = 'C:/media/example.mp4';
    mockContext.contextPalette.selection = [path];
    mockContext.contextPalette.target = { type: 'file', path };
    mockContext.query.predicates.push({ type: 'visual', value: 'sunset', exclude: false });
    mockContext.library = [{ path, timeStamp: 0, momentStart: 0 }, { path, timeStamp: 5 }];
    renderIndex([path]);
    const options = screen.getByRole('button', { name: 'Search options, Everything' });
    fireEvent.click(options);
    const menu = screen.getByRole('dialog', { name: 'Media search' });
    fireEvent.click(within(menu).getByRole('button', { name: 'Video' }));
    fireEvent.change(within(menu).getByLabelText('Search in'), { target: { value: 'motion' } });
    fireEvent.keyDown(menu, { key: 'Escape' });
    expect(mockSend).not.toHaveBeenCalledWith('HIDE_CONTEXT_PALETTE');
    expect(mockSend).not.toHaveBeenCalledWith(expect.objectContaining({ type: 'ADD_PREDICATE' }));
    expect(screen.getByRole('button', { name: 'Search options, Motion' })).toBe(options);
    expect(screen.queryByRole('button', { name: 'Studio' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Similarity search' }));
    expect(mockSend).toHaveBeenCalledWith({
      type: 'ADD_PREDICATE',
      data: { predicate: expect.objectContaining({ value: path, scope: 'motion', momentTime: 0 }) },
    });
    fireEvent.click(screen.getByText('Current view'));
    await generate();
    expect(lastJobInput().split('"')).toEqual([expect.any(String), path, '']);
    expect(lastJobInput()).not.toContain('--query64');
  });

  it('rebuilds only requested video frames with the chosen model and sample rate', async () => {
    renderIndex([video]);
    const options = optionsMenu();
    for (const name of ['Midpoint', 'Motion', 'Speech']) fireEvent.click(options.getByLabelText(name));
    fireEvent.click(options.getByText('Advanced settings and coverage'));
    fireEvent.change(options.getByLabelText('Frame model'), { target: { value: 'dinov2-base' } });
    fireEvent.change(options.getByLabelText('Sample rate'), { target: { value: '2' } });
    fireEvent.click(options.getByText('Done'));
    fireEvent.click(screen.getByRole('radio', { name: 'Replace all' }));
    await generate();
    expect(lastJobInput()).toBe(`video-embed --mode=frames --model=dinov2-base --fps=2 --overwrite "${video}"`);
  });

  it('keeps photos in a tag query when only video motion is requested', async () => {
    mockContext.contextPalette.target = { type: 'tag', tag: 'cats' };
    mockContext.contextPalette.selection = [];
    localStorage.setItem('loki.contextPalette.selectedTypes', '[]');
    renderPalette();
    const options = optionsMenu();
    for (const name of ['Midpoint', 'Frames', 'Speech']) fireEvent.click(options.getByLabelText(name));
    fireEvent.click(options.getByText('Done'));
    await generate();
    const [photos, motion] = lastWorkflow();
    expect(decodeQuery64(photos.input)).toBe('(tag:"cats") AND filetype:image');
    expect(decodeQuery64(motion.input)).toBe('tag:"cats"');
    expect(motion.arguments).toContain('--mode=motion');
  });

  it.each(['transcript', 'all', 'everything'])('only generates missing transcripts by request in %s mode', async (mode) => {
    renderIndex([video]);
    const options = optionsMenu();
    if (mode !== 'everything') fireEvent.click(options.getByLabelText('Midpoint'));
    if (mode === 'transcript') {
      fireEvent.click(options.getByLabelText('Motion'));
      fireEvent.click(options.getByLabelText('Frames'));
    }
    await generate();
    expect(lastJobInput()).toContain(`--mode=${mode} `);
    expect(lastJobInput()).not.toContain('--generate-missing');
    fireEvent.click(options.getByLabelText('Generate missing transcripts'));
    await generate();
    expect(lastJobInput()).toContain('--generate-missing');
    fireEvent.click(options.getByText('Midpoint only'));
    await generate();
    expect(lastJobInput()).toBe(`embed "${video}"`);
  });

  it('is not offered when no job can be launched (signed out)', () => {
    mockContext.authToken = null;
    renderPalette();

    expect(screen.queryByText('Current view')).toBeNull();
    // ...and the file context still renders normally.
    expect(screen.getByText('a.jpg')).toBeTruthy();
  });
});
