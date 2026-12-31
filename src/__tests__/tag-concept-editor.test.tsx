import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import NewTagModal from '../renderer/components/taxonomy/new-tag-modal';
import type {
  ConceptMode,
  ConceptSample,
  ConceptSelection,
} from '../renderer/query/tag-concepts';

const mockStatus = jest.fn();
const mockCandidates = jest.fn();
const mockTrain = jest.fn();
const mockLinked = jest.fn();
const mockChange = jest.fn();
const mockPreview = jest.fn();
const mockInvoke = jest.fn();
const mockClose = jest.fn();
const token = 'session-token';
const tag = 'Wave';

jest.mock('@xstate/react', () => ({
  useSelector: (_service: any, selector: any) =>
    selector({ context: { authToken: 'session-token' } }),
}));
jest.mock('../renderer/state', () => ({
  GlobalStateContext: require('react').createContext({
    libraryService: { send: jest.fn() },
  }),
}));
jest.mock('../renderer/platform', () => ({
  mediaUrl: (p: string) => '/stream/' + p,
  invoke: (...args: any[]) => mockInvoke(...args),
  fetchMediaPreview: (...args: any[]) => mockPreview(...args),
}));
jest.mock('../renderer/query/tag-concepts', () => ({
  getTagConcept: (...args: any[]) => mockStatus(...args),
  listConceptCandidates: (...args: any[]) => mockCandidates(...args),
  trainTagConcept: (...args: any[]) => mockTrain(...args),
  listLinkedConcepts: (...args: any[]) => mockLinked(...args),
  changeConcept: (...args: any[]) => mockChange(...args),
}));

function example(
  positive: boolean,
  i: number,
  mode: ConceptMode = 'video'
): ConceptSample {
  const name = positive ? 'match' : 'other';
  return {
    path:
      mode === 'photo' ? `C:/media/${name}${i}.jpg` : `C:/media/${name}.mp4`,
    timeStamp: mode === 'photo' || i === 1 ? null : i * 1.25,
    tag: positive ? tag : i === 2 ? 'Sit' : 'Smile',
    positive,
  };
}

const previous: ConceptSelection = {
  label: tag,
  phrase: 'Hand wave',
  all: false,
  temporal: false,
  positives: [example(true, 0)],
  negatives: [example(false, 1)],
};

beforeEach(() => {
  jest.clearAllMocks();
  mockStatus.mockResolvedValue({});
  mockTrain.mockResolvedValue({ jobId: 'train-1', state: 'pending' });
  mockLinked.mockResolvedValue([]);
  mockChange.mockResolvedValue({ ok: true });
  mockPreview.mockImplementation(async (p: string) => 'preview-' + p);
  mockInvoke.mockImplementation(async (key: string) =>
    key === 'get-tag'
      ? { description: 'Current note' }
      : key === 'load-all-tags'
      ? [
          { label: tag, category: 'Gestures', weight: 1 },
          { label: 'Sit', category: 'Gestures', weight: 1 },
          { label: 'Beach', category: 'Places', weight: 1 },
          { label: 'Park', category: 'Places', weight: 1 },
        ]
      : []
  );
  mockCandidates.mockImplementation(
    async (mode: ConceptMode, _label, positive, opts) => {
      if (opts.sibling === 'Beach' || opts.sibling === 'Park') {
        const item = {
          ...example(positive, 2, mode),
          path: opts.sibling + (mode === 'video' ? '.mp4' : '.jpg'),
          tag: opts.sibling,
          ...(positive && { manual: true }),
        };
        return { samples: [item], total: 1, tags: [], category: 'Gestures' };
      }
      const items = Array.from({ length: positive ? 10 : 3 }, (_, i) =>
        example(positive, i, mode)
      ).filter((s) => !opts.sibling || opts.sibling === s.tag);
      const offset = opts.offset || 0;
      return {
        samples: items.slice(offset, offset + opts.limit),
        total: items.length,
        tags: ['Smile', 'Sit'],
        category: 'Gestures',
      };
    }
  );
});

function setup(value = tag) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const ui = render(
    <QueryClientProvider client={client}>
      <NewTagModal
        currentValue={value}
        categoryLabel="Gestures"
        handleClose={mockClose}
      />
    </QueryClientProvider>
  );
  return { ...ui, client };
}

const click = (name: string | RegExp) =>
  fireEvent.click(screen.getByRole('button', { name }));

async function chooseSource(name: string) {
  click('Source tag');
  fireEvent.click(await screen.findByRole('button', { name }));
}

it('previews the current page only and preserves unsaved tag fields and exclusions', async () => {
  const { container } = setup();
  fireEvent.change(await screen.findByDisplayValue('Current note'), {
    target: { value: 'Unsaved text' },
  });
  fireEvent.change(screen.getByDisplayValue(tag), {
    target: { value: 'Unsaved name' },
  });
  click(/Train concept/);
  await screen.findByText('10 selected');
  expect(mockStatus).toHaveBeenCalledWith('video', tag, token);
  await waitFor(() =>
    expect(
      container.querySelectorAll(
        'video[autoplay][loop][playsinline]:not([controls])'
      )
    ).toHaveLength(8)
  );
  const preview = container.querySelector('video')!;
  expect(preview.muted).toBe(true);
  expect(screen.getAllByLabelText('Loading preview')).toHaveLength(8);
  fireEvent.loadedData(preview);
  expect(screen.getAllByLabelText('Loading preview')).toHaveLength(7);
  expect(mockPreview.mock.calls.map((args) => args[2])).toContain(-1);
  expect(mockPreview.mock.calls.map((args) => args[2])).toContain(0);
  click('match.mp4 at 0:00.000');
  expect(screen.getByText('9 selected')).toBeTruthy();
  click('Next page');
  await screen.findByText('9–10 of 10');
  await waitFor(() =>
    expect(container.querySelectorAll('video')).toHaveLength(2)
  );
  click('Back to tag');
  expect(screen.getByDisplayValue('Unsaved text')).toBeTruthy();
  expect(screen.getByDisplayValue('Unsaved name')).toBeTruthy();
  expect(mockClose).not.toHaveBeenCalled();
  click(/Train concept/);
  await screen.findByText('9 selected');
  click('Excluded (1)');
  click('match.mp4 at 0:00.000');
  expect(screen.getByText('10 selected')).toBeTruthy();
});

it('samples sibling tags, allows curation and trains with all minus exceptions', async () => {
  setup();
  click(/Train concept/);
  await screen.findByText('10 selected');
  click('match.mp4 at Midpoint');
  click(/Choose non-matches/);
  await screen.findByText('3 selected');
  expect(mockCandidates).toHaveBeenCalledWith(
    'video',
    tag,
    false,
    expect.objectContaining({ random: true, limit: 9 }),
    token
  );
  expect(
    mockCandidates.mock.calls.some(
      ([, , positive, opts]) => !positive && !opts.random
    )
  ).toBe(false);
  click('other.mp4 at 0:00.000');
  click('Browse');
  await screen.findByText('Matches');
  await chooseSource('Sit');
  await waitFor(() =>
    expect(mockCandidates).toHaveBeenCalledWith(
      'video',
      tag,
      false,
      expect.objectContaining({ sibling: 'Sit', offset: 0 }),
      token
    )
  );
  click('Reshuffle');
  await screen.findByText('1 selected');
  click(/Review training/);
  const phrase = screen.getByLabelText('Search phrase');
  expect((phrase as HTMLInputElement).value).toBe(tag);
  expect((screen.getByRole('checkbox') as HTMLInputElement).checked).toBe(true);
  fireEvent.change(phrase, { target: { value: '...' } });
  expect(
    (screen.getByRole('button', { name: 'Train concept' }) as HTMLButtonElement)
      .disabled
  ).toBe(true);
  fireEvent.change(phrase, { target: { value: '  Hand wave  ' } });
  click('Train concept');
  await screen.findByText('Training queued');
  expect(mockTrain).toHaveBeenCalledWith(
    'video',
    {
      label: tag,
      phrase: 'Hand wave',
      all: true,
      temporal: true,
      positives: [example(true, 1)],
      negatives: [example(false, 2)],
    },
    token
  );
});

it.each(['video', 'photo'] as const)(
  'combines %s picks across categories and keeps them when reshuffling',
  async (mode) => {
    setup();
    click(/Train concept/);
    await screen.findByText('10 selected');
    if (mode === 'photo') {
      click('Photo');
      await screen.findByText('10 selected');
      click('Clear selection');
    }
    const file = (source: string) =>
      source + (mode === 'video' ? '.mp4' : '.jpg');
    const tile = (source: string) =>
      screen.findByRole('button', {
        name: file(source) + (mode === 'video' ? ' at 0:02.500' : ''),
      });
    await chooseSource('Beach');
    const beach = await tile('Beach');
    expect(beach.getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(beach);
    await screen.findByText(mode === 'video' ? '11 selected' : '1 selected');
    click(/Choose non-matches/);
    await screen.findByText(mode === 'video' ? '3 selected' : '1 selected');
    await chooseSource('Park');
    fireEvent.click(await tile('Park'));
    await chooseSource('Sit');
    click('Reshuffle');
    await screen.findByText('Selected (2)');
    await tile('Park');
    click(/Review training/);
    click('Train concept');
    await screen.findByText('Training queued');
    expect(mockTrain).toHaveBeenCalledWith(
      mode,
      expect.objectContaining({
        label: tag,
        all: mode === 'video',
        positives: [
          {
            ...example(true, 2, mode),
            tag: 'Beach',
            path: file('Beach'),
            manual: true,
          },
        ],
        negatives: [
          {
            ...example(false, 2, mode),
            tag: 'Park',
            path: file('Park'),
            pinned: true,
          },
          example(false, 2, mode),
        ],
      }),
      token
    );
  }
);

it('keeps photo and video training independent with no temporal option for photos', async () => {
  const { container } = setup();
  click(/Train concept/);
  await screen.findByText('10 selected');
  click('Clear selection');
  click('match.mp4 at Midpoint');
  click('Photo');
  await screen.findByText('10 selected');
  expect(screen.getByText(/Only indexed photos/)).toBeTruthy();
  await waitFor(() =>
    expect(container.querySelectorAll('img')).toHaveLength(8)
  );
  expect(container.querySelector('video')).toBeNull();
  click('Clear selection');
  click('match0.jpg');
  click('match2.jpg');
  click('Video');
  await screen.findByText('1 selected');
  click('Photo');
  await screen.findByText('2 selected');
  click(/Choose non-matches/);
  await screen.findByText('Selected (2)');
  click(/Review training/);
  expect(screen.queryByRole('checkbox')).toBeNull();
  expect(screen.getByText(/photos and video frames indexed/)).toBeTruthy();
  click('Train concept');
  await screen.findByText('Training queued');
  expect(mockTrain).toHaveBeenCalledWith(
    'photo',
    expect.objectContaining({
      temporal: false,
      all: false,
      positives: [example(true, 0, 'photo'), example(true, 2, 'photo')],
    }),
    token
  );
});

it('plays GIF photos from the MP4 thumbnail returned by the server', async () => {
  const { container } = setup();
  click(/Train concept/);
  await screen.findByText('10 selected');
  mockCandidates.mockResolvedValueOnce({
    samples: [{ ...example(true, 0, 'photo'), path: 'animated.GIF' }],
    tags: [],
    total: 1,
    category: 'Gestures',
  });
  mockPreview.mockResolvedValueOnce('animated-preview.mp4');
  click('Photo');
  await screen.findByText('animated.GIF');
  await waitFor(() =>
    expect(container.querySelector('video')?.getAttribute('src')).toBe(
      '/stream/animated-preview.mp4'
    )
  );
});

it.each([true, false])(
  'extends original clips with only one class (matching: %s)',
  async (positive) => {
    mockStatus.mockResolvedValue({
      baseExamples: true,
      selection: {
        ...previous,
        positives: positive ? previous.positives : [],
        negatives: [],
        temporal: positive,
      },
    });
    setup();
    click(/Train concept/);
    const notice = await screen.findByText(/keeps its original training clips/);
    expect(notice.textContent).toContain(previous.phrase);
    click(/Choose non-matches/);
    const candidate = await screen.findByRole('button', {
      name: 'other.mp4 at 0:02.500',
    });
    expect(
      mockCandidates.mock.calls.some(([, , , options]) => options.random)
    ).toBe(false);
    if (!positive) {
      expect(
        (
          screen.getByRole('button', {
            name: /Review training/,
          }) as HTMLButtonElement
        ).disabled
      ).toBe(true);
      fireEvent.click(candidate);
    }
    click(/Review training/);
    expect(
      (screen.getByLabelText('Search phrase') as HTMLInputElement).readOnly
    ).toBe(true);
    const temporal = screen.getByLabelText(
      'Learn motion over time'
    ) as HTMLInputElement;
    expect(temporal.disabled).toBe(true);
    expect(temporal.checked).toBe(positive);
    click('Retrain concept');
    await screen.findByText('Training queued');
    expect(mockTrain).toHaveBeenCalledWith(
      'video',
      {
        ...previous,
        positives: positive ? previous.positives : [],
        negatives: positive ? [] : [{ ...example(false, 2), pinned: true }],
        temporal: positive,
      },
      token
    );
  }
);

it('can revise a previous run, polls its progress and returns to training after completion', async () => {
  mockStatus
    .mockResolvedValueOnce({
      jobId: 'old',
      state: 'completed',
      trainedAt: '2026-01-01',
      selection: previous,
    })
    .mockResolvedValue({
      jobId: 'next',
      state: 'completed',
      logs: ['Finished'],
      trainedAt: '2026-01-02',
      selection: previous,
    });
  mockTrain.mockResolvedValue({
    jobId: 'next',
    state: 'in_progress',
    done: 1,
    total: 2,
  });
  setup();
  click(/Train concept/);
  await screen.findByText('1 selected');
  click(/Choose non-matches/);
  expect(screen.getByText('Selected (1)')).toBeTruthy();
  click(/Review training/);
  expect(
    (screen.getByLabelText('Search phrase') as HTMLInputElement).readOnly
  ).toBe(true);
  click('Retrain concept');
  await screen.findByText('Training in progress');
  expect(screen.getByRole('progressbar').getAttribute('value')).toBe('1');
  await screen.findByText('Training complete', {}, { timeout: 4000 });
  expect(screen.getByLabelText('Training log').textContent).toBe('Finished');
  click('Review examples');
  await screen.findByText('1 selected');
});

it('lets users clear invalid saved examples and fix a failed unpublished phrase', async () => {
  mockStatus.mockResolvedValue({
    state: 'error',
    error: 'Missing preview',
    jobId: 'failed',
    selection: previous,
  });
  setup();
  click(/Train concept/);
  await screen.findByText('1 selected');
  click(/View log/);
  expect(screen.getByText('Missing preview')).toBeTruthy();
  click('Review examples');
  click(/Choose non-matches/);
  click('Clear');
  expect(
    (
      screen.getByRole('button', {
        name: /Review training/,
      }) as HTMLButtonElement
    ).disabled
  ).toBe(true);
  fireEvent.click(
    await screen.findByRole('button', { name: 'other.mp4 at 0:02.500' })
  );
  click(/Review training/);
  expect(
    (screen.getByLabelText('Search phrase') as HTMLInputElement).readOnly
  ).toBe(false);
});

it('does not start a concept for a new unsaved tag', () => {
  setup('');
  expect(screen.queryByText(/Train concept/)).toBeNull();
  expect(mockStatus).not.toHaveBeenCalled();
  expect(mockLinked).not.toHaveBeenCalled();
});

const photoConcept = {
  id: 'p',
  mode: 'photo',
  phrase: 'Raised hand',
  origin: 'tag',
  trainedAt: '2026-01-01',
};
const videoConcept = {
  id: 'v',
  mode: 'video',
  phrase: previous.phrase,
  origin: 'script',
  temporal: true,
  trainedAt: '2026-01-01',
};

it('shows both linked concepts, renames the trigger independently and opens the right mode', async () => {
  mockLinked.mockResolvedValue([photoConcept, videoConcept]);
  const { client } = setup();
  const row = await screen.findByRole('group', {
    name: 'photo concept Raised hand',
  });
  expect(mockLinked).toHaveBeenCalledWith(tag, token, expect.any(AbortSignal));
  expect(screen.getByText('Video · Temporal · Script · Ready')).toBeTruthy();
  fireEvent.change(screen.getByDisplayValue(tag), {
    target: { value: 'Unsaved' },
  });
  client.setQueryData(['trained-concepts', 'photo'], [photoConcept]);
  fireEvent.click(within(row).getByRole('button', { name: 'Rename' }));
  const phrase = screen.getByLabelText('Trigger phrase');
  fireEvent.change(phrase, { target: { value: ' ' } });
  expect((screen.getByText('Save phrase') as HTMLButtonElement).disabled).toBe(
    true
  );
  mockChange.mockRejectedValueOnce(new Error('Trigger is already in use'));
  fireEvent.change(phrase, { target: { value: ' Other phrase ' } });
  click('Save phrase');
  await screen.findByText('Trigger is already in use');
  mockLinked.mockResolvedValue([
    { ...photoConcept, phrase: 'Other phrase' },
    videoConcept,
  ]);
  click('Save phrase');
  await screen.findByText('Other phrase');
  expect(mockChange).toHaveBeenLastCalledWith(
    photoConcept,
    { action: 'rename', phrase: 'Other phrase' },
    token
  );
  expect(
    client.getQueryState(['trained-concepts', 'photo'])?.isInvalidated
  ).toBe(true);
  expect(screen.getByDisplayValue('Unsaved')).toBeTruthy();
  fireEvent.click(within(row).getByRole('button', { name: /Retrain/ }));
  await waitFor(() =>
    expect(mockStatus).toHaveBeenCalledWith('photo', tag, token)
  );
});

it('protects training concepts and requires confirmation before removing saved examples', async () => {
  const busy = { ...photoConcept, busy: true, state: 'in_progress' };
  mockLinked.mockResolvedValue([busy, videoConcept]);
  setup();
  const locked = await screen.findByRole('group', {
    name: 'photo concept Raised hand',
  });
  for (const name of ['Delete', 'Rename']) {
    expect(
      (within(locked).getByRole('button', { name }) as HTMLButtonElement)
        .disabled
    ).toBe(true);
  }
  const row = screen.getByRole('group', { name: 'video concept Hand wave' });
  fireEvent.click(within(row).getByRole('button', { name: 'Delete' }));
  screen.getByText(/saved example selections/);
  fireEvent.click(within(row).getByRole('button', { name: 'Cancel' }));
  expect(mockChange).not.toHaveBeenCalled();
  fireEvent.click(within(row).getByRole('button', { name: 'Delete' }));
  mockLinked.mockResolvedValue([busy]);
  click('Delete concept');
  await waitFor(() => expect(screen.queryByText('Hand wave')).toBeNull());
  expect(mockChange).toHaveBeenCalledWith(
    videoConcept,
    { action: 'delete' },
    token
  );
  expect(screen.getByText('Raised hand')).toBeTruthy();
  click('View job');
  await waitFor(() =>
    expect(mockStatus).toHaveBeenCalledWith('photo', tag, token)
  );
});

it('separates added matches from exclusions and preserves manual negatives on reshuffle', async () => {
  const extra = { ...example(true, 32), manual: true };
  const negative = { ...example(false, 22), manual: true };
  mockStatus.mockResolvedValue({
    selection: {
      ...previous,
      all: true,
      positives: [extra, example(true, 0)],
      negatives: [negative],
    },
  });
  setup();
  click(/Train concept/);
  await screen.findByText('10 selected');
  click('Added (1)');
  click('match.mp4 at 0:40.000');
  expect(screen.getByText('9 selected')).toBeTruthy();
  click('Excluded (1)');
  click('match.mp4 at 0:00.000');
  expect(screen.getByText('10 selected')).toBeTruthy();
  click(/Choose non-matches/);
  click('Reshuffle');
  await screen.findByText('4 selected');
  click(/Review training/);
  click('Train concept');
  await screen.findByText('Training queued');
  expect(mockTrain.mock.calls[0][1].negatives).toContainEqual(negative);
  expect(mockTrain.mock.calls[0][1].positives).toEqual([]);
});

it('follows rolling log updates until the user scrolls back and keeps the report on completion', async () => {
  const active = { state: 'in_progress', jobId: 'active', logs: ['One'] };
  mockStatus.mockResolvedValue(active);
  const { client } = setup();
  click(/Train concept/);
  const log = await screen.findByLabelText('Training log');
  const update = (line: string, state = 'in_progress') =>
    client.setQueryData(['tag-concept', 'video', tag], {
      ...active,
      state,
      logs: [line],
    });
  Object.defineProperties(log, {
    scrollHeight: { value: 600 },
    clientHeight: { value: 150 },
  });
  update('Two');
  await waitFor(() => expect(log.scrollTop).toBe(600));
  fireEvent.scroll(log, { target: { scrollTop: 50 } });
  update('Three');
  await screen.findByText('Three');
  expect(log.scrollTop).toBe(50);
  fireEvent.scroll(log, { target: { scrollTop: 450 } });
  update('Four', 'completed');
  await screen.findByText('Training complete');
  expect(log.scrollTop).toBe(600);
});
