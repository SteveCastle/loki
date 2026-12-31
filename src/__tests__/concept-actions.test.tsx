import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import ConceptActions from '../renderer/components/controls/concept-actions';
import { followConceptJob } from '../renderer/query/concept-refresh';
import type { Query } from '../renderer/query/types';
import type { FeedbackSource } from '../renderer/query/tag-concepts';
import { SIGLIP } from '../renderer/query/moments';

const mockSend = jest.fn();
const mockClose = jest.fn();
const mockFetch = jest.fn();
const mockOff = jest.fn();
let mockEvent: (type: string, event: { data: string }) => void;
let mockQuery: Query;
const mockPalette = {};
jest.mock('../renderer/state', () => ({
  GlobalStateContext: require('react').createContext({
    libraryService: {
      send: (...args: unknown[]) => mockSend(...args),
      getSnapshot: () => ({
        context: {
          query: mockQuery,
          contextPalette: mockPalette,
          authToken: 'abc',
        },
        matches: () => true,
      }),
    },
  }),
}));
jest.mock('../renderer/platform', () => ({ mediaServerBase: 'http://local' }));
jest.mock('../renderer/stream-bus', () => ({
  subscribeStream: (cb: typeof mockEvent) => {
    mockEvent = cb;
    return mockOff;
  },
}));

const realFetch = global.fetch;
beforeEach(() => {
  jest.clearAllMocks();
  global.fetch = mockFetch;
  mockQuery = {
    predicates: [
      {
        type: 'visual',
        value: 'a hand wave',
        exclude: false,
        scope: 'motion',
        refine: false,
        limit: 2000,
      },
      { type: 'tag', value: 'Sports', exclude: true },
    ],
  };
  mockFetch.mockImplementation(async (_, options) => {
    const body = JSON.parse(options.body);
    return {
      ok: true,
      json: async () =>
        body.action === 'list'
          ? {
              concepts: [
                { label: 'Head', phrase: 'nod', busy: true },
                { label: 'Wave', phrase: 'hand wave' },
              ],
            }
          : { jobId: 'queued', state: 'pending' },
    };
  });
});
afterEach(() => {
  global.fetch = realFetch;
  jest.useRealTimers();
});

const samples = [
  { path: 'one.mp4', timeStamp: 0, searchPreview: true },
  { path: 'one.mp4', timeStamp: 2.4 },
  { path: 'two.jpg', timeStamp: 32 },
];
function setup(sources: FeedbackSource[] = samples) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <ConceptActions authToken="abc" samples={sources} onClose={mockClose} />
    </QueryClientProvider>
  );
}

const update = (state: string, id = 'queued') =>
  mockEvent('update', { data: JSON.stringify({ job: { id, state } }) });
const sent = () =>
  mockFetch.mock.calls
    .map(([, options]) => JSON.parse(options.body))
    .find((b) => b.action === 'add');
const searches = () =>
  mockSend.mock.calls.filter(([e]) => e.type === 'APPLY_QUERY_STATE');

it('targets the matching phrase, preserves distinct moments, then refreshes exactly the same query after the palette closes', async () => {
  const ui = setup();
  const input = (await screen.findByLabelText('Concept')) as HTMLSelectElement;
  expect(input.value).toBe('Wave');
  fireEvent.click(screen.getByRole('button', { name: /Negative/ }));
  await waitFor(() => expect(mockClose).toHaveBeenCalled());
  expect(sent()).toEqual({
    action: 'add',
    mode: 'video',
    label: 'Wave',
    positive: false,
    samples: [
      { path: 'one.mp4', timeStamp: 0 },
      { path: 'one.mp4', timeStamp: 2.4 },
    ],
  });
  ui.unmount();
  update('completed', 'unrelated');
  update('in_progress');
  expect(searches()).toHaveLength(0);
  update('completed');
  update('completed');
  expect(searches()).toEqual([
    [{ type: 'APPLY_QUERY_STATE', data: mockQuery }],
  ]);
  expect(mockOff).toHaveBeenCalledTimes(1);
});

it('corrects the exact classified frame at zero and refreshes the active search', async () => {
  const match = { mode: 'photo' as const, model: SIGLIP, startMs: 0, endMs: 0 };
  mockQuery.predicates[0].value = 'nod';
  setup([
    {
      path: 'one.mp4',
      timeStamp: 7.5,
      momentConcept: 'hand wave',
      conceptMatch: match,
    },
  ]);
  expect(
    ((await screen.findByLabelText('Concept')) as HTMLSelectElement).value
  ).toBe('Wave');
  screen.getByText(/Frame at 0:00.000/);
  fireEvent.click(screen.getByRole('button', { name: /Negative/ }));
  await waitFor(() => expect(mockClose).toHaveBeenCalled());
  expect(sent()).toEqual({
    action: 'add',
    mode: 'photo',
    label: 'Wave',
    positive: false,
    samples: [{ path: 'one.mp4', timeStamp: 0, match }],
  });
  update('completed');
  expect(searches()).toEqual([
    [{ type: 'APPLY_QUERY_STATE', data: mockQuery }],
  ]);
});

it('uses the original motion window independent of playback position', async () => {
  const match = {
    mode: 'video' as const,
    model: 'clipstral',
    startMs: 7000,
    endMs: 9500,
  };
  setup([
    {
      path: 'one.mp4',
      timeStamp: 2.5,
      momentConcept: 'hand wave',
      conceptMatch: match,
    },
  ]);
  await screen.findByLabelText('Concept');
  screen.getByText(/Clip 0:07.000–0:09.500/);
  fireEvent.click(screen.getByRole('button', { name: /Positive/ }));
  await waitFor(() => expect(mockClose).toHaveBeenCalled());
  expect(sent().samples).toEqual([{ path: 'one.mp4', timeStamp: 8.25, match }]);
  update('completed');
});

it('can use an unclassified frame for ordinary video feedback', async () => {
  const match = {
    mode: 'photo' as const,
    model: SIGLIP,
    startMs: 2000,
    endMs: 2000,
  };
  setup([{ path: 'one.mp4', timeStamp: 2.5, conceptMatch: match }]);
  await screen.findByLabelText('Concept');
  screen.getByRole('button', { name: 'Photo' });
  fireEvent.click(screen.getByRole('button', { name: /Positive/ }));
  await waitFor(() => expect(mockClose).toHaveBeenCalled());
  expect(sent().mode).toBe('video');
  expect(sent().samples).toEqual([{ path: 'one.mp4', timeStamp: 2.5 }]);
  update('completed');
});

it('accepts feedback during training and refreshes once for the latest batch', async () => {
  setup();
  const concept = await screen.findByLabelText('Concept');
  fireEvent.change(concept, { target: { value: 'Head' } });
  screen.getByText(/Keep labeling/);
  for (const [i, name] of [/Positive/, /Negative/, /Positive/].entries()) {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: async () => ({ jobId: i ? 'next' : 'running', batched: !!i }),
    });
    fireEvent.click(screen.getByRole('button', { name }));
    await waitFor(() => expect(mockClose).toHaveBeenCalledTimes(i + 1));
  }
  expect(mockOff).toHaveBeenCalledTimes(1);
  update('completed', 'running');
  expect(searches()).toHaveLength(0);
  update('completed', 'next');
  expect(searches()).toHaveLength(1);
  expect(mockOff).toHaveBeenCalledTimes(2);
});

it.each(['cancelled', 'error', 'changed search'])(
  'leaves existing results alone after %s',
  async (reason) => {
    setup();
    await screen.findByLabelText('Concept');
    fireEvent.click(screen.getByRole('button', { name: 'Photo' }));
    const input = await screen.findByLabelText('Concept');
    fireEvent.change(input, { target: { value: 'Head' } });
    expect(
      (screen.getByRole('button', { name: /Positive/ }) as HTMLButtonElement)
        .disabled
    ).toBe(false);
    fireEvent.change(input, { target: { value: 'Wave' } });
    fireEvent.click(screen.getByRole('button', { name: /Positive/ }));
    await waitFor(() => expect(mockClose).toHaveBeenCalled());
    expect(sent()).toEqual({
      action: 'add',
      mode: 'photo',
      label: 'Wave',
      positive: true,
      samples: [{ path: 'two.jpg', timeStamp: null }],
    });
    if (reason === 'changed search') mockQuery = { predicates: [] };
    update(reason === 'changed search' ? 'completed' : reason);
    expect(searches()).toHaveLength(0);
    expect(mockOff).toHaveBeenCalledTimes(1);
  }
);

it('recovers a completion missed by the shared stream', async () => {
  jest.useFakeTimers();
  const done = jest.fn();
  const timeout = AbortSignal.timeout;
  AbortSignal.timeout = jest.fn(() => new AbortController().signal);
  try {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: async () => ({ id: 'queued', state: 'completed' }),
    });
    followConceptJob('queued', 'abc', () => true, done);
    await act(async () => {
      jest.advanceTimersByTime(1250);
    });
    expect(mockFetch.mock.calls[0][0]).toBe(
      'http://local/api/job/queued?tail=0'
    );
    expect(done).toHaveBeenCalledTimes(1);
    expect(mockOff).toHaveBeenCalledTimes(1);
  } finally {
    AbortSignal.timeout = timeout;
  }
});

it('keeps the palette open when the server declines the update', async () => {
  setup();
  await screen.findByLabelText('Concept');
  mockFetch.mockResolvedValueOnce({
    ok: false,
    status: 400,
    json: async () => ({ error: 'This concept is already queued' }),
  });
  fireEvent.click(screen.getByRole('button', { name: /Negative/ }));
  await screen.findByText('This concept is already queued');
  expect(mockClose).not.toHaveBeenCalled();
  expect(searches()).toHaveLength(0);
});
