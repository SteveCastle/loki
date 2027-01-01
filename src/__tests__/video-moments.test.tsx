import { fireEvent, render, screen } from '@testing-library/react';
import QueryInput from '../renderer/components/query-input/QueryInput';
import { queryStateKey } from '../renderer/query/history';
import { addBlendNode } from '../renderer/query/reducer';
import {
  DINO,
  SIGLIP,
  INDEX_OPTIONS_KEY,
  referenceQuery,
  similarityBadge,
} from '../renderer/query/moments';
import {
  SEARCH_OPTIONS_KEY,
  referenceOptions,
} from '../renderer/query/search-preferences';
import { predicateKey, type Predicate } from '../renderer/query/types';

jest.mock('../renderer/hooks/useMeaningMode', () => ({
  useMeaningMode: () => ({ meaningMode: true, setMeaningMode: jest.fn() }),
}));
jest.mock('../renderer/platform', () => ({ mediaUrl: (path: string) => path }));

const props = {
  textValue: 'walking',
  onTextChange: jest.fn(),
  onSubmitText: jest.fn(),
  onRemovePredicate: jest.fn(),
  onToggleExclude: jest.fn(),
  onSetPredicateJoin: jest.fn(),
  onClearAll: jest.fn(),
  onClearText: jest.fn(),
  onScopeQuery: jest.fn(),
  onSubmitVisual: jest.fn(),
};

beforeEach(() => {
  jest.clearAllMocks();
  localStorage.clear();
});

const modeButton = (name: string) => screen.getByRole('button', { name });
const openOptions = () =>
  fireEvent.click(screen.getByRole('button', { name: /^Search options,/ }));

it('shows classifier strength separately from the rank of a concept match', () => {
  const hit = { momentConcept: 'turning', score: 0.27, similarityScore: 0.89 };
  expect(similarityBadge({ ...hit, momentConceptScore: 0.8 })).toBe('80/100');
  expect(similarityBadge({ ...hit, momentConceptScore: 0.5 })).toBe('50/100');
  expect(similarityBadge(hit)).toBeUndefined();
  expect(similarityBadge({ score: 0.27 })).toBe('27%');
});

it('shows raw similarity instead of a fused rank and reserves 100% for exact matches', () => {
  expect(similarityBadge({ score: 1, similarityScore: 0.736 })).toBe('74%');
  expect(similarityBadge({ score: 1, similarityScore: 0 })).toBe('0%');
  expect(similarityBadge({ score: 0.8, similarityScore: 0.999998 })).toBe('99%');
  expect(similarityBadge({ score: 0.8, similarityScore: 0.999999 })).toBe('100%');
  expect(similarityBadge({ score: 0.8, similarityScore: 1 })).toBe('100%');
  expect(similarityBadge({ score: 0.998 })).toBe('99%');
  expect(similarityBadge({ score: 1, similarityScore: NaN })).toBeUndefined();
  expect(similarityBadge({ score: 0.2, similarityScore: 0.98, supplemental: true })).toBeUndefined();
});

it('defaults to Everything and submits an unscoped Photo search only when selected', () => {
  render(<QueryInput {...props} query={{ predicates: [] }} />);
  const submit = () =>
    fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
  expect(screen.queryByRole('dialog')).toBeNull();
  openOptions();
  expect(modeButton('Everything').getAttribute('aria-pressed')).toBe('true');
  submit();
  expect(props.onSubmitVisual).toHaveBeenLastCalledWith(
    'walking',
    'everything'
  );
  fireEvent.click(modeButton('Photo'));
  submit();
  expect(props.onSubmitVisual).toHaveBeenLastCalledWith('walking');
  openOptions();
  fireEvent.click(modeButton('Video'));
  submit();
  expect(props.onSubmitVisual).toHaveBeenLastCalledWith('walking', 'all');
});

it.each(['transcript', 'all', 'frames'])(
  'runs one text search for %s and keeps it in history',
  (scope) => {
    const query = { predicates: [] };
    const { rerender } = render(<QueryInput {...props} query={query} />);
    openOptions();
    fireEvent.click(modeButton('Video'));
    fireEvent.change(screen.getByLabelText('Search in'), {
      target: { value: scope },
    });
    fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
    expect(props.onSubmitVisual).toHaveBeenCalledWith('walking', scope);

    const text: Predicate = {
      type: 'visual',
      value: 'walking',
      exclude: false,
      scope: 'all',
    };
    rerender(<QueryInput {...props} query={{ predicates: [text] }} />);
    fireEvent.change(screen.getByLabelText('Search in'), {
      target: { value: scope },
    });
    const [next] = props.onScopeQuery.mock.calls[0][0];
    expect(next).toMatchObject({ type: 'visual', value: 'walking', scope });
    if (scope === 'frames') expect(next.frameModel).toBe(SIGLIP);
    expect(queryStateKey({ predicates: [next] })).not.toBe(
      queryStateKey({ predicates: [text] })
    );
  }
);

it('keeps speech search text-only when an image is added', () => {
  const text: Predicate = {
    type: 'visual',
    value: 'running',
    exclude: false,
    scope: 'all',
  };
  const query = addBlendNode({ predicates: [text] }, predicateKey(text), {
    kind: 'image',
    value: 'a.jpg',
  });
  expect(query.predicates[0].scope).toBe('both');
  render(<QueryInput {...props} query={query} />);
  openOptions();
  expect(screen.queryByRole('option', { name: 'Speech only' })).toBeNull();
  expect(screen.queryByRole('option', { name: 'Visuals + speech' })).toBeNull();
});

it('selects a video index before submitting a text description', () => {
  render(<QueryInput {...props} query={{ predicates: [] }} />);
  openOptions();
  fireEvent.click(modeButton('Video'));
  fireEvent.change(screen.getByLabelText('Search in'), {
    target: { value: 'motion' },
  });
  fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
  expect(props.onSubmitVisual).toHaveBeenCalledWith('walking', 'motion');
});

it('changes captured-image scope without losing tags or composite nodes', () => {
  const tag: Predicate = { type: 'tag', value: 'travel', exclude: false };
  const image: Predicate = {
    type: 'clip',
    value: 'data:image/png;base64,AA==',
    exclude: false,
    nodes: [{ kind: 'image', value: 'example.jpg' }],
    blendMode: 'shared',
  };
  render(<QueryInput {...props} query={{ predicates: [tag, image] }} />);
  openOptions();
  expect(modeButton('Photo').getAttribute('aria-pressed')).toBe('true');
  fireEvent.click(modeButton('Video'));
  expect(props.onScopeQuery).toHaveBeenCalledWith([
    tag,
    expect.objectContaining({
      value: image.value,
      scope: 'both',
      nodes: image.nodes,
    }),
  ]);
  expect(props.onScopeQuery.mock.calls[0][0][1].blendMode).toBeUndefined();
});

it('remembers the selected video scope and refinement across surfaces and remounts', () => {
  const query = { predicates: [] };
  const first = render(<QueryInput {...props} query={query} />);
  openOptions();
  fireEvent.click(modeButton('Video'));
  fireEvent.change(screen.getByLabelText('Search in'), {
    target: { value: 'motion' },
  });
  const refine = screen.getByRole('switch', { name: 'Refine timestamps' });
  fireEvent.click(refine);
  fireEvent.keyDown(refine, { key: 'Escape' });
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(document.activeElement).toBe(modeButton('Search options, Motion'));
  expect(JSON.parse(localStorage.getItem(SEARCH_OPTIONS_KEY)!)).toMatchObject({
    mode: 'video',
    video: 'motion',
    refine: false,
  });
  first.unmount();
  render(<QueryInput {...props} query={query} />);
  fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
  expect(props.onSubmitVisual).toHaveBeenLastCalledWith(
    'walking',
    'motion',
    false
  );
  openOptions();
  fireEvent.click(modeButton('Photo'));
  expect(referenceOptions()).toEqual({});
  openOptions();
  fireEvent.click(modeButton('Video'));
  expect((screen.getByLabelText('Search in') as HTMLSelectElement).value).toBe(
    'motion'
  );
  fireEvent.pointerDown(document.body);
  expect(screen.queryByRole('dialog')).toBeNull();
});

it('uses stored options for new references while preserving existing queries and index settings', () => {
  localStorage.setItem(
    INDEX_OPTIONS_KEY,
    JSON.stringify({ model: SIGLIP, fps: 2 })
  );
  localStorage.setItem(
    SEARCH_OPTIONS_KEY,
    JSON.stringify({ mode: 'video', video: 'transcript', refine: false })
  );
  expect(referenceOptions()).toEqual({
    scope: 'both',
    frameModel: SIGLIP,
    refine: false,
  });
  const source: Predicate = {
    type: 'similar',
    value: 'dog.jpg',
    scope: 'frames',
    exclude: false,
  };
  render(<QueryInput {...props} query={{ predicates: [source] }} />);
  openOptions();
  expect((screen.getByLabelText('Search in') as HTMLSelectElement).value).toBe(
    'frames'
  );
  fireEvent.change(screen.getByLabelText('Frame model'), {
    target: { value: DINO },
  });
  expect(referenceOptions()).toEqual(
    expect.objectContaining({ scope: 'frames', frameModel: DINO })
  );
  expect(JSON.parse(localStorage.getItem(INDEX_OPTIONS_KEY)!)).toEqual({
    model: SIGLIP,
    fps: 2,
  });
});

it.each([
  '{',
  'null',
  '{"mode":"other","video":"bogus","frameModel":"bad","refine":"false"}',
])('falls back to Everything with invalid saved options %s', (raw) => {
  localStorage.setItem(SEARCH_OPTIONS_KEY, raw);
  render(<QueryInput {...props} query={{ predicates: [] }} />);
  expect(modeButton('Search options, Everything')).toBeTruthy();
  expect(referenceOptions()).toEqual({
    scope: 'everything',
    frameModel: SIGLIP,
  });
});

it('preserves timestamps and frame model in history and uses a text-capable encoder for text blends', () => {
  const ref = (t: number) =>
    referenceQuery([], 'AND', 'a.mp4', 'frames', DINO, t);
  const zero = { predicates: ref(0) };
  const later = { predicates: ref(12.25) };
  expect(queryStateKey(zero)).not.toEqual(queryStateKey(later));
  const next = addBlendNode(zero, predicateKey(zero.predicates[0]), {
    kind: 'text',
    value: 'sand',
  });
  expect(next.predicates[0]).toMatchObject({
    momentTime: 0,
    frameModel: SIGLIP,
  });
  expect(zero.predicates[0].frameModel).toBe(DINO);
});
