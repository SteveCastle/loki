import { fireEvent, render, screen } from '@testing-library/react';
import QueryInput from '../renderer/components/query-input/QueryInput';
import { queryStateKey } from '../renderer/query/history';
import { addBlendNode } from '../renderer/query/reducer';
import { DINO, SIGLIP, referenceQuery, similarityBadge } from '../renderer/query/moments';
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

beforeEach(() => jest.clearAllMocks());

const modeButton = (name: string) => screen.getByRole('button', { name });

it('shows classifier strength separately from the rank of a learned motion match', () => {
  const hit = { momentConcept: 'turning', score: 0.27 };
  expect(similarityBadge({ ...hit, momentConceptScore: 0.8 })).toBe('80/100');
  expect(similarityBadge({ ...hit, momentConceptScore: 0.5 })).toBe('50/100');
  expect(similarityBadge(hit)).toBeUndefined();
  expect(similarityBadge({ score: 0.27 })).toBe('27%');
});

it('defaults to Everything and submits an unscoped Photo search only when selected', () => {
  render(<QueryInput {...props} query={{ predicates: [] }} />);
  const submit = () =>
    fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
  expect(modeButton('Everything').getAttribute('aria-pressed')).toBe('true');
  submit();
  expect(props.onSubmitVisual).toHaveBeenLastCalledWith(
    'walking',
    'everything'
  );
  fireEvent.click(modeButton('Photo'));
  submit();
  expect(props.onSubmitVisual).toHaveBeenLastCalledWith('walking');
  fireEvent.click(modeButton('Video'));
  submit();
  expect(props.onSubmitVisual).toHaveBeenLastCalledWith('walking', 'all');
});

it.each(['transcript', 'all'])(
  'runs one text search for %s and keeps it in history',
  (scope) => {
    const query = { predicates: [] };
    const { rerender } = render(<QueryInput {...props} query={query} />);
    fireEvent.click(modeButton('Video'));
    fireEvent.click(screen.getByText('Options'));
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
  fireEvent.click(screen.getByText('Options'));
  expect(screen.queryByRole('option', { name: 'Speech only' })).toBeNull();
  expect(screen.queryByRole('option', { name: 'Visuals + speech' })).toBeNull();
});

it('selects a video index before submitting a text description', () => {
  render(<QueryInput {...props} query={{ predicates: [] }} />);
  fireEvent.click(modeButton('Video'));
  fireEvent.click(screen.getByText('Options'));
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
