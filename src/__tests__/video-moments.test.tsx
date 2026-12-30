import { fireEvent, render, screen } from '@testing-library/react';
import QueryInput from '../renderer/components/query-input/QueryInput';
import { queryStateKey } from '../renderer/query/history';
import { addBlendNode } from '../renderer/query/reducer';
import { DINO, SIGLIP, referenceQuery } from '../renderer/query/moments';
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

it('selects a video index before submitting a text description', () => {
  render(<QueryInput {...props} query={{ predicates: [] }} />);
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
  fireEvent.change(screen.getByLabelText('Search in'), {
    target: { value: 'both' },
  });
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
