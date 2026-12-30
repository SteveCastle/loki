jest.mock('../renderer/platform', () => ({
  __esModule: true,
  captureRegion: async () => new Uint8Array([1, 2, 3]),
}));

import { rectFromDrag, runRegionSearch } from '../renderer/region-search';

test('captured reference searches Everything, face capture keeps its original scope', async () => {
  const dispatch = jest.fn();
  const rect = { x: 0, y: 0, width: 20, height: 20 };
  await runRegionSearch(rect, 'token', dispatch);
  expect(dispatch.mock.calls[0][0].data.predicate).toMatchObject({
    type: 'clip', scope: 'everything',
  });
  await runRegionSearch(rect, 'token', dispatch, 'face');
  expect(dispatch.mock.calls[1][0].data.predicate).not.toHaveProperty('scope');
});

test('normalizes a top-left → bottom-right drag', () => {
  expect(rectFromDrag({ x: 10, y: 20 }, { x: 110, y: 220 })).toEqual({
    x: 10, y: 20, width: 100, height: 200,
  });
});

test('normalizes a bottom-right → top-left drag (any direction)', () => {
  expect(rectFromDrag({ x: 110, y: 220 }, { x: 10, y: 20 })).toEqual({
    x: 10, y: 20, width: 100, height: 200,
  });
});
