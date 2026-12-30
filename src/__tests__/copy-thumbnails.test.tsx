import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import CopyThumbnails, {
  copyVideoThumbnails,
} from '../renderer/components/controls/copy-thumbnails';
import { extendSelection, previewKey, previewSource } from '../renderer/context-selection';
import { fetchMediaPreview, invoke } from '../renderer/platform';

jest.mock('../renderer/platform', () => ({
  fetchMediaPreview: jest.fn(),
  invoke: jest.fn(),
}));

beforeEach(() => jest.clearAllMocks());

it('copies the midpoint for an untimed tag and the first frame for explicit starts', async () => {
  const path = 'film.mp4';
  const items = [
    { path, timeStamp: 0 },
    { path },
    { path, timeStamp: -1 },
    { path, timeStamp: 0, momentStart: 0 },
  ];
  const keys = extendSelection([], 'range', 0, 3, path, items, true);
  // Pin and regenerate consume these same normalized seconds.
  expect(keys.map(previewSource)).toEqual([
    { path },
    { path, timeStamp: 0 },
    { path, timeStamp: 0, searchPreview: true },
  ]);
  (fetchMediaPreview as jest.Mock).mockImplementation(
    async (_p, _cache, t, _signal, search) => `cache/${t ?? 'middle'}-${!!search}.mp4`
  );
  await copyVideoThumbnails(keys, jest.fn());
  expect(invoke).toHaveBeenCalledWith('copy-file-into-clipboard', [
    'cache/middle-false.mp4',
    'cache/-1-false.mp4',
    'cache/-1-true.mp4',
  ]);
});

it('copies each selected video moment as a separate MP4 with one file-list write', async () => {
  const items = [
    { path: 'one.mp4', timeStamp: 0, momentStart: 0 },
    { path: 'one.mp4', timeStamp: 4.25 },
    { path: 'photo.jpg' },
    { path: 'two.mov' },
  ];
  const first = previewKey('one.mp4', 0, true);
  const selection = extendSelection(
    [first],
    'range',
    0,
    3,
    'two.mov',
    items,
    true
  );
  expect(
    extendSelection(selection, 'single', 0, 1, 'one.mp4', items, true)
  ).toEqual([first, 'photo.jpg', 'two.mov']);
  (fetchMediaPreview as jest.Mock).mockImplementation(
    async (_p, _cache, t) => `cache/${t ?? 'middle'}.mp4`
  );
  const close = jest.fn();
  render(
    <CopyThumbnails selection={selection} close={close} notify={jest.fn()} />
  );
  fireEvent.click(screen.getByText('Copy thumbnails (3)'));
  await waitFor(() => expect(close).toHaveBeenCalledTimes(1));
  expect(fetchMediaPreview).toHaveBeenCalledTimes(3);
  expect(fetchMediaPreview).toHaveBeenCalledWith(
    'one.mp4',
    'thumbnail_path_600',
    -1,
    undefined,
    true
  );
  expect(fetchMediaPreview).toHaveBeenCalledWith(
    'one.mp4',
    'thumbnail_path_600',
    4.25,
    undefined,
    undefined
  );
  expect(invoke).toHaveBeenCalledTimes(1);
  expect(invoke).toHaveBeenCalledWith('copy-file-into-clipboard', [
    'cache/-1.mp4',
    'cache/4.25.mp4',
    'cache/middle.mp4',
  ]);
});

it('keeps valid clips on partial failures and never substitutes an original', async () => {
  (fetchMediaPreview as jest.Mock)
    .mockRejectedValueOnce(new Error('offline'))
    .mockResolvedValueOnce('b.mp4')
    .mockResolvedValueOnce('cache/c.mp4');
  await expect(
    copyVideoThumbnails(['a.mp4', 'b.mp4', 'c.mp4'], jest.fn())
  ).resolves.toBe(1);
  expect(invoke).toHaveBeenCalledWith('copy-file-into-clipboard', [
    'cache/c.mp4',
  ]);
  (fetchMediaPreview as jest.Mock).mockResolvedValueOnce(null);
  await expect(copyVideoThumbnails(['a.mp4'], jest.fn())).rejects.toThrow(
    'No video previews'
  );
  expect(invoke).toHaveBeenCalledTimes(1);
});
