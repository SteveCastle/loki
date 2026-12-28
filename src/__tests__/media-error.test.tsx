import { act, render, screen } from '@testing-library/react';

// "Remove from Library" erases an item's tags, so it belongs only to a file
// that is gone, not to one the viewer merely can't show.

const mockInvoke = jest.fn();
let mockElectron = true;

jest.mock('@xstate/react', () => ({
  useSelector: (_s: any, selector: any) => selector({ context: { canWrite: true } }),
}));
jest.mock('../renderer/state', () => {
  const React = require('react');
  return {
    __esModule: true,
    GlobalStateContext: React.createContext({ libraryService: { send: () => undefined } }),
  };
});
jest.mock('../renderer/platform', () => ({
  __esModule: true,
  get isElectron() {
    return mockElectron;
  },
  invoke: (...args: any[]) => mockInvoke(...args),
}));

import MediaError from '../renderer/components/media-viewers/media-error';

const show = async (exists: unknown) => {
  mockInvoke.mockReset().mockResolvedValue(exists);
  render(<MediaError path="a.mkv" />);
  await act(async () => undefined);
};

beforeEach(() => {
  mockElectron = true;
});

it('offers removal when the file is gone', async () => {
  await show(false);
  expect(mockInvoke).toHaveBeenCalledWith('media-file-exists', ['a.mkv']);
  expect(screen.getByText('Media unavailable.')).toBeTruthy();
  expect(screen.getByText('Remove from Library')).toBeTruthy();
});

it('says a file that is still there cannot be shown, without offering removal', async () => {
  await show(true);
  expect(screen.getByText(/can’t show this file/)).toBeTruthy();
  expect(screen.queryByText('Media unavailable.')).toBeNull();
  expect(screen.queryByText('Remove from Library')).toBeNull();
});

it('does not offer removal before it knows', () => {
  mockInvoke.mockReset().mockReturnValue(new Promise(() => undefined));
  render(<MediaError path="a.mkv" />);
  expect(screen.queryByText('Remove from Library')).toBeNull();
});

it('stays as it was on the web, where nothing can check', async () => {
  mockElectron = false;
  await show(undefined);
  expect(mockInvoke).not.toHaveBeenCalled();
  expect(screen.getByText('Remove from Library')).toBeTruthy();
});
