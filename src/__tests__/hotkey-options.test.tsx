import { act, fireEvent, render, screen } from '@testing-library/react';
import { keyCombo } from '../renderer/key-combo';

const mockSend = jest.fn();
const mockHotKeys: Record<string, string> = {
  incrementCursor: 'arrowright',
  deleteFile: 'delete',
  toggleTagPreview: 'shift',
  togglePlayPause: ' ',
};

jest.mock('@xstate/react', () => ({
  useSelector: (_service: unknown, selector: (s: unknown) => unknown) =>
    selector({ context: { hotKeys: mockHotKeys } }),
}));
jest.mock('../renderer/state', () => ({
  __esModule: true,
  GlobalStateContext: jest
    .requireActual('react')
    .createContext({ libraryService: { send: mockSend } }),
}));

import HotKeyOptions from '../renderer/components/controls/hotkey-options';

const keyOf = (name: string) =>
  screen.getByRole('button', { name: new RegExp(`^${name}`) });

describe('changing a key', () => {
  const appShortcut = jest.fn();
  beforeEach(() => {
    mockSend.mockClear();
    appShortcut.mockClear();
    window.addEventListener('keydown', appShortcut);
  });
  afterEach(() => window.removeEventListener('keydown', appShortcut));

  test('the next key pressed becomes the key, and does nothing else', () => {
    render(<HotKeyOptions />);
    fireEvent.click(keyOf('Increment cursor'));
    expect(keyOf('Increment cursor').textContent).toMatch(/press a key/i);
    fireEvent.keyDown(document.body, { key: 'Control', code: 'ControlLeft' });
    expect(mockSend).not.toHaveBeenCalled();
    fireEvent.keyDown(document.body, {
      key: 'J',
      code: 'KeyJ',
      ctrlKey: true,
      shiftKey: true,
    });
    expect(mockSend).toHaveBeenCalledWith('CHANGE_HOTKEY', {
      data: { incrementCursor: 'j+control+shift' },
    });
    expect(appShortcut).not.toHaveBeenCalled();
    fireEvent.keyDown(document.body, { key: 'k', code: 'KeyK' });
    expect(mockSend).toHaveBeenCalledTimes(1);
    expect(appShortcut).toHaveBeenCalledTimes(1);
  });

  test('resets all bindings, including the persisted copy shortcut', () => {
    mockHotKeys.incrementCursor = 'j';
    render(<HotKeyOptions />);
    fireEvent.click(screen.getByRole('button', { name: /Reset shortcuts/ }));
    expect(mockSend).toHaveBeenCalledWith('CHANGE_HOTKEY', {
      data: expect.objectContaining({ incrementCursor: 'arrowright', copyFile: 'c+control' }),
    });
    mockHotKeys.incrementCursor = 'arrowright';
  });

  test('Escape keeps the old key', () => {
    render(<HotKeyOptions />);
    fireEvent.click(keyOf('Increment cursor'));
    fireEvent.keyDown(document.body, { key: 'Escape', code: 'Escape' });
    expect(mockSend).not.toHaveBeenCalled();
    expect(appShortcut).not.toHaveBeenCalled();
    expect(keyOf('Increment cursor').textContent).toBe('arrowright');
  });

  test('a key in use is refused by the name of what it does', () => {
    render(<HotKeyOptions />);
    fireEvent.click(keyOf('Increment cursor'));
    fireEvent.keyDown(document.body, { key: 'Delete', code: 'Delete' });
    expect(mockSend).not.toHaveBeenCalled();
    expect(screen.getByRole('alert').textContent).toMatch(/Delete file/);
    // Still waiting for another one.
    fireEvent.keyDown(document.body, { key: 'x', code: 'KeyX' });
    expect(mockSend).toHaveBeenCalledWith('CHANGE_HOTKEY', {
      data: { incrementCursor: 'x' },
    });
  });

  test('closing the settings stops waiting', () => {
    const { unmount } = render(<HotKeyOptions />);
    fireEvent.click(keyOf('Increment cursor'));
    act(() => unmount());
    fireEvent.keyDown(document.body, { key: 'x', code: 'KeyX' });
    expect(mockSend).not.toHaveBeenCalled();
  });

  test('the two that work while Shift or Ctrl is held stay as they are', () => {
    render(<HotKeyOptions />);
    expect(screen.queryByRole('button', { name: /Toggle tag preview/ })).toBeNull();
    expect(screen.getByText('shift')).toBeTruthy();
    expect(screen.getByText('space')).toBeTruthy();
  });
});

test('keyCombo writes a press the way shortcuts are stored', () => {
  const press = (init: KeyboardEventInit) =>
    keyCombo(new KeyboardEvent('keydown', init));
  expect(press({ key: '!', code: 'Digit1', shiftKey: true })).toBe('1+shift');
  expect(press({ key: ' ', code: 'Space' })).toBe(' ');
  expect(press({ key: 'c', code: 'KeyC', metaKey: true })).toBe('c+control');
  expect(press({ key: 'Alt', code: 'AltLeft' })).toBeNull();
});
