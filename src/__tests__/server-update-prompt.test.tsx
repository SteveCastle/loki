import React from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';

const mockInvoke = jest.fn();
const mockSend = jest.fn();
let emitProgress: (p: unknown) => void = () => undefined;
jest.mock('../renderer/platform', () => ({
  isElectron: true,
  invoke: (...args: unknown[]) => mockInvoke(...args),
  send: (...args: unknown[]) => mockSend(...args),
  on: (_channel: string, cb: (p: unknown) => void) => {
    emitProgress = cb;
    return () => undefined;
  },
}));
jest.mock('../renderer/state', () => ({
  GlobalStateContext: jest.requireActual('react').createContext({}),
}));

import { ServerUpdatePrompt } from '../renderer/components/controls/server-install';

const outdated = {
  supported: true,
  running: true,
  installedPath: 'x',
  prompted: true,
  serverVersion: '2.39.0' as string | null,
  appVersion: '2.40.0',
  updateAction: 'install' as string | null,
  updateDismissed: false,
  jobsRunning: 0,
  autoStart: true,
  progress: { phase: 'idle' },
};
let status: typeof outdated;

const advance = (ms: number) =>
  act(async () => {
    await jest.advanceTimersByTimeAsync(ms);
  });
const card = () => screen.queryByRole('status');

beforeEach(() => {
  jest.useFakeTimers();
  mockInvoke.mockReset();
  mockSend.mockReset();
  status = { ...outdated };
  mockInvoke.mockImplementation(async (channel: string) =>
    channel === 'server-install-status' ? { ...status } : undefined
  );
});
afterEach(() => jest.useRealTimers());

it('finds an outdated server that only comes up after the viewer', async () => {
  status = { ...outdated, running: false, updateAction: null };
  render(<ServerUpdatePrompt />);
  await advance(3000);
  expect(card()).toBeNull();
  status = { ...outdated };
  await advance(15_000);
  expect(card()?.textContent).toContain('version 2.39.0');
});

it('updates, follows the progress and reports the result', async () => {
  status.jobsRunning = 2;
  render(<ServerUpdatePrompt />);
  await advance(3000);
  expect(card()?.textContent).toContain('2 jobs are running');
  fireEvent.click(screen.getByText('Update server'));
  expect(mockInvoke).toHaveBeenCalledWith('server-install');
  act(() => emitProgress({ phase: 'installing', upgrade: true }));
  expect(card()?.textContent).toContain('Installing');
  status = { ...outdated, serverVersion: '2.40.0', updateAction: null };
  status.progress = { phase: 'done', upgrade: true } as any;
  await act(async () => emitProgress({ phase: 'done', upgrade: true }));
  expect(card()?.textContent).toContain('Media server updated');
});

it('remembers "Not now" and stays quiet once declined', async () => {
  const view = render(<ServerUpdatePrompt />);
  await advance(3000);
  fireEvent.click(screen.getByText('Not now'));
  expect(mockInvoke).toHaveBeenCalledWith('server-update-dismiss');
  expect(card()).toBeNull();
  view.unmount();
  status.updateDismissed = true;
  render(<ServerUpdatePrompt />);
  await advance(3000);
  expect(card()).toBeNull();
});

it('does not offer to install over a local build', async () => {
  status.updateAction = 'rebuild';
  render(<ServerUpdatePrompt />);
  await advance(3000);
  expect(card()?.textContent).toContain('npm run build:server');
  expect(screen.queryByText('Update server')).toBeNull();
});
