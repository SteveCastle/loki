import { fireEvent, render, screen, act } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import Transcript from '../renderer/components/metadata/transcript';
import { parseTimedTranscript } from '../renderer/components/metadata/timed-transcript';

const mockSend = jest.fn();
const mockLoad = jest.fn();
const mockInvoke = jest.fn();
const mockSubtitle = jest.fn();
let mockElectron = true;
const path = 'C:/media/film.mp4';
const mockContext = {
  settings: { followTranscript: false },
  videoPlayer: { actualVideoTime: 3723.5 },
  library: [{ path }],
  cursor: 0,
};

jest.mock('@xstate/react', () => ({
  useSelector: (_service: any, selector: any) =>
    selector({ context: mockContext }),
}));
jest.mock('../renderer/filter', () => ({
  __esModule: true,
  default: (_id: string, _text: string, library: any[]) => library,
}));
jest.mock('../renderer/state', () => ({
  GlobalStateContext: require('react').createContext({
    libraryService: { send: (...args: any[]) => mockSend(...args) },
  }),
}));
jest.mock('../renderer/platform', () => ({
  get isElectron() {
    return mockElectron;
  },
  invoke: (...args: any[]) => mockInvoke(...args),
  findSubtitle: (...args: any[]) => mockSubtitle(...args),
  transcript: { loadTranscript: (...args: any[]) => mockLoad(...args) },
}));
jest.mock('../renderer/components/metadata/generate-transcript', () => ({
  __esModule: true,
  default: ({ label }: { label: string }) => <button>{label}</button>,
}));

const vtt =
  '\ufeffWEBVTT\r\n\r\nNOTE example\r\n00:00 --> 00:01\r\nskip\r\n\r\n' +
  '1\r\n00:00.000 --> 00:02.500 align:start\r\nFirst line\r\n\r\n' +
  '01:02:03.125 --> 01:02:04.000\r\n<v Tina><b>See</b> &amp;\r\nhear';
const srt = '1\n00:00:09,200 --> 00:00:12,500\nA subtitle';
const localCue = {
  startTime: '01:02:03.125',
  endTime: '01:02:05.500',
  text: 'Local edit',
};

function viewer() {
  const client = new QueryClient({
    defaultOptions: { queries: { staleTime: Infinity, retry: false } },
  });
  const mount = () =>
    render(
      <QueryClientProvider client={client}>
        <Transcript />
      </QueryClientProvider>
    );
  return { mount, client };
}

beforeEach(() => {
  mockElectron = true;
  mockSend.mockReset();
  mockLoad.mockReset().mockResolvedValue(null);
  mockSubtitle.mockReset().mockResolvedValue(null);
  mockInvoke.mockReset().mockResolvedValue({ transcript: vtt });
});

it('prefers usable editable VTT, preserving the editor and hour-long clocks', async () => {
  mockLoad.mockResolvedValue([localCue]);
  viewer().mount();
  const text = await screen.findByText('Local edit');
  expect(mockInvoke).not.toHaveBeenCalled();
  expect(mockSubtitle).not.toHaveBeenCalled();
  expect(screen.getByText('Regenerate Transcript')).toBeTruthy();
  fireEvent.click(text);
  expect(mockSend).toHaveBeenCalledWith(
    'SET_VIDEO_TIME',
    expect.objectContaining({ timeStamp: 3723.125 })
  );
  fireEvent.doubleClick(text);
  expect(screen.getByDisplayValue('Local edit')).toBeTruthy();
});

it.each([true, false])(
  'shows searchable read-only library cues and seeks to exact timestamps (desktop=%s)',
  async (electron) => {
    mockElectron = electron;
    const { client, mount } = viewer();
    client.setQueryData(['file-metadata', path], { transcript: vtt });
    const { container } = mount();
    const text = await screen.findByText('See & hear');
    expect(mockLoad).toHaveBeenCalledTimes(electron ? 1 : 0);
    expect(mockInvoke).not.toHaveBeenCalled();
    expect(text.closest('li')?.classList.contains('active')).toBe(true);
    expect(screen.getByText(/Library transcript · Read-only/)).toBeTruthy();
    expect(screen.queryByLabelText('Delete cue')).toBeNull();
    expect(
      screen.queryByText(/Insert at|Generate Transcript|Regenerate Transcript/)
    ).toBeNull();
    expect(screen.queryByText('skip')).toBeNull();
    fireEvent.doubleClick(text);
    expect(container.querySelector('textarea')).toBeNull();
    fireEvent.click(screen.getByText('First line'));
    expect(mockSend).toHaveBeenCalledWith(
      'SET_VIDEO_TIME',
      expect.objectContaining({ timeStamp: 0 })
    );
    (container.querySelector('.Transcript') as HTMLElement).scrollTo =
      jest.fn();
    fireEvent.change(screen.getByRole('textbox'), {
      target: { value: 'hear' },
    });
    expect(container.querySelector('mark.current')?.textContent).toBe('hear');
  }
);

it('falls back after a sidecar error and switches to the restored VTT on refresh', async () => {
  mockLoad.mockRejectedValueOnce(new Error('missing'));
  const { client, mount } = viewer();
  mount();
  await screen.findByText('First line');
  expect(mockInvoke).toHaveBeenCalledWith('load-file-metadata', [path]);
  mockLoad.mockResolvedValue([localCue]);
  await act(async () => {
    await client.invalidateQueries(['transcript', path]);
  });
  await screen.findByText('Local edit');
  expect(screen.queryByText('First line')).toBeNull();
  expect(screen.getByLabelText('Delete cue')).toBeTruthy();
});

it('shows SRT subtitles with comma fractions and no destructive controls', async () => {
  mockLoad.mockResolvedValue([]);
  mockSubtitle.mockResolvedValue({ ext: 'srt', content: srt });
  viewer().mount();
  fireEvent.click(await screen.findByText('A subtitle'));
  expect(mockSend).toHaveBeenCalledWith(
    'SET_VIDEO_TIME',
    expect.objectContaining({ timeStamp: 9.2 })
  );
  expect(screen.queryByLabelText('Delete cue')).toBeNull();
});

it('never assigns a fake timestamp or offers to overwrite saved plain text', async () => {
  mockInvoke.mockResolvedValue({ transcript: 'Text without times' });
  viewer().mount();
  await screen.findByText('Text without times');
  expect(screen.queryByText('Generate Transcript')).toBeNull();
  expect(
    parseTimedTranscript(
      '1\n01:99 --> 03:10\nInvalid\n\n00:20 --> 00:10\nBackwards'
    )
  ).toEqual([]);
});

it('still offers generation when neither source contains a transcript', async () => {
  mockInvoke.mockResolvedValue({});
  viewer().mount();
  await screen.findByText('Generate Transcript');
});
