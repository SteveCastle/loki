/** @jest-environment node */
import { execFileSync, execSync } from 'child_process';

jest.mock('child_process', () => ({
  execFileSync: jest.fn(),
  execSync: jest.fn(),
}));

const run = execFileSync as jest.Mock;
let writeFilePaths: typeof import('../main/clipboard').writeFilePaths;

beforeAll(async () => {
  // clipboard.ts captures process.platform at import time.
  const original = Object.getOwnPropertyDescriptor(process, 'platform')!;
  try {
    Object.defineProperty(process, 'platform', { value: 'win32' });
    ({ writeFilePaths } = await import('../main/clipboard'));
  } finally {
    Object.defineProperty(process, 'platform', original);
  }
});

afterEach(() => {
  jest.restoreAllMocks();
  jest.clearAllMocks();
});

it('copies every path in one Explorer file-drop list using UTF-8 stdin', () => {
  const paths = [
    "C:\\thumbs\\L'été & $(echo test) %TEMP% 🦋.jpg",
    '\\\\server\\share\\雪 (1).jpg',
    ...Array.from({ length: 5000 }, (_, i) => `C:\\thumbs\\frame-${i}.jpg`),
  ];
  writeFilePaths(paths);
  expect(run).toHaveBeenCalledTimes(1);
  expect(execSync).not.toHaveBeenCalled();
  const [program, args, options] = run.mock.calls[0];
  expect(program).toBe('powershell.exe');
  expect(args).toContain('-STA');
  expect(args).toContain('-NonInteractive');
  expect(args.join(' ')).not.toContain('thumbs');
  expect(args.join(' ')).toContain('OpenStandardInput');
  expect(args.join(' ')).toContain('::UTF8');
  expect(args.join(' ')).toContain('::SetFileDropList');
  expect(options).toMatchObject({ shell: false, windowsHide: true });
  expect(options.input.length).toBeGreaterThan(32767);
  expect(options.input.toString('utf8').split('\0')).toEqual(paths);
});

it('normalizes single paths without changing the PowerShell script', () => {
  writeFilePaths(['D:/folder/../movie.jpg']);
  writeFilePaths(['C:/abc.jpg', 'C:/def.jpg']);
  expect(run.mock.calls[0][2].input.toString('utf8')).toBe('D:\\movie.jpg');
  expect(run.mock.calls[0][1]).toEqual(run.mock.calls[1][1]);
});

it('ignores an empty selection and rejects embedded separators', () => {
  writeFilePaths([]);
  expect(() => writeFilePaths(['a\0b'])).toThrow('Invalid file path');
  expect(run).not.toHaveBeenCalled();
});

it('propagates clipboard errors to the caller', () => {
  jest.spyOn(console, 'error').mockImplementation(() => {});
  run.mockImplementationOnce(() => {
    throw new Error('Clipboard busy');
  });
  expect(() => writeFilePaths(['C:/thumbnail.jpg'])).toThrow('Clipboard busy');
});
