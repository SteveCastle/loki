import path from 'path';
import type { IpcMainInvokeEvent } from 'electron';
import type { Database } from '../main/database';
import { loadFileMetaData } from '../main/metadata';

jest.mock('electron-is-dev', () => true);

it.each(['s3://bucket/video.mp4', path.resolve('missing-test-file.mp4')])(
  'reads library captions without access to %s',
  async (file) => {
    const get = jest.fn().mockResolvedValue({ transcript: 'saved captions' });
    const load = loadFileMetaData({ get } as unknown as Database);
    const result = await load({} as IpcMainInvokeEvent, [file]);
    expect(get).toHaveBeenCalledWith(expect.any(String), [file]);
    expect(result.transcript).toBe('saved captions');
  }
);
