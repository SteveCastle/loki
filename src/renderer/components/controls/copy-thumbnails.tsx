import { useState } from 'react';
import { FileTypes, getFileType } from '../../../file-types';
import { previewSource } from '../../context-selection';
import { fetchMediaPreview, invoke } from '../../platform';

type Notify = (event: {
  type: 'ADD_TOAST';
  data: { type: 'success' | 'error' | 'info'; title: string; message: string };
}) => void;

// Limit outstanding IPC requests. The preview queue reuses existing MP4s
// and only needs to run FFmpeg for uncached moments.
export async function copyVideoThumbnails(
  keys: string[],
  progress: (done: number) => void
) {
  let next = 0;
  let done = 0;
  const paths = new Array<string>(keys.length);
  async function work() {
    while (next < keys.length) {
      const i = next++;
      const { path, timeStamp, searchPreview } = previewSource(keys[i]);
      try {
        const file = await fetchMediaPreview(
          path,
          'thumbnail_path_600',
          timeStamp === 0 ? -1 : timeStamp,
          undefined,
          searchPreview
        );
        if (file && /\.mp4$/i.test(file) && file !== path) paths[i] = file;
      } catch {
        // Other previews may still be usable if this file is offline.
      }
      done += 1;
      if (done % 10 === 0 || done === keys.length) progress(done);
    }
  }
  await Promise.all(Array.from({ length: Math.min(4, keys.length) }, work));
  const ready = Array.from(new Set(paths.filter(Boolean)));
  if (!ready.length) throw new Error('No video previews were available.');
  await invoke('copy-file-into-clipboard', ready);
  return ready.length;
}

export default function CopyThumbnails({
  selection,
  notify,
  close,
}: {
  selection: string[];
  notify: Notify;
  close: () => void;
}) {
  const [done, setDone] = useState<number | null>(null);
  const videos = selection.filter(
    (key) => getFileType(previewSource(key).path, true) === FileTypes.Video
  );
  if (!videos.length) return null;
  const copy = async () => {
    setDone(0);
    try {
      const n = await copyVideoThumbnails(videos, setDone);
      const skipped = videos.length - n;
      notify({
        type: 'ADD_TOAST',
        data: {
          type: skipped ? 'info' : 'success',
          title: `Copied ${n} video thumbnail${n === 1 ? '' : 's'}`,
          message: `${
            skipped ? `${skipped} unavailable. ` : ''
          }Paste the MP4 files into a folder.`,
        },
      });
      close();
    } catch (err) {
      notify({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Could not copy thumbnails',
          message:
            err instanceof Error ? err.message : 'Clipboard unavailable.',
        },
      });
    } finally {
      setDone(null);
    }
  };
  return (
    <button
      type="button"
      className="merge-selection-btn"
      title="Copy the selected video previews as MP4 files for pasting into a folder"
      onClick={copy}
      disabled={done != null}
    >
      {done == null
        ? `Copy thumbnails (${videos.length})`
        : `Copying ${done} / ${videos.length}…`}
    </button>
  );
}
