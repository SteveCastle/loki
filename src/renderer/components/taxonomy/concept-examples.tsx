import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  fetchMediaPreview,
  mediaUrl,
  reportThumbnailAccess,
} from '../../platform';
import { useThumbnailRevision } from '../../thumbnail-revision';
import { timeLabel } from '../../query/moments';
import type { ConceptMode, ConceptSample } from '../../query/tag-concepts';

export const pageSize = 8;

export function sampleId(sample: ConceptSample) {
  return JSON.stringify([sample.path, sample.timeStamp ?? null]);
}

export function uniqueSamples(samples: ConceptSample[]) {
  return Array.from(new Map(samples.map((s) => [sampleId(s), s])).values());
}

// Reuse the library's preview cache, but only mount the current page. Video
// playback is user-initiated so reviewing a page doesn't start eight players.
function Preview({
  mode,
  sample,
}: {
  mode: ConceptMode;
  sample: ConceptSample;
}) {
  const { path, timeStamp } = sample;
  // Photo training includes GIFs. The thumbnail service renders animated
  // GIFs as MP4, just as it does for video list thumbnails.
  const video = mode === 'video' || /\.gif$/i.test(path);
  const cache = 'thumbnail_path_600';
  const time = timeStamp === 0 ? -1 : timeStamp ?? 0;
  const revision = useThumbnailRevision(path);
  const [failed, setFailed] = useState(false);
  const preview = useQuery(
    video
      ? ['media', 'preview', path, cache, time, revision, false]
      : ['media', 'preview', path, cache, revision],
    ({ signal }) =>
      fetchMediaPreview(path, cache, video ? time : undefined, signal),
    { staleTime: 30000, retry: 1 }
  );
  if (preview.isLoading) return <span>Loading…</span>;
  if (failed || !preview.data) return <span>Preview unavailable</span>;
  const src = mediaUrl(preview.data, revision);
  const loaded = () =>
    reportThumbnailAccess?.(path, cache, video ? time : 0, false);
  return mode === 'video' || /\.mp4$/i.test(preview.data) ? (
    <video
      src={src}
      muted
      loop
      playsInline
      controls
      preload="metadata"
      onLoadedData={loaded}
      onError={() => setFailed(true)}
    />
  ) : (
    <img src={src} alt="" onLoad={loaded} onError={() => setFailed(true)} />
  );
}

type Props = {
  mode: ConceptMode;
  samples: ConceptSample[];
  total: number;
  page: number;
  setPage: (page: number) => void;
  checked: (sample: ConceptSample) => boolean;
  toggle: (sample: ConceptSample) => void;
};

export default function ConceptExamples({
  mode,
  samples,
  total,
  page,
  setPage,
  checked,
  toggle,
}: Props) {
  const pages = Math.ceil(total / pageSize);
  return (
    <>
      <div className="concept-examples">
        {samples.map((sample) => {
          const title = sample.path.split(/[\\/]/).pop() || sample.path;
          const when =
            sample.timeStamp == null ? 'Midpoint' : timeLabel(sample.timeStamp);
          const selected = checked(sample);
          return (
            <div
              key={sampleId(sample)}
              className={selected ? 'example selected' : 'example'}
            >
              <div className="example-preview">
                <Preview mode={mode} sample={sample} />
                {mode === 'video' && (
                  <span className="example-time">{when}</span>
                )}
              </div>
              <button
                type="button"
                className="example-toggle"
                title={sample.path}
                aria-pressed={selected}
                onClick={() => toggle(sample)}
                aria-label={mode === 'video' ? `${title} at ${when}` : title}
              >
                <span className="example-check" aria-hidden>
                  {selected ? '✓' : '+'}
                </span>
                <span className="example-label">
                  <span>{title}</span>
                  {!sample.positive && <small>{sample.tag}</small>}
                </span>
              </button>
            </div>
          );
        })}
      </div>
      {pages > 1 && (
        <nav className="concept-pages" aria-label="Example pages">
          <button
            type="button"
            disabled={!page}
            onClick={() => setPage(page - 1)}
          >
            Previous
          </button>
          <span>
            {page * pageSize + 1}–{Math.min((page + 1) * pageSize, total)} of{' '}
            {total.toLocaleString()}
          </span>
          <button
            type="button"
            disabled={page + 1 >= pages}
            onClick={() => setPage(page + 1)}
          >
            Next page
          </button>
        </nav>
      )}
    </>
  );
}
