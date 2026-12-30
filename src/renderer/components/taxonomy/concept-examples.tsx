import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import Skeleton from 'react-loading-skeleton';
import 'react-loading-skeleton/dist/skeleton.css';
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

export function ConceptLoader({ label }: { label: string }) {
  return (
    <span className="concept-loader" role="status" aria-label={label}>
      <Skeleton width={90} baseColor="#202020" highlightColor="#444" />
    </span>
  );
}

// Like the library grid, loop the muted cached previews. Only the visible
// page is mounted, even when the whole tag is selected.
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
  const video =
    mode === 'video' || sample.match?.mode === 'photo' || /\.gif$/i.test(path);
  const cache = 'thumbnail_path_600';
  const time = timeStamp === 0 ? -1 : timeStamp ?? 0;
  const searchPreview = !!sample.match;
  const revision = useThumbnailRevision(path);
  const [failed, setFailed] = useState<string>();
  const [ready, setReady] = useState<string>();
  const preview = useQuery(
    video
      ? ['media', 'preview', path, cache, time, revision, searchPreview]
      : ['media', 'preview', path, cache, revision],
    ({ signal }) =>
      searchPreview
        ? fetchMediaPreview(path, cache, time, signal, true)
        : fetchMediaPreview(path, cache, video ? time : undefined, signal),
    { staleTime: 30000, retry: 1 }
  );
  if (preview.isLoading) return <ConceptLoader label="Loading preview" />;
  if (!preview.data) return <span>Preview unavailable</span>;
  const src = mediaUrl(preview.data, revision);
  if (failed === src) return <span>Preview unavailable</span>;
  const loaded = () => {
    setReady(src);
    reportThumbnailAccess?.(path, cache, video ? time : 0, searchPreview);
  };
  return (
    <>
      {ready !== src && <ConceptLoader label="Loading preview" />}
      {mode === 'video' ||
      sample.match?.mode === 'photo' ||
      /\.mp4$/i.test(preview.data) ? (
        <video
          src={src}
          muted
          loop
          playsInline
          autoPlay
          onLoadedData={loaded}
          onError={() => setFailed(src)}
        />
      ) : (
        <img src={src} alt="" onLoad={loaded} onError={() => setFailed(src)} />
      )}
    </>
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
          const timed = mode === 'video' || !!sample.match;
          return (
            <button
              key={sampleId(sample)}
              type="button"
              className="concept-tile"
              title={sample.path}
              aria-pressed={selected}
              onClick={() => toggle(sample)}
              aria-label={timed ? `${title} at ${when}` : title}
            >
              <Preview mode={mode} sample={sample} />
              {timed && (
                <span className="example-time">
                  {sample.match?.mode === 'photo' ? 'Frame · ' : ''}
                  {when}
                </span>
              )}
              <span className="example-check" aria-hidden>
                {selected && '✓'}
              </span>
              <span className="example-label">
                {(sample.manual || !sample.positive) && (
                  <strong>{sample.tag || 'Added'}</strong>
                )}
                <span>{title}</span>
              </span>
            </button>
          );
        })}
      </div>
      {pages > 1 && (
        <nav className="concept-pages" aria-label="Example pages">
          <button
            type="button"
            className="ts-btn ghost"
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
            className="ts-btn ghost"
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
