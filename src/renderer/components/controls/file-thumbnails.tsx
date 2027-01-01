import { useEffect, useState } from 'react';
import {
  listThumbnails,
  mediaUrl,
  regenerateThumbnail,
  reportThumbnailAccess,
  type ThumbnailInfo,
} from '../../platform';
import {
  refreshThumbnails,
  useThumbnailRevision,
} from '../../thumbnail-revision';

// Inspect existing cache files directly. The normal grid viewers would
// generate every missing tier just by opening the palette.
export default function FileThumbnails({ path }: { path: string }) {
  const version = useThumbnailRevision(path);
  const [thumbs, setThumbs] = useState<ThumbnailInfo[]>();
  const [busy, setBusy] = useState<string>();
  const [error, setError] = useState('');
  const [failed, setFailed] = useState<string[]>([]);

  useEffect(() => {
    let current = true;
    setError('');
    setFailed([]);
    listThumbnails(path)
      .then((rows) => {
        if (!current) return;
        // The two large video tiers can point to the same 448px clip.
        setThumbs(
          rows.filter(
            (t, i) => !t.path || rows.findIndex((r) => r.path === t.path) === i
          )
        );
      })
      .catch(() => {
        if (current) setError('Could not load file thumbnails.');
      });
    return () => {
      current = false;
    };
  }, [path, version]);

  const regenerate = async (thumb: ThumbnailInfo) => {
    if (busy) return;
    setBusy(thumb.cache);
    setError('');
    try {
      await regenerateThumbnail(path, thumb.cache);
      refreshThumbnails([path]);
    } catch {
      setError('Could not generate this thumbnail.');
    } finally {
      setBusy(undefined);
    }
  };

  const video = thumbs?.some((t) => /\.mp4$/i.test(t.path));
  return (
    <section className="file-thumbnails" aria-label="File thumbnails">
      <div className="generate-label">
        File thumbnails{video && ' · midpoint'}
      </div>
      {!thumbs && !error && <span role="status">Loading…</span>}
      {thumbs?.length === 0 && <span>No cached thumbnails</span>}
      <div className="file-thumbnail-grid">
        {thumbs?.map((thumb) => {
          const tier = thumb.cache.replace('thumbnail_path_', '');
          const clip = /\.mp4$/i.test(thumb.path);
          const label = clip && tier !== '100' ? 'Preview clip' : tier + ' px';
          const src =
            thumb.exists && thumb.path ? mediaUrl(thumb.path, version) : '';
          const accessed = () => reportThumbnailAccess(path, thumb.cache);
          const fail = () => setFailed((prev) => [...prev, thumb.cache]);
          const action = thumb.exists ? 'Regenerate' : 'Generate';
          return (
            <div
              className="file-thumbnail"
              key={thumb.cache}
              title={thumb.path}
            >
              <div className="file-thumbnail-media">
                {!src ? (
                  <svg
                    width="18"
                    height="18"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    aria-hidden="true"
                  >
                    <rect x="3" y="4" width="18" height="16" rx="2" />
                    <path d="M3 16l6-6 6 6 3-3 3 3" />
                  </svg>
                ) : failed.includes(thumb.cache) ? (
                  'Unavailable'
                ) : clip ? (
                  <video
                    src={src}
                    aria-label={label}
                    muted
                    loop
                    playsInline
                    autoPlay
                    onLoadedData={accessed}
                    onError={fail}
                  />
                ) : (
                  <img src={src} alt={label} onLoad={accessed} onError={fail} />
                )}
              </div>
              <span>{label}</span>
              <small>
                {thumb.exists
                  ? Math.max(1, Math.round(thumb.size / 1024)) + ' KB'
                  : 'Not cached'}
              </small>
              <button
                type="button"
                className="merge-selection-btn"
                aria-label={action + ' ' + label + ' thumbnail'}
                disabled={!!busy}
                onClick={() => regenerate(thumb)}
              >
                {busy === thumb.cache ? 'Working…' : action}
              </button>
            </div>
          );
        })}
      </div>
      {error && <span role="alert">{error}</span>}
    </section>
  );
}
