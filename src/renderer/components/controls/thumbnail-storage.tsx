import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { mediaServerConfigured, isElectron } from '../../platform';
import {
  CachePolicy,
  CacheStatus,
  Maintenance,
  cacheStatus,
  updateCache,
} from './thumbnail-cache';

const purposes = {
  file: 'File previews',
  search: 'Search results',
  tag: 'Tags',
  pin: 'Pinned',
  legacy: 'Legacy',
} as const;

function size(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KiB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
}

function Usage({ stats, root }: Pick<CacheStatus, 'stats' | 'root'>) {
  return (
    <details className="storage-usage">
      <summary>
        <strong>{size(stats.bytes)}</strong> in use ·{' '}
        {size(stats.reclaimableBytes)} eligible under limits
      </summary>
      <table aria-label="Thumbnail storage by purpose">
        <thead>
          <tr>
            <th>Purpose</th>
            <th>Count</th>
            <th>Size</th>
          </tr>
        </thead>
        <tbody>
          {(Object.keys(purposes) as (keyof typeof purposes)[]).map((kind) => {
            const usage = stats.byPurpose?.[kind];
            return (
              <tr key={kind}>
                <th>{purposes[kind]}</th>
                <td>{(usage?.count ?? 0).toLocaleString()}</td>
                <td>{size(usage?.bytes ?? 0)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p>
        {stats.count.toLocaleString()} thumbnails ·{' '}
        {stats.sources.toLocaleString()} sources ·{' '}
        {stats.moments.toLocaleString()} moments ·{' '}
        {stats.shared.toLocaleString()} shared ·{' '}
        {stats.protected.toLocaleString()} protected
      </p>
      <p>
        Shared previews can appear in several rows. The total counts each file
        once.
      </p>
      <code>{root}</code>
    </details>
  );
}

const confirmations: Partial<Record<Maintenance, string>> = {
  clean:
    'Remove eligible previews under the saved limits? Originals and protected previews stay in place.',
  'clear-search':
    'Remove unprotected search previews now? They regenerate when needed.',
  rebuild:
    'Rebuild the cache index from existing files? This can take a while.',
  consolidate:
    'Copy recognized legacy previews into managed storage? The old copies stay on disk, so this uses extra space.',
};

const maintenance: [Maintenance, string, string][] = [
  ['inventory', 'Scan files', 'Find previews already on disk.'],
  ['reconcile', 'Reconcile', 'Check cache records against files on disk.'],
  ['rebuild', 'Rebuild index', 'Re-index existing previews.'],
  ['consolidate', 'Consolidate', 'Copy legacy previews into managed storage.'],
];

type NumericKey = Exclude<keyof CachePolicy, 'automatic' | 'observe'>;

function Manager({ token }: { token: string }) {
  const status = useQuery<CacheStatus, Error>(
    ['thumbnail-storage'],
    () => cacheStatus(token),
    {
      retry: false,
      cacheTime: 0,
      staleTime: 0,
      refetchInterval: (data, query) =>
        data?.busy && !query.state.error ? 1500 : false,
    }
  );
  const [edits, setEdits] = useState<Partial<CachePolicy>>({});
  const [confirm, setConfirm] = useState<Maintenance | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  if (status.error) {
    return (
      <div role="alert">
        {status.error.message}{' '}
        <button
          type="button"
          disabled={status.isFetching}
          onClick={() => status.refetch()}
        >
          Retry
        </button>
      </div>
    );
  }
  if (!status.data) return <p role="status">Checking storage…</p>;

  const { policy, stats, root, busy, message } = status.data;
  const next = { ...policy, ...edits };
  const dirty = (Object.keys(edits) as (keyof CachePolicy)[]).some(
    (k) => next[k] !== policy[k]
  );
  const locked = saving || busy;
  const edit = (value: Partial<CachePolicy>) => {
    setEdits((s) => ({ ...s, ...value }));
    setConfirm(null);
    setError('');
    setNotice('');
  };

  async function run(action: Maintenance | 'save', approved = false) {
    if (locked || (dirty && action !== 'save')) return;
    setError('');
    setNotice('');
    if (action !== 'save' && confirmations[action] && !approved) {
      setConfirm(action);
      return;
    }
    setConfirm(null);
    setSaving(true);
    try {
      const response = await updateCache(
        token,
        action === 'save' ? { action, policy: next } : { action }
      );
      if (action === 'save') {
        setEdits({});
        setNotice(response || 'Storage settings saved.');
      }
      const result = await status.refetch();
      if (action !== 'save' && !result.data?.busy && !result.data?.message) {
        setNotice(response || 'Done.');
      }
    } catch (e) {
      setError(
        e instanceof Error ? e.message : 'Could not update thumbnail storage.'
      );
    } finally {
      setSaving(false);
    }
  }

  const numberField = (key: NumericKey, label: string) => {
    const quality = key === 'webpQuality';
    const max = quality ? 100 : key.endsWith('MiB') ? 1073741824 : 365000;
    return (
      <label>
        {label}
        <input
          type="number"
          min={quality ? 1 : 0}
          max={max}
          required
          value={Number.isFinite(next[key]) ? next[key] : ''}
          onInvalid={(event) => {
            event.currentTarget.closest('details')?.setAttribute('open', '');
          }}
          onChange={(e) => edit({ [key]: e.target.valueAsNumber })}
        />
      </label>
    );
  };
  const button = (key: Maintenance, label: string) => (
    <button type="button" disabled={locked || dirty} onClick={() => run(key)}>
      {label}
    </button>
  );
  return (
    <div className="storage-options">
      <Usage stats={stats} root={root} />
      <form
        onSubmit={(event) => {
          event.preventDefault();
          run('save');
        }}
      >
        <fieldset disabled={locked}>
          <label>
            <input
              type="checkbox"
              checked={next.automatic}
              onChange={(e) => edit({ automatic: e.target.checked })}
            />
            Clean up automatically
          </label>
          <label>
            <input
              type="checkbox"
              checked={next.observe}
              onChange={(e) => edit({ observe: e.target.checked })}
            />
            Limit cleanup to search previews
          </label>
          <p>
            {next.observe &&
              'The estimate includes file previews that cleanup will skip. '}
            Tagged and pinned previews are always protected.
          </p>
          <details>
            <summary>Retention and quality</summary>
            <p>
              Age is time since last use. Set an age or size to 0 for no limit.
            </p>
            <div className="storage-fields">
              {numberField('searchHours', 'Search age (hours)')}
              {numberField('searchMiB', 'Search limit (MiB)')}
            </div>
            <p>
              {next.observe
                ? 'File limits are inactive while cleanup is limited to search.'
                : 'File preview limits'}
            </p>
            <div className="storage-fields">
              {numberField('imageDays', 'Images (days)')}
              {numberField('largeDays', 'Large previews (days)')}
              {numberField('videoDays', 'Videos (days)')}
              {numberField('maxMiB', 'Cache limit (MiB)')}
              {numberField('webpQuality', 'WebP quality (1–100)')}
            </div>
          </details>
          {dirty && (
            <div className="storage-buttons">
              <button className="storage-primary" type="submit">
                Save changes
              </button>
              <button type="button" onClick={() => setEdits({})}>
                Discard
              </button>
            </div>
          )}
        </fieldset>
      </form>
      <div className="storage-buttons">
        {button('analyze', 'Analyze')}
        {button('clean', 'Clean up')}
        {button('clear-search', 'Clear search previews')}
      </div>
      <details>
        <summary>Cache maintenance</summary>
        {maintenance.map(([key, label, help]) => (
          <div className="storage-tool" key={key}>
            {button(key, label)} <span>{help}</span>
          </div>
        ))}
      </details>
      {confirm && (
        <div className="storage-confirm">
          {confirmations[confirm]}
          <div className="storage-buttons">
            <button
              type="button"
              onClick={() => run(confirm, true)}
              disabled={locked}
            >
              Confirm
            </button>
            <button type="button" onClick={() => setConfirm(null)}>
              Cancel
            </button>
          </div>
        </div>
      )}
      {error ? (
        <p role="alert">{error}</p>
      ) : (
        <p role="status">
          {saving
            ? 'Updating…'
            : busy
            ? message || 'Working…'
            : notice || message}
        </p>
      )}
    </div>
  );
}

export default function ThumbnailStorage({ token }: { token: string | null }) {
  const [open, setOpen] = useState(false);
  const offline = isElectron && !token && mediaServerConfigured === false;
  return (
    <section className="thumbnail-storage">
      <button
        type="button"
        className="storage-toggle"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        Thumbnail storage
      </button>
      {open &&
        (offline ? (
          <p>Set up the media server below to manage thumbnail storage.</p>
        ) : token ? (
          <Manager token={token} />
        ) : (
          <p>Sign in to the media server below to manage storage.</p>
        ))}
    </section>
  );
}
