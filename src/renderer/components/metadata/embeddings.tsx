import { useContext, useEffect, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useSelector } from '@xstate/react';
import { GlobalStateContext } from '../../state';
import { useDepRequirement } from '../../onboarding/useDepRequirement';
import { fmtSize, depsApiBase } from '../../onboarding/requirements';
import { SparkleIcon } from './section-action-icons';
import VideoEmbeddings, { type VideoTrack } from './video-embeddings';
import './embeddings.css';

// The visual-embedding card in the metadata tab: shows which embedding models
// have a stored vector for this file, and lets the user generate (or delete +
// regenerate) the vector for any supported model. Face embeddings are managed
// here too, as one more row. Talks to the media server:
//   GET    /api/index/models       — supported model registry
//   GET    /api/embeddings?path=   — stored rows for this file
//   DELETE /api/embeddings?path=&model=
//   GET    /api/faces?path=        — face-scan state for this file
//   POST   /create                 — `embed --model=<id> "<path>"` /
//                                    `faces [--overwrite] "<path>"` job

type EmbeddingRow = { model: string; dim: number; created_at: number };
// Face-scan state for one file: the routed recognizer, whether it ran, when
// (scanned stays true across an overwrite rescan; scannedAt moves), and the
// stored faces.
type FacesInfo = {
  model: string;
  scanned: boolean;
  scannedAt: number;
  faces: { id: number }[];
};
type EmbedModelInfo = {
  id: string;
  display_name: string;
  dim: number;
  active: boolean;
  multimodal: boolean;
};

// How long a "Generating…" state may run before we assume the job failed and
// re-enable the button (the job's real error surfaces in the jobs toast list).
const PENDING_TIMEOUT_MS = 5 * 60 * 1000;

const authHeaders = (token?: string | null): HeadersInit =>
  token ? { Authorization: `Bearer ${token}` } : {};

async function getJSON<T>(url: string, token?: string | null): Promise<T> {
  // Timeout so a stalled server can't pin one of Chromium's six per-origin
  // sockets (every media-server fetch needs one — see stream-bus.ts).
  const res = await fetch(url, {
    headers: authHeaders(token),
    signal: AbortSignal.timeout(10_000),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

function ModelRow({
  model,
  row,
  pending,
  canRun,
  onGenerate,
}: {
  model: EmbedModelInfo;
  row?: EmbeddingRow;
  pending: boolean;
  canRun: boolean;
  onGenerate: (modelId: string, regenerate: boolean) => void;
}) {
  // Each embed model is also a downloadable dependency under the same id, so
  // offer the one-time download in place when it isn't installed yet.
  const dep = useDepRequirement(model.id);

  let action = null;
  if (pending) {
    action = (
      <button className="embed-action" disabled>
        <span className="embed-spinner" />
        <span>Generating…</span>
      </button>
    );
  } else if (dep.needsDownload) {
    action = (
      <button
        className="embed-action"
        onClick={() => {
          dep.download().catch((err) => console.error('model download:', err));
        }}
        title={`One-time model download (${fmtSize(dep.dep?.size_bytes)}); embedding runs locally`}
      >
        <SparkleIcon />
        <span>Get model ({fmtSize(dep.dep?.size_bytes)})</span>
      </button>
    );
  } else if (dep.downloading) {
    action = (
      <button className="embed-action" disabled>
        <span className="embed-spinner" />
        <span>Downloading… {dep.pct}%</span>
      </button>
    );
  } else if (canRun) {
    action = (
      <button
        className="embed-action"
        onClick={() => onGenerate(model.id, !!row)}
        title={
          row
            ? 'Delete the stored vector and re-embed this file'
            : 'Embed this file with this model'
        }
      >
        <SparkleIcon />
        <span>{row ? 'Regenerate' : 'Generate'}</span>
      </button>
    );
  }

  return (
    <div className="embed-row">
      <div className="embed-info">
        <span className="embed-name">
          {model.display_name}
          {model.active && <span className="embed-badge">active</span>}
        </span>
        <span className={`embed-status ${row ? 'stored' : ''}`}>
          {row ? `${row.dim}-dim vector stored` : 'not generated'}
        </span>
      </div>
      {action}
    </div>
  );
}

function FacesRow({
  info,
  pending,
  canRun,
  onScan,
}: {
  info: FacesInfo;
  pending: boolean;
  canRun: boolean;
  onScan: (rescan: boolean) => void;
}) {
  // Face scanning also needs the (tiny) YuNet detector; SFace is the big
  // download, so it's the one gated here — same choice as the context
  // palette's Faces chip and the People panel.
  const dep = useDepRequirement('sface');

  let action = null;
  if (pending) {
    action = (
      <button className="embed-action" disabled>
        <span className="embed-spinner" />
        <span>Scanning…</span>
      </button>
    );
  } else if (dep.needsDownload) {
    action = (
      <button
        className="embed-action"
        onClick={() => {
          dep.download().catch((err) => console.error('model download:', err));
        }}
        title={`One-time model download (${fmtSize(dep.dep?.size_bytes)}); face scanning runs locally`}
      >
        <SparkleIcon />
        <span>Get model ({fmtSize(dep.dep?.size_bytes)})</span>
      </button>
    );
  } else if (dep.downloading) {
    action = (
      <button className="embed-action" disabled>
        <span className="embed-spinner" />
        <span>Downloading… {dep.pct}%</span>
      </button>
    );
  } else if (canRun) {
    action = (
      <button
        className="embed-action"
        onClick={() => onScan(info.scanned)}
        title={
          info.scanned
            ? 'Rescan this file for faces (replaces the stored faces)'
            : 'Detect faces in this file and store their identity embeddings'
        }
      >
        <SparkleIcon />
        <span>{info.scanned ? 'Regenerate' : 'Generate'}</span>
      </button>
    );
  }

  let status = 'not scanned';
  if (info.scanned) {
    status =
      info.faces.length === 0
        ? 'scanned — no faces found'
        : `${info.faces.length} face embedding${info.faces.length === 1 ? '' : 's'} stored`;
  }

  return (
    <div className="embed-row">
      <div className="embed-info">
        <span className="embed-name">
          Faces
          <span className="embed-badge">{info.model}</span>
        </span>
        <span className={`embed-status ${info.scanned ? 'stored' : ''}`}>
          {status}
        </span>
      </div>
      {action}
    </div>
  );
}

export default function Embeddings({ path }: { path: string }) {
  const { libraryService } = useContext(GlobalStateContext);
  const authToken = useSelector(
    libraryService,
    (state) => state.context.authToken
  );
  // Generate/regenerate/delete-vector controls — whole card hidden for
  // view-only public visitors (guard below the hooks).
  const canWrite = useSelector(
    libraryService,
    (state) => state.context.canWrite
  );
  const queryClient = useQueryClient();
  // model id -> Date.now() when its embed job was created
  const [pending, setPending] = useState<Record<string, number>>({});
  // In-flight face scan: when it started, and the scannedAt it must move past
  // (overwrite rescans keep scanned=true throughout, so only the timestamp
  // advancing signals completion).
  const [facePending, setFacePending] = useState<{
    startedAt: number;
    prevScannedAt: number;
  } | null>(null);

  // enabled: canWrite — the card renders null for view-only visitors, but
  // hooks still run, and these endpoints are admin-only; don't spray
  // doomed requests.
  const modelsQuery = useQuery<{ models: EmbedModelInfo[] }, Error>(
    ['embed-models'],
    () => getJSON(`${depsApiBase}/api/index/models`, authToken),
    { staleTime: 60_000, retry: false, enabled: canWrite }
  );

  const pendingCount = Object.keys(pending).length;
  const embedsQuery = useQuery<{
    embeddings: EmbeddingRow[];
    videoTracks?: VideoTrack[];
    hasTranscript?: boolean;
  }, Error>(
    ['embeddings', path],
    () =>
      getJSON(
        `${depsApiBase}/api/embeddings?path=${encodeURIComponent(path)}`,
        authToken
      ),
    {
      retry: false,
      refetchInterval: pendingCount > 0 ? 3000 : false,
      enabled: canWrite,
    }
  );

  const facesQuery = useQuery<FacesInfo, Error>(
    ['face-scan', path],
    () =>
      getJSON(
        `${depsApiBase}/api/faces?path=${encodeURIComponent(path)}`,
        authToken
      ),
    {
      // One retry (unlike the queries above): a transient failure here hides
      // the whole faces row, so don't give up on the first blip.
      retry: 1,
      refetchInterval: facePending ? 3000 : false,
      enabled: canWrite,
    }
  );

  const rows = embedsQuery.data?.embeddings ?? [];
  const byModel = new Map(rows.map((r) => [r.model, r]));

  // A pending model whose vector (re)appeared is done; regenerate deletes the
  // old row before queueing, so presence always means the fresh vector landed.
  // Stale pendings (failed jobs) unlock after a timeout.
  useEffect(() => {
    const now = Date.now();
    const done = Object.keys(pending).filter(
      (m) => byModel.has(m) || now - pending[m] > PENDING_TIMEOUT_MS
    );
    if (done.length > 0) {
      setPending((prev) => {
        const next = { ...prev };
        for (const m of done) delete next[m];
        return next;
      });
    }
    // Intentionally keyed on the fetched data only: `pending`/`byModel` are
    // derived inside and adding them would re-run the effect on its own set.
  }, [embedsQuery.data]);

  // The face scan is done once scannedAt moves past the value captured at
  // submit (a first scan flips it from 0 too). Stale pendings unlock after
  // the same timeout as embed jobs; the 3s refetch while pending keeps this
  // effect re-running so the timeout is actually observed.
  useEffect(() => {
    if (!facePending) return;
    const info = facesQuery.data;
    const done =
      (info?.scanned && info.scannedAt !== facePending.prevScannedAt) ||
      Date.now() - facePending.startedAt > PENDING_TIMEOUT_MS;
    if (done) setFacePending(null);
    // Intentionally keyed on the fetched data only, mirroring the embed
    // effect above.
  }, [facesQuery.data]);

  // Reset in-flight state when the user moves to a different file.
  useEffect(() => {
    setPending({});
    setFacePending(null);
  }, [path]);

  const handleGenerate = async (modelId: string, regenerate: boolean) => {
    try {
      if (regenerate) {
        // The embed task skips already-embedded paths, so drop the stored
        // vector first (this also removes it from the live search index).
        const res = await fetch(
          `${depsApiBase}/api/embeddings?path=${encodeURIComponent(path)}&model=${encodeURIComponent(modelId)}`,
          { method: 'DELETE', headers: authHeaders(authToken) }
        );
        if (!res.ok) throw new Error(`delete failed (HTTP ${res.status})`);
        await queryClient.invalidateQueries({ queryKey: ['embeddings', path] });
      }
      const res = await fetch(`${depsApiBase}/create`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders(authToken) },
        body: JSON.stringify({ input: `embed --model=${modelId} "${path}"` }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setPending((prev) => ({ ...prev, [modelId]: Date.now() }));
    } catch (error) {
      console.error('Failed to create embed job:', error);
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Failed to Create Job',
          message: 'Could not communicate with job service',
        },
      });
    }
  };

  const handleFaceScan = async (rescan: boolean) => {
    try {
      // The faces item-op skips already-scanned paths; --overwrite makes it
      // replace the stored faces instead (no delete round-trip needed).
      const input = rescan ? `faces --overwrite "${path}"` : `faces "${path}"`;
      const res = await fetch(`${depsApiBase}/create`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders(authToken) },
        body: JSON.stringify({ input }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setFacePending({
        startedAt: Date.now(),
        prevScannedAt: facesQuery.data?.scannedAt ?? 0,
      });
    } catch (error) {
      console.error('Failed to create faces job:', error);
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Failed to Create Job',
          message: 'Could not communicate with job service',
        },
      });
    }
  };

  // If the media server (or its embeddings API) is unreachable — e.g. the
  // Electron app running without the local server — render no card at all
  // rather than one that can't work. The component owns its whole section so
  // nothing (not even the header) is left behind in that case.
  if (!canWrite) return null;
  if (modelsQuery.isError || embedsQuery.isError) return null;

  const models = modelsQuery.data?.models ?? [];
  // Vectors stored under models no longer in the registry (older experiments)
  // are still shown so it's clear they exist; they just can't be regenerated.
  const legacy = rows.filter((r) => !models.find((m) => m.id === r.model));

  // The faces API failing (older server) only hides the faces row, not the
  // whole card.
  const facesInfo = facesQuery.isError ? undefined : facesQuery.data;

  const videoTracks = embedsQuery.data?.videoTracks;
  if (!models.length && !legacy.length && !facesInfo && !videoTracks) return null;

  return (
    <div className="section">
      <h2>Embeddings</h2>
      <div className="Embeddings">
        {videoTracks && (
          <>
            <VideoEmbeddings
              key={path}
              path={path}
              token={authToken}
              tracks={videoTracks}
              hasTranscript={!!embedsQuery.data?.hasTranscript}
            />
            <h3 className="embed-subheading">Whole file</h3>
          </>
        )}
        {models.map((m) => (
          <ModelRow
            key={m.id}
            model={m}
            row={byModel.get(m.id)}
            pending={m.id in pending}
            canRun={!embedsQuery.isLoading}
            onGenerate={handleGenerate}
          />
        ))}
        {legacy.map((r) => (
          <div className="embed-row" key={r.model}>
            <div className="embed-info">
              <span className="embed-name">
                {r.model}
                <span className="embed-badge legacy">legacy</span>
              </span>
              <span className="embed-status stored">
                {r.dim}-dim vector stored
              </span>
            </div>
          </div>
        ))}
        {facesInfo && (
          <FacesRow
            info={facesInfo}
            pending={facePending !== null}
            canRun={!facesQuery.isLoading}
            onScan={handleFaceScan}
          />
        )}
      </div>
    </div>
  );
}
