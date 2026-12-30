import { useEffect, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import useJobsForPath from '../../hooks/useJobsForPath';
import {
  isActiveJobState,
  jobStatusLabel,
  pickActiveJob,
  type PathJob,
} from '../../job-status';
import { depsApiBase, fmtSize } from '../../onboarding/requirements';
import { DINO, SIGLIP, readIndexOptions, timeLabel } from '../../query/moments';
import { SparkleIcon } from './section-action-icons';

type Kind = 'frames' | 'motion' | 'transcript';
export type VideoTrack = {
  kind: Kind;
  model: string;
  supported: boolean;
  samples: number;
  dim: number;
  fps: number;
  windowMs: number;
  bytes: number;
  lastEndMs: number | null;
  complete: boolean;
  stale: boolean;
};

const labels = { frames: 'Frames', motion: 'Motion', transcript: 'Speech' };
const units = { frames: 'frame', motion: 'clip', transcript: 'cue' };
const modelName = (model: string) => {
  if (model === SIGLIP) return 'SigLIP 2';
  if (model === DINO) return 'DINOv2';
  if (!model || model.startsWith('clipstral-')) return 'Clipstral';
  return model;
};

function plannedTracks(stored: VideoTrack[]) {
  const prefs = readIndexOptions();
  const rows: Array<{ track: VideoTrack; exists: boolean }> = [];
  for (const kind of Object.keys(labels) as Kind[]) {
    const tracks = stored.filter((t) => t.kind === kind);
    for (const track of tracks) rows.push({ track, exists: true });
    if (!tracks.some((t) => t.supported))
      rows.push({
        exists: false,
        track: {
          kind,
          model: kind === 'frames' ? prefs.model : '',
          fps: prefs.fps,
          windowMs: prefs.window * 1000,
          supported: true,
          complete: false,
          stale: false,
          samples: 0,
          dim: 0,
          lastEndMs: null,
          bytes: 0,
        },
      });
  }
  return rows;
}

function trackInfo(t: VideoTrack, exists: boolean) {
  const rate =
    t.kind === 'frames'
      ? t.fps + ' fps'
      : t.kind === 'motion'
      ? t.windowMs / 1000 + 's window'
      : 'Timed transcript';
  const count =
    t.samples.toLocaleString() +
    ' ' +
    units[t.kind] +
    (t.samples === 1 ? '' : 's');
  const end =
    t.lastEndMs == null ? null : 'Last at ' + timeLabel(t.lastEndMs / 1000);
  return (
    <>
      <span className="embed-name">
        {labels[t.kind]}
        <span className="embed-track-model" title={t.model}>
          {modelName(t.model)}
        </span>
        {exists && (!t.supported || t.stale || !t.complete) && (
          <span className="embed-badge warn">
            {!t.supported ? 'Legacy' : t.stale ? 'Outdated' : 'Partial'}
          </span>
        )}
      </span>
      <span
        className={
          'embed-status' +
          (exists && !t.stale && t.samples > 0 ? ' stored' : '')
        }
      >
        {exists ? count : 'Not indexed'} · {rate}
      </span>
      {exists && t.samples > 0 && (
        <span
          className="embed-status"
          title="Last indexed timestamp, dimensions and approximate vector storage"
        >
          {[end, t.dim + 'D', fmtSize(t.bytes)].filter(Boolean).join(' · ')}
        </span>
      )}
    </>
  );
}

type Action = 'Generate' | 'Regenerate' | 'Resume' | 'Clear';

function taskInput(
  path: string,
  t: VideoTrack,
  action: Action,
  transcribe: boolean
) {
  const args = ['--mode=' + t.kind];
  if (action === 'Clear') args.push('--clear');
  else {
    if (t.kind === 'frames') args.push('--model=' + t.model, '--fps=' + t.fps);
    if (t.kind === 'motion') args.push('--window=' + t.windowMs / 1000);
    if (t.kind === 'transcript' && transcribe) args.push('--generate-missing');
    if (action === 'Regenerate') args.push('--overwrite');
  }
  const raw = JSON.stringify({ path, model: t.model });
  const encoded = btoa(
    new TextEncoder()
      .encode(raw)
      .reduce((s, b) => s + String.fromCharCode(b), '')
  );
  return {
    args,
    input: ['video-embed', ...args, '--target64=' + encoded].join(' '),
  };
}

type Props = {
  path: string;
  token?: string | null;
  tracks: VideoTrack[];
  hasTranscript: boolean;
};

export default function VideoEmbeddings({
  path,
  token,
  tracks,
  hasTranscript,
}: Props) {
  const client = useQueryClient();
  const { jobs, noteJob } = useJobsForPath(path, token, true);
  const [transcribe, setTranscribe] = useState(false);
  const [sending, setSending] = useState(false);
  const [message, setMessage] = useState('');
  const [submitted, setSubmitted] = useState<PathJob | null>(null);
  const active = pickActiveJob(jobs, ['video-embed']);
  const watching = submitted ?? active;
  const headers: HeadersInit = token
    ? { Authorization: 'Bearer ' + token }
    : {};

  // The shared stream also covers jobs started elsewhere. Poll only while
  // active so a quick clear or a dropped completion event cannot lock the row.
  const status = useQuery<PathJob & { output_files?: string[] }, Error>(
    ['video-embedding-job', watching?.id],
    async () => {
      const res = await fetch(
        depsApiBase +
          '/api/job/' +
          encodeURIComponent(watching!.id) +
          '?tail=0',
        {
          headers,
          signal: AbortSignal.timeout(5000),
        }
      );
      if (res.status === 404) return { ...watching!, state: 'cancelled' };
      if (!res.ok)
        throw new Error('Could not check the job. See Jobs for its status.');
      return { ...watching!, ...(await res.json()) };
    },
    {
      enabled: !!watching,
      retry: 1,
      refetchInterval: (job) =>
        job && !isActiveJobState(job.state) ? false : 3500,
    }
  );
  const event = jobs.find((j) => j.id === watching?.id);
  const current: (PathJob & { output_files?: string[] }) | null =
    event && !isActiveJobState(event.state)
      ? event
      : status.data ?? event ?? watching;
  const busy = !!current && isActiveJobState(current.state);
  useEffect(() => {
    if (!current || isActiveJobState(current.state)) return;
    client.invalidateQueries(['embeddings', path]);
    if (current.id === submitted?.id) {
      if (current.state === 'error')
        setMessage('Indexing failed. See Jobs for details.');
      if (current.state === 'cancelled') setMessage('Job cancelled.');
      if (
        current.state === 'completed' &&
        submitted.arguments?.includes('--mode=transcript') &&
        !submitted.arguments.includes('--clear') &&
        !current.output_files?.length
      )
        setMessage(
          'No speech embeddings added. Check for timed captions or enable transcription.'
        );
      setSubmitted(null);
    }
  }, [current?.id, current?.state, submitted?.id, path, client]);

  const run = async (t: VideoTrack, action: Action) => {
    if (sending || busy) return;
    if (
      action === 'Clear' &&
      !window.confirm(
        `Clear ${labels[t.kind].toLowerCase()} embeddings (${modelName(
          t.model
        )}) for this video? The video, transcript, tags and other embeddings will be kept.`
      )
    )
      return;
    setSending(true);
    setMessage('');
    try {
      const { args, input } = taskInput(path, t, action, transcribe);
      const res = await fetch(depsApiBase + '/create', {
        method: 'POST',
        headers: { ...headers, 'Content-Type': 'application/json' },
        body: JSON.stringify({ input }),
        signal: AbortSignal.timeout(15000),
        redirect: 'error',
      });
      if (!res.ok)
        throw new Error(
          (await res.text()).slice(0, 180) || 'Could not queue video indexing.'
        );
      const { id } = await res.json();
      if (!id) throw new Error('Job service did not return a job ID.');
      const job: PathJob = {
        command: 'video-embed',
        arguments: args,
        id,
        state: 'pending',
      };
      setSubmitted(job);
      noteJob(job);
    } catch (error) {
      setMessage(
        error instanceof Error
          ? error.message
          : 'Could not queue video indexing.'
      );
    } finally {
      setSending(false);
    }
  };

  const size = tracks.reduce((n, t) => n + t.bytes, 0);
  return (
    <div className="embed-video" role="group" aria-label="Video moments">
      <h3 className="embed-subheading">
        Video moments{size > 0 && <span>{fmtSize(size)} vectors</span>}
      </h3>
      {plannedTracks(tracks).map(({ track: t, exists }) => {
        const name = labels[t.kind] + ' · ' + modelName(t.model);
        const action = exists ? 'Regenerate' : 'Generate';
        const button = (label: Action) => (
          <button
            type="button"
            className={'embed-action' + (label === 'Clear' ? ' clear' : '')}
            aria-label={label + ' ' + name}
            disabled={sending || busy}
            onClick={() => run(t, label)}
            title={label + ' ' + name + ' embeddings for this video'}
          >
            {label !== 'Clear' && <SparkleIcon />}
            {label}
          </button>
        );
        return (
          <div
            className="embed-row video-track"
            key={t.kind + ':' + t.model}
            role="group"
            aria-label={name}
          >
            <div className="embed-info">{trackInfo(t, exists)}</div>
            <div className="embed-track-actions">
              {t.supported && button(action)}
              {exists &&
                t.supported &&
                !t.complete &&
                !t.stale &&
                button('Resume')}
              {exists && button('Clear')}
            </div>
            {t.kind === 'transcript' && t.supported && !hasTranscript && (
              <label className="embed-transcribe">
                <input
                  type="checkbox"
                  checked={transcribe}
                  disabled={sending || busy}
                  onChange={(e) => setTranscribe(e.target.checked)}
                />
                Transcribe if missing
              </label>
            )}
          </div>
        );
      })}
      {busy && current && (
        <span role="status" className="embed-job">
          <span className="embed-spinner" />
          {jobStatusLabel(
            current,
            current.arguments?.includes('--clear') ? 'Clearing' : 'Indexing'
          )}
        </span>
      )}
      {(message || status.error) && (
        <span role="alert" className="embed-job error">
          {message || status.error?.message}
        </span>
      )}
    </div>
  );
}
