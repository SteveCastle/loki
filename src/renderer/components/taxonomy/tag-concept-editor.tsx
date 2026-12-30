import { useContext, useEffect, useMemo, useRef, useState } from 'react';
import { useSelector } from '@xstate/react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { GlobalStateContext } from '../../state';
import { mediaServerBase, send } from '../../platform';
import {
  ConceptMode,
  ConceptSample,
  ConceptSelection,
  TagConcept,
  getTagConcept,
  listConceptCandidates,
  trainTagConcept,
} from '../../query/tag-concepts';
import ConceptExamples, {
  pageSize,
  sampleId,
  uniqueSamples,
} from './concept-examples';
import './tag-concept-editor.css';

type Props = {
  label: string;
  mode: ConceptMode;
  onMode: (mode: ConceptMode) => void;
  draft?: ConceptSelection;
  setDraft: (draft?: ConceptSelection) => void;
  onBack: () => void;
};

type Step = 'matches' | 'others' | 'review' | 'job';
const titles: Record<string, string> = {
  pending: 'Training queued',
  in_progress: 'Training in progress',
  paused: 'Training paused',
  completed: 'Training complete',
  error: 'Training failed',
  cancelled: 'Training cancelled',
};

function running(job?: TagConcept) {
  return ['pending', 'in_progress', 'paused'].includes(job?.state || '');
}

function TrainingReport({ job, phrase }: { job: TagConcept; phrase: string }) {
  const total = job.total || 0;
  const done = job.done || 0;
  const active = running(job);
  return (
    <div className="concept-report">
      <h2 role="status">{titles[job.state || ''] || 'Training details'}</h2>
      {active && (
        <>
          <progress max={total || 1} value={total ? done : undefined} />
          <p>
            {total > 0 && `${done} of ${total} · `}You can leave this window and
            follow the job in Jobs.
          </p>
        </>
      )}
      {job.state === 'completed' && (
        <p>
          Search Everything for <strong>“{phrase}”</strong> to try the trained
          concept.
        </p>
      )}
      {job.error && <p role="alert">{job.error}</p>}
      {job.logs?.length ? (
        <pre aria-label="Training log">{job.logs.join('\n')}</pre>
      ) : null}
      {job.jobId && (
        <button
          type="button"
          onClick={() =>
            send('open-external', [
              `${mediaServerBase}/job/${encodeURIComponent(job.jobId!)}`,
            ])
          }
        >
          Open job details ↗
        </button>
      )}
    </div>
  );
}

export default function TagConceptEditor({
  label,
  mode,
  onMode,
  draft,
  setDraft,
  onBack,
}: Props) {
  const { libraryService } = useContext(GlobalStateContext);
  const token = useSelector(libraryService, (s) => s.context.authToken);
  const client = useQueryClient();
  const [step, setStep] = useState<Step>('matches');
  const [page, setPage] = useState(0);
  const [sibling, setSibling] = useState('');
  const [picks, setPicks] = useState(false);
  const [drawSize, setDrawSize] = useState<string>();
  const attempted = useRef(false);
  const [busy, setBusy] = useState(false);
  const [issue, setIssue] = useState('');
  const dialog = useRef<HTMLElement>(null);
  useEffect(() => {
    dialog.current?.focus();
  }, []);

  const statusKey = ['tag-concept', mode, label];
  const status = useQuery<TagConcept, Error>(
    statusKey,
    () => getTagConcept(mode, label, token),
    {
      cacheTime: 0,
      retry: false,
      refetchInterval: (data, query) =>
        running(data) && !query.state.error ? 1800 : false,
    }
  );
  const job = status.data;
  const active = running(job);
  const report = active || step === 'job';
  const video = mode === 'video';
  const positive = step === 'matches';
  const saved = job?.selection;
  const selection: ConceptSelection = draft ??
    saved ?? {
      label,
      phrase: label,
      temporal: video,
      all: true,
      positives: [],
      negatives: [],
    };
  const positives = selection.positives ?? [];
  const negatives = selection.negatives ?? [];
  const list = positive ? positives : negatives;
  const chosen = useMemo(() => new Set(list.map(sampleId)), [list]);
  const exceptions = positive && selection.all;
  const localPage = Math.min(
    page,
    Math.max(0, Math.ceil(list.length / pageSize) - 1)
  );
  const phrase = selection.phrase.trim();
  const validPhrase =
    /[\p{L}\p{Nd}]/u.test(phrase) &&
    Array.from(phrase).length <= 120 &&
    !/\p{Cc}/u.test(phrase);

  // The first page is also our count and sibling list. Reuse its query when
  // browsing page one. "All" is a server-side set, even for very large tags.
  const candidates = (matches: boolean, index = 0, from = '') => ({
    queryKey: ['concept-examples', mode, label, matches, index, from],
    queryFn: ({ signal }: { signal?: AbortSignal }) =>
      listConceptCandidates(
        mode,
        label,
        matches,
        {
          signal,
          limit: pageSize,
          offset: index * pageSize,
          sibling: from || undefined,
        },
        token
      ),
    staleTime: 30000,
    cacheTime: 30000,
    retry: false,
  });
  const eligible = !!job && !report;
  const matches = useQuery({ ...candidates(true), enabled: eligible });
  const browse = useQuery({
    ...candidates(positive, page, positive ? '' : sibling),
    enabled: eligible && !picks && (positive || step === 'others'),
  });
  const count = selection.all
    ? Math.max(0, (matches.data?.total || 0) - positives.length)
    : positives.length;
  const recommended = Math.min(5000, Math.max(1, count));
  const amount = drawSize ?? String(recommended);
  const validAmount =
    Number.isInteger(+amount) && +amount >= 1 && +amount <= 5000;
  const canReview = count > 0 && negatives.length > 0;
  const edit = (changes: Partial<ConceptSelection>) => {
    setDraft({ ...selection, ...changes });
    setIssue('');
  };
  const changeView = (selected: boolean) => {
    setPicks(selected);
    setPage(0);
  };
  const toggle = (sample: ConceptSample) => {
    const key = sampleId(sample);
    const updated = chosen.has(key)
      ? list.filter((s) => sampleId(s) !== key)
      : [...list, sample];
    edit(positive ? { positives: updated } : { negatives: updated });
  };

  async function draw() {
    if (busy || !validAmount) return;
    setBusy(true);
    setIssue('');
    try {
      const result = await listConceptCandidates(
        mode,
        label,
        false,
        {
          sibling: sibling || undefined,
          random: true,
          limit: +amount,
        },
        token
      );
      const samples = uniqueSamples(result.samples);
      if (samples.length && samples.length < +amount)
        setDrawSize(String(samples.length));
      if (!samples.length) {
        setIssue(
          'No eligible examples found. Try another tag or index more files.'
        );
        changeView(false);
        return;
      }
      edit({ negatives: samples });
      changeView(true);
    } catch (e) {
      setIssue(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(false);
    }
  }

  function go(next: Step) {
    if (busy) return;
    setIssue('');
    setStep(next);
    changeView(next === 'others');
    if (next === 'others' && !attempted.current && !negatives.length) {
      attempted.current = true;
      draw();
    }
  }

  async function train() {
    if (busy || !canReview || !validPhrase || active) return;
    setBusy(true);
    setIssue('');
    const input = {
      ...selection,
      label,
      phrase,
      temporal: video && selection.temporal,
      positives,
      negatives,
    };
    try {
      const queued = await trainTagConcept(mode, input, token);
      client.setQueryData(statusKey, {
        ...queued,
        selection: queued.selection ?? input,
      });
      setDraft(undefined);
      setStep('job');
    } catch (e) {
      setIssue(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const positiveActions = (
    <>
      <button
        type="button"
        onClick={() => {
          edit({ all: true, positives: [] });
          changeView(false);
        }}
      >
        Use all
      </button>
      <button
        type="button"
        onClick={() => {
          edit({ all: false, positives: [] });
          changeView(false);
        }}
      >
        Clear selection
      </button>
      <button
        type="button"
        aria-pressed={picks}
        onClick={() => changeView(!picks)}
      >
        {picks
          ? 'Browse tag'
          : `${exceptions ? 'Excluded' : 'Selected'} (${list.length})`}
      </button>
    </>
  );
  const negativeActions = (
    <>
      <select
        aria-label="Source tag"
        value={sibling}
        onChange={(e) => {
          setSibling(e.target.value);
          changeView(false);
          setIssue('');
        }}
      >
        <option value="">All other tags</option>
        {matches.data?.tags.map((tag) => (
          <option key={tag} value={tag}>
            {tag}
          </option>
        ))}
      </select>
      <input
        type="number"
        aria-label="Random sample size"
        min={1}
        max={5000}
        value={amount}
        onChange={(e) => setDrawSize(e.target.value)}
      />
      <button
        type="button"
        disabled={!validAmount}
        onClick={draw}
        title="Replace selected non-matches with a random sample from this source"
      >
        {negatives.length ? 'Reshuffle' : 'Draw random'}
      </button>
      <button
        type="button"
        aria-pressed={!picks}
        onClick={() => changeView(false)}
      >
        Browse
      </button>
      <button
        type="button"
        aria-pressed={picks}
        onClick={() => changeView(true)}
      >
        Selected ({negatives.length})
      </button>
      {negatives.length > 0 && (
        <button
          type="button"
          onClick={() => {
            edit({ negatives: [] });
            changeView(false);
          }}
        >
          Clear
        </button>
      )}
    </>
  );

  const total = picks ? list.length : browse.data?.total ?? 0;
  const samples = picks
    ? list.slice(localPage * pageSize, (localPage + 1) * pageSize)
    : browse.data?.samples ?? [];
  const noun = video ? 'clips' : 'photos';
  const hint = video
    ? 'Each clip shows four seconds around the timestamp or the midpoint of an unmarked video.'
    : 'Only indexed photos are available. Use Index → Photo for missing examples.';

  return (
    <section
      ref={dialog}
      tabIndex={-1}
      role="dialog"
      aria-modal
      aria-label="Train concept"
      onKeyDown={(e) => {
        e.stopPropagation();
        if (e.key === 'Escape' && !busy) onBack();
      }}
      onKeyUp={(e) => e.stopPropagation()}
    >
      <header className="concept-header">
        <div>
          <div className="input-modal-title">Train concept</div>
          <h2 title={label}>{label}</h2>
        </div>
        <div className="concept-mode" aria-label="Training mode">
          {(['photo', 'video'] as const).map((m) => (
            <button
              type="button"
              key={m}
              disabled={busy}
              aria-pressed={m === mode}
              onClick={() => onMode(m)}
            >
              {m === 'photo' ? 'Photo' : 'Video'}
            </button>
          ))}
        </div>
        <button type="button" disabled={busy} onClick={onBack}>
          Back to tag
        </button>
      </header>

      {status.error && (
        <div role="alert">
          {status.error.message}{' '}
          <button type="button" onClick={() => status.refetch()}>
            Retry
          </button>
        </div>
      )}
      {!job && status.isLoading && (
        <p role="status">Loading training settings…</p>
      )}
      {job && report && (
        <>
          <TrainingReport job={job} phrase={phrase} />
          {!active && (
            <footer>
              <button type="button" onClick={() => go('matches')}>
                Review examples
              </button>
              <button
                type="button"
                className="concept-primary"
                onClick={onBack}
              >
                Done
              </button>
            </footer>
          )}
        </>
      )}
      {job && !report && (
        <>
          <nav className="concept-steps" aria-label="Training steps">
            {(['matches', 'others', 'review'] as const).map((key, i) => (
              <button
                type="button"
                key={key}
                aria-current={key === step ? 'step' : undefined}
                disabled={
                  busy || (i === 1 && !count) || (i === 2 && !canReview)
                }
                onClick={() => go(key)}
              >
                {i + 1}. {['Matches', 'Non-matches', 'Review'][i]}
                {i < 2 && (
                  <span>
                    {i === 0
                      ? count.toLocaleString()
                      : negatives.length.toLocaleString()}
                  </span>
                )}
              </button>
            ))}
          </nav>
          <div className="concept-body">
            {job.jobId && (
              <button
                type="button"
                className="concept-history"
                onClick={() => go('job')}
              >
                {titles[job.state || ''] || 'Previous job'} · View log
              </button>
            )}
            {step === 'review' ? (
              <>
                <h2>How will you search?</h2>
                <p>
                  Choose a phrase unique to this {mode} concept on the server.
                </p>
                <label className="concept-phrase">
                  Search phrase
                  <input
                    type="text"
                    value={selection.phrase}
                    readOnly={!!job.trainedAt || busy}
                    onChange={(e) => edit({ phrase: e.target.value })}
                  />
                </label>
                {!validPhrase && (
                  <p role="alert">
                    Use a single line of up to 120 characters with a letter or
                    number.
                  </p>
                )}
                {job.trainedAt && (
                  <p>The published phrase stays fixed when you retrain.</p>
                )}
                <p>
                  <strong>
                    {count.toLocaleString()} matching{' '}
                    {count === 1 ? noun.slice(0, -1) : noun}
                  </strong>
                  {selection.all &&
                    ` · All tagged ${noun}${
                      positives.length ? ` except ${positives.length}` : ''
                    }`}
                  <br />
                  <strong>
                    {negatives.length.toLocaleString()}{' '}
                    {negatives.length === 1 ? 'non-match' : 'non-matches'}
                  </strong>{' '}
                  from other tags
                </p>
                {video && (
                  <label className="concept-temporal">
                    <input
                      type="checkbox"
                      disabled={busy}
                      checked={selection.temporal}
                      onChange={(e) => edit({ temporal: e.target.checked })}
                    />
                    Learn motion over time
                    <small>
                      Uses five extra windows per clip to recognize repeated
                      motion. Training and search refinement take longer.
                    </small>
                  </label>
                )}
                <p>
                  Training saves these examples for manual retraining.{' '}
                  {job.trainedAt
                    ? 'The current model stays in use until retraining succeeds.'
                    : 'A phrase already used by another ' +
                      mode +
                      ' concept cannot be reused.'}
                </p>
              </>
            ) : (
              <>
                <h2>
                  {positive ? `Choose matching ${noun}` : 'Choose non-matches'}
                </h2>
                <p>
                  {positive
                    ? `Keep only examples that show “${label}”. ${hint}`
                    : `Pick ${noun} without “${label}” from other tags in ${
                        matches.data?.category || 'this category'
                      }. Reshuffle replaces the selection.`}
                </p>
                <fieldset className="concept-toolbar" disabled={busy}>
                  {positive ? positiveActions : negativeActions}
                </fieldset>
                {!positive && !validAmount && (
                  <p role="alert">
                    Draw between 1 and 5,000 examples at a time.
                  </p>
                )}
                {busy ? (
                  <p role="status">Drawing a random selection…</p>
                ) : !picks && browse.isLoading ? (
                  <p role="status">Loading examples…</p>
                ) : !picks && browse.isError ? (
                  <p role="alert">
                    {String(browse.error)}{' '}
                    <button type="button" onClick={() => browse.refetch()}>
                      Retry
                    </button>
                  </p>
                ) : !samples.length ? (
                  <p className="concept-empty">
                    {picks
                      ? 'No examples in this selection.'
                      : positive
                      ? `No eligible ${noun} with this tag.`
                      : `No eligible ${noun} in these other tags.`}
                  </p>
                ) : (
                  <ConceptExamples
                    mode={mode}
                    samples={samples}
                    total={total}
                    page={picks ? localPage : page}
                    setPage={setPage}
                    checked={(s) => chosen.has(sampleId(s)) !== exceptions}
                    toggle={toggle}
                  />
                )}
              </>
            )}
            {issue && <p role="alert">{issue}</p>}
          </div>
          <footer>
            {step !== 'matches' && (
              <button
                type="button"
                disabled={busy}
                onClick={() => go(step === 'review' ? 'others' : 'matches')}
              >
                Back
              </button>
            )}
            <span>
              {step === 'matches'
                ? `${count.toLocaleString()} selected`
                : step === 'others'
                ? `${negatives.length.toLocaleString()} selected`
                : ''}
            </span>
            {step === 'review' ? (
              <button
                type="button"
                className="concept-primary"
                disabled={busy || !canReview || !validPhrase}
                onClick={train}
              >
                {busy
                  ? 'Queuing…'
                  : job.trainedAt
                  ? 'Retrain concept'
                  : 'Train concept'}
              </button>
            ) : (
              <button
                type="button"
                className="concept-primary"
                disabled={busy || !count || (!positive && !canReview)}
                onClick={() => go(positive ? 'others' : 'review')}
              >
                {positive ? 'Choose non-matches' : 'Review training'} →
              </button>
            )}
          </footer>
        </>
      )}
    </section>
  );
}
