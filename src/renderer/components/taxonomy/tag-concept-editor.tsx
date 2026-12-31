import {
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { useSelector } from '@xstate/react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { GlobalStateContext } from '../../state';
import { mediaServerBase, send } from '../../platform';
import ConceptSourcePicker from './concept-source-picker';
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
  ConceptLoader,
  pageSize,
  sampleId,
  uniqueSamples,
} from './concept-examples';
import '../transform/transform-flow.css';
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
  const log = useRef<HTMLPreElement>(null);
  const follow = useRef(true);

  // The server returns a rolling window, so new output can arrive without
  // increasing the line count. Leave the scroll position alone during review.
  useLayoutEffect(() => {
    if (log.current && follow.current)
      log.current.scrollTop = log.current.scrollHeight;
  }, [job.logs]);

  return (
    <div className="ts-body concept-report">
      <div className="ts-field-head">
        <h2 role="status">{titles[job.state || ''] || 'Training details'}</h2>
        {active && total > 0 && (
          <span>
            {done.toLocaleString()} of {total.toLocaleString()}
          </span>
        )}
      </div>
      {active && (
        <>
          <progress
            aria-label="Training progress"
            max={total || 1}
            value={total ? done : undefined}
          />
          <p>
            {job.runningJobId
              ? 'Training is in progress. New examples are queued together for the next run.'
              : 'You can close this window and follow training in Jobs.'}
          </p>
        </>
      )}
      {job.state === 'completed' && (
        <p>
          Search Everything for <strong>“{phrase}”</strong> to try the concept.
        </p>
      )}
      {job.error && <p role="alert">{job.error}</p>}
      <div className="ts-field-head">
        <span className="ts-field-label">Training log</span>
        {job.jobId && (
          <button
            type="button"
            className="ts-btn ghost"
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
      <pre
        ref={log}
        tabIndex={0}
        aria-label="Training log"
        onScroll={({ currentTarget }) => {
          follow.current =
            currentTarget.scrollHeight -
              currentTarget.clientHeight -
              currentTarget.scrollTop <
            16;
        }}
      >
        {job.logs?.join('\n') ||
          (active ? 'Waiting for output…' : 'No log available.')}
      </pre>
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
  const [matchSource, setMatchSource] = useState('');
  const [otherSource, setOtherSource] = useState('');
  const [view, setView] = useState<'browse' | 'picks' | 'added'>('browse');
  const picks = view !== 'browse';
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
  // Keep the report open when a job that was already running finishes.
  useEffect(() => {
    if (active) setStep('job');
  }, [active]);
  const report = active || step === 'job';
  const video = mode === 'video';
  const positive = step === 'matches';
  const source = positive ? matchSource : otherSource;
  const browsingExtra = positive && !!source && !picks;
  const saved = job?.selection;
  const linked = video && !!job?.baseExamples;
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
  // In "Use all", the server stores exceptions plus extra matches picked
  // outside the tag. Only exceptions invert the checkbox in the tag grid.
  const added = useMemo(() => positives.filter((s) => s.manual), [positives]);
  const excluded = useMemo(
    () => positives.filter((s) => !s.manual),
    [positives]
  );
  const exceptions =
    positive && selection.all && view !== 'added' && !browsingExtra;
  const list = !positive
    ? negatives
    : exceptions
    ? excluded
    : view === 'added' || browsingExtra
    ? added
    : positives;
  const chosen = useMemo(() => new Set(list.map(sampleId)), [list]);
  const localPage = Math.min(
    page,
    Math.max(0, Math.ceil(list.length / pageSize) - 1)
  );
  const fixedPhrase = linked || !!job?.trainedAt;
  const phrase = (fixedPhrase && saved ? saved.phrase : selection.phrase).trim();
  const temporal =
    video && (linked && saved ? saved.temporal : selection.temporal);
  const validPhrase =
    /[\p{L}\p{Nd}]/u.test(phrase) &&
    Array.from(phrase).length <= 120 &&
    !/\p{Cc}/u.test(phrase);

  // The target's first page provides the count. Reuse its query when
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
    ...candidates(positive, page, source),
    enabled: eligible && !picks && (positive || step === 'others'),
  });
  const count = selection.all
    ? Math.max(0, (matches.data?.total || 0) - excluded.length) + added.length
    : positives.length;
  const recommended = Math.min(5000, Math.max(1, count));
  const amount = drawSize ?? String(recommended);
  const validAmount =
    Number.isInteger(+amount) && +amount >= 1 && +amount <= 5000;
  const canChooseOthers = linked || count > 0;
  const canReview = linked
    ? count > 0 || negatives.length > 0
    : count > 0 && negatives.length > 0;
  const edit = (changes: Partial<ConceptSelection>) => {
    setDraft({ ...selection, ...changes });
    setIssue('');
  };
  const changeView = (selected: boolean) => {
    setView(selected ? 'picks' : 'browse');
    setPage(0);
  };
  const toggle = (sample: ConceptSample) => {
    const key = sampleId(sample);
    const other = (s: ConceptSample) => sampleId(s) !== key;
    const current = positive ? positives : negatives;
    const removing = chosen.has(key);
    const updated = removing
      ? current.filter(other)
      : [...current, positive ? sample : { ...sample, pinned: true }];
    if (positive) {
      const including = removing === exceptions;
      edit({
        positives: updated,
        negatives: including ? negatives.filter(other) : negatives,
      });
      if (view === 'added' && added.length === 1) changeView(false);
    } else {
      edit({
        negatives: updated,
        positives: removing
          ? positives
          : positives.filter((s) => (selection.all && !s.manual) || other(s)),
      });
    }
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
          sibling: otherSource || undefined,
          random: true,
          limit: +amount,
        },
        token
      );
      const pinned = negatives.filter((s) => s.manual || s.pinned);
      const taken = new Set([...added, ...pinned].map(sampleId));
      const samples = uniqueSamples(result.samples).filter(
        (s) => !taken.has(sampleId(s))
      );
      if (samples.length && samples.length < +amount)
        setDrawSize(String(samples.length));
      if (!samples.length) {
        setIssue('No new examples found. Try another tag or index more files.');
        changeView(false);
        return;
      }
      edit({ negatives: [...pinned, ...samples] });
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
    changeView(next === 'others' && (!linked || negatives.length > 0));
    if (
      !linked &&
      next === 'others' &&
      !attempted.current &&
      !negatives.length
    ) {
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
      temporal,
      positives,
      negatives,
    };
    try {
      const queued = await trainTagConcept(mode, input, token);
      client.setQueryData(statusKey, {
        ...queued,
        selection: queued.selection ?? input,
      });
      client.invalidateQueries(['trained-concepts', mode]);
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
      {!matchSource && (
        <>
          <button
            type="button"
            className="ts-btn"
            onClick={() => {
              const rejected = new Set(negatives.map(sampleId));
              edit({
                all: true,
                positives: [
                  ...added,
                  ...(selection.all
                    ? excluded.filter((s) => rejected.has(sampleId(s)))
                    : []),
                ],
              });
              changeView(false);
            }}
          >
            Use all
          </button>
          <button
            type="button"
            className="ts-btn"
            onClick={() => {
              edit({ all: false, positives: [] });
              changeView(false);
            }}
          >
            Clear selection
          </button>
        </>
      )}
      <button
        type="button"
        className="ts-btn"
        aria-pressed={view === 'picks'}
        onClick={() => changeView(view !== 'picks')}
      >
        {view === 'picks'
          ? 'Browse tag'
          : selection.all
          ? `Excluded (${excluded.length})`
          : `Selected (${positives.length})`}
      </button>
      {selection.all && added.length > 0 && (
        <button
          className="ts-btn"
          type="button"
          aria-pressed={view === 'added'}
          onClick={() => {
            setPage(0);
            setView(view === 'added' ? 'browse' : 'added');
          }}
        >
          Added ({added.length})
        </button>
      )}
    </>
  );
  const negativeActions = (
    <>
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
        className="ts-btn"
        disabled={!validAmount}
        onClick={draw}
        title="Replace random examples and keep hand-picked examples"
      >
        {negatives.length ? 'Reshuffle' : 'Draw random'}
      </button>
      <button
        type="button"
        className="ts-btn"
        aria-pressed={!picks}
        onClick={() => changeView(false)}
      >
        Browse
      </button>
      <button
        type="button"
        className="ts-btn"
        aria-pressed={picks}
        onClick={() => changeView(true)}
      >
        Selected ({negatives.length})
      </button>
      {negatives.length > 0 && (
        <button
          type="button"
          className="ts-btn"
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
    ? 'Select matching clips. Training uses four seconds around the tag or the video midpoint.'
    : 'Only indexed photos appear here. Use Index → Photo to add missing examples.';

  return (
    <section
      className="ts-panel concept-editor"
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
      <header className="ts-header">
        <div className="ts-title">
          <span className="ts-title-main">Train concept</span>
          <span className="ts-title-sub" title={label}>
            {label}
          </span>
        </div>
        {job && !report && (
          <ol className="ts-stepper" aria-label="Training steps">
            {(['matches', 'others', 'review'] as const).map((key, i) => {
              const done =
                key === 'matches'
                  ? !!count
                  : key === 'others' && canReview && !!negatives.length;
              return (
                <li
                  key={key}
                  className={`ts-step${
                    key === step ? ' current' : done ? ' done' : ''
                  }`}
                >
                  <button
                    type="button"
                    aria-current={key === step ? 'step' : undefined}
                    disabled={
                      busy ||
                      (i === 1 && !canChooseOthers) ||
                      (i === 2 && !canReview)
                    }
                    onClick={() => go(key)}
                  >
                    <span className="ts-step-n">
                      {key !== step && done ? '✓' : i + 1}
                    </span>
                    {['Matches', 'Non-matches', 'Review'][i]}
                  </button>
                </li>
              );
            })}
          </ol>
        )}
        <div className="ts-seg" role="group" aria-label="Training mode">
          {(['photo', 'video'] as const).map((m) => (
            <button
              type="button"
              className={m === mode ? 'ts-seg-opt active' : 'ts-seg-opt'}
              key={m}
              disabled={busy}
              aria-pressed={m === mode}
              onClick={() => onMode(m)}
            >
              {m === 'photo' ? 'Photo' : 'Video'}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="ts-close"
          aria-label="Back to tag"
          title="Back to tag"
          disabled={busy}
          onClick={onBack}
        >
          <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
            <path
              d="M2 2l8 8M10 2l-8 8"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
            />
          </svg>
        </button>
      </header>
      {status.error && (
        <div className="concept-error" role="alert">
          {status.error.message}{' '}
          <button
            type="button"
            className="ts-btn"
            onClick={() => status.refetch()}
          >
            Retry
          </button>
        </div>
      )}
      {!job && status.isLoading && (
        <ConceptLoader label="Loading training settings" />
      )}
      {job && report && (
        <>
          <TrainingReport
            key={job.jobId}
            job={job}
            phrase={job.selection?.phrase || phrase}
          />
          {!active && (
            <footer className="ts-footer">
              <button
                type="button"
                className="ts-btn"
                onClick={() => go('matches')}
              >
                Review examples
              </button>
              <button type="button" className="ts-btn primary" onClick={onBack}>
                Done
              </button>
            </footer>
          )}
        </>
      )}
      {job && !report && (
        <>
          <div className="ts-body concept-body">
            {linked && (
              <p className="concept-linked">
                <strong>“{phrase}”</strong> keeps its original training clips.
                Add matching clips, non-matches or both from your tags.
              </p>
            )}
            {step === 'review' ? (
              <div className="concept-review">
                <label className="ts-field">
                  <span className="ts-field-label">Search phrase</span>
                  <input
                    type="text"
                    value={fixedPhrase ? phrase : selection.phrase}
                    readOnly={fixedPhrase || busy}
                    onChange={(e) => edit({ phrase: e.target.value })}
                  />
                </label>
                {!validPhrase ? (
                  <p role="alert">
                    Use a single line of up to 120 characters with a letter or
                    number.
                  </p>
                ) : (
                  <p>
                    {fixedPhrase
                      ? 'To change the trigger phrase, use Rename in Edit Tag.'
                      : `Choose a phrase unique to this ${mode} concept on the server.`}
                  </p>
                )}
                <div className="concept-summary">
                  <span>
                    <strong>
                      {count.toLocaleString()} matching{' '}
                      {count === 1 ? noun.slice(0, -1) : noun}
                    </strong>
                    {selection.all &&
                      ` · All tagged ${noun}${
                        excluded.length ? ` except ${excluded.length}` : ''
                      }${added.length ? ` plus ${added.length} added` : ''}`}
                  </span>
                  <span>
                    <strong>
                      {negatives.length.toLocaleString()}{' '}
                      {negatives.length === 1 ? 'non-match' : 'non-matches'}
                    </strong>
                    {negatives.some((s) => s.manual)
                      ? ' including your added examples'
                      : ' from other tags'}
                  </span>
                </div>
                {video ? (
                  <>
                    <label className="ts-check">
                      <input
                        type="checkbox"
                        disabled={busy || linked}
                        checked={temporal}
                        onChange={(e) => edit({ temporal: e.target.checked })}
                      />
                      Learn motion over time
                    </label>
                    <p>
                      {linked
                        ? 'Motion settings match the original training clips.'
                        : 'Five extra windows per clip help recognize repeated motion. Training and search refinement take longer.'}
                    </p>
                  </>
                ) : (
                  <p>
                    This concept can find photos and video frames indexed with
                    the same model.
                  </p>
                )}
                <p>
                  Training saves your examples for retraining.
                  {(linked || job.trainedAt) &&
                    ' Your current model stays active until retraining succeeds.'}
                </p>
              </div>
            ) : (
              <>
                <fieldset className="concept-toolbar" disabled={busy}>
                  <ConceptSourcePicker
                    label={label}
                    category={matches.data?.category ?? ''}
                    value={source}
                    positive={positive}
                    disabled={busy}
                    onChange={(tag) => {
                      if (positive) setMatchSource(tag);
                      else setOtherSource(tag);
                      changeView(false);
                      setIssue('');
                    }}
                  />
                  {positive ? positiveActions : negativeActions}
                </fieldset>
                <p>
                  {browsingExtra
                    ? `Select ${noun} to add as matches for “${label}”. Their tags stay the same.`
                    : positive
                    ? hint
                    : `Choose ${noun} without “${label}”. Reshuffle keeps hand-picked examples.`}
                </p>
                {!positive && !validAmount && (
                  <p role="alert">
                    Draw between 1 and 5,000 examples at a time.
                  </p>
                )}
                {busy ? (
                  <ConceptLoader label="Drawing a random selection" />
                ) : !picks && browse.isLoading ? (
                  <ConceptLoader label="Loading examples" />
                ) : !picks && browse.isError ? (
                  <p role="alert">
                    {String(browse.error)}{' '}
                    <button
                      type="button"
                      className="ts-btn"
                      onClick={() => browse.refetch()}
                    >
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
          <footer className="ts-footer">
            {step !== 'matches' && (
              <button
                type="button"
                className="ts-btn"
                disabled={busy}
                onClick={() => go(step === 'review' ? 'others' : 'matches')}
              >
                Back
              </button>
            )}
            {job.jobId && (
              <button
                type="button"
                className="ts-btn ghost concept-history"
                disabled={busy}
                onClick={() => go('job')}
              >
                {titles[job.state || ''] || 'Previous job'} · View log
              </button>
            )}
            <span className="concept-count">
              {step === 'matches'
                ? `${count.toLocaleString()} selected`
                : step === 'others'
                ? `${negatives.length.toLocaleString()} selected`
                : ''}
            </span>
            {step === 'review' ? (
              <button
                type="button"
                className="ts-btn primary"
                disabled={busy || !canReview || !validPhrase}
                onClick={train}
              >
                {busy
                  ? 'Queuing…'
                  : linked || job.trainedAt
                  ? 'Retrain concept'
                  : 'Train concept'}
              </button>
            ) : (
              <button
                type="button"
                className="ts-btn primary"
                disabled={busy || (positive ? !canChooseOthers : !canReview)}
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
