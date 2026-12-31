import { useContext, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { GlobalStateContext } from '../../state';
import { isMomentSource, SIGLIP, timeLabel } from '../../query/moments';
import { followConceptJob } from '../../query/concept-refresh';
import {
  addConceptExamples,
  listTrainedConcepts,
  type ConceptMode,
  type FeedbackSource,
  type TrainedConcept,
} from '../../query/tag-concepts';
import { isIndexableImage, isIndexableVideo } from './context-query';
import './concept-actions.css';

type Props = {
  authToken?: string | null;
  samples: FeedbackSource[];
  onClose: () => void;
};

function suggestedConcept(concepts: TrainedConcept[], terms: string[]) {
  if (concepts.length === 1) return concepts[0];
  // Match the server's conceptWords boundaries, including punctuation in
  // natural language. Leave ambiguous searches for the user to disambiguate.
  const words = (text: string) =>
    text
      .toLowerCase()
      .replace(/[^\p{L}\p{Nd}\p{M}]+/gu, ' ')
      .trim();
  const queries = terms.map((term) => ' ' + words(term) + ' ');
  const matched = concepts.filter(({ phrase }) =>
    queries.some((term) => term.includes(' ' + words(phrase) + ' '))
  );
  return matched.length === 1 ? matched[0] : undefined;
}

export default function ConceptActions({ authToken, samples, onClose }: Props) {
  const { libraryService } = useContext(GlobalStateContext);
  const client = useQueryClient();
  const [chosenMode, setMode] = useState<ConceptMode>();
  const [choice, setChoice] = useState<string>();
  const [pending, setPending] = useState<boolean>();
  const [error, setError] = useState('');
  const photos = samples.filter(
    (s) =>
      isIndexableImage(s.path) ||
      (s.conceptMatch?.mode === 'photo' && s.conceptMatch.model === SIGLIP)
  );
  const videos = samples.filter((s) => isIndexableVideo(s.path));
  const mixed = photos.length > 0 && videos.length > 0;
  const sourceMode = samples.find((s) => s.momentConcept && s.conceptMatch)
    ?.conceptMatch?.mode;
  const mode = mixed
    ? chosenMode ?? sourceMode ?? 'video'
    : videos.length
    ? 'video'
    : 'photo';
  const targets = mode === 'video' ? videos : photos;
  const key = ['trained-concepts', mode];
  const list = useQuery(
    key,
    ({ signal }) => listTrainedConcepts(mode, authToken, signal),
    {
      enabled: !!authToken && !!targets.length,
      retry: false,
      cacheTime: 0,
      refetchInterval: (data) => (data?.some((c) => c.busy) ? 5000 : false),
    }
  );
  if (!authToken || !targets.length) return null;
  const concepts = list.data ?? [];
  const terms = libraryService
    .getSnapshot()
    .context.query.predicates.filter(isMomentSource)
    .flatMap((p) => [
      p.type === 'visual' ? p.value : '',
      p.text ?? '',
      ...(p.nodes ?? []).filter((n) => n.kind === 'text').map((n) => n.value),
    ])
    .filter(Boolean);
  const origins = new Set(
    targets
      .map((s) =>
        s.conceptMatch && s.conceptMatch.mode !== mode
          ? undefined
          : s.momentConcept
      )
      .filter(Boolean)
  );
  const selected =
    choice !== undefined
      ? concepts.find((c) => c.label === choice)
      : origins.size === 1
      ? concepts.find((c) => origins.has(c.phrase))
      : origins.size
      ? undefined
      : suggestedConcept(concepts, terms);
  const busy = pending !== undefined;
  const video = mode === 'video';
  const match = targets[0].conceptMatch;
  const description =
    targets.length === 1
      ? match?.mode === mode
        ? video
          ? `Clip ${timeLabel(match.startMs / 1000)}–${timeLabel(
              match.endMs / 1000
            )}`
          : 'Frame at ' + timeLabel(match.startMs / 1000)
        : video
        ? targets[0].timeStamp == null
          ? 'Video midpoint'
          : 'Clip at ' + timeLabel(targets[0].timeStamp)
        : '1 photo'
      : targets.length.toLocaleString() +
        (video
          ? ' clips'
          : targets.some((t) => t.conceptMatch)
          ? ' visual examples'
          : ' photos');

  const add = async (positive: boolean) => {
    if (!selected || busy) return;
    const { query, contextPalette } = libraryService.getSnapshot().context;
    setPending(positive);
    setError('');
    try {
      const result = await addConceptExamples(
        mode,
        selected.label,
        positive,
        targets,
        authToken
      );
      const sameSearch = () => {
        const state = libraryService.getSnapshot();
        return (
          state.context.query === query &&
          state.context.authToken === authToken &&
          state.matches({ library: 'loadedFromDB' })
        );
      };
      const refresh =
        !!result.jobId && query.predicates.some(isMomentSource) && sameSearch();
      if (result.jobId && refresh) {
        followConceptJob(
          result.jobId,
          authToken,
          sameSearch,
          () => libraryService.send({ type: 'APPLY_QUERY_STATE', data: query }),
          query
        );
      }
      client.invalidateQueries(key);
      client.invalidateQueries(['tag-concept', mode, selected.label]);
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'success',
          title: result.batched
            ? `Queued feedback for “${selected.phrase}”`
            : `Retraining “${selected.phrase}”`,
          message: `${description} added as ${
            positive ? 'positive' : 'negative'
          }.${
            refresh
              ? ' Results will refresh when training succeeds.'
              : ' Follow progress in Jobs.'
          }`,
        },
      });
      if (
        libraryService.getSnapshot().context.contextPalette === contextPalette
      )
        onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPending(undefined);
    }
  };

  return (
    <section className="concept-actions" aria-label="Add concept examples">
      <div className="generate-mode-row">
        <span className="action-group-title">Train concept</span>
        {mixed ? (
          <div className="mode-toggle">
            {(['photo', 'video'] as const).map((m) => (
              <button
                type="button"
                key={m}
                disabled={busy}
                className={'mode-opt' + (mode === m ? ' active' : '')}
                aria-pressed={mode === m}
                onClick={() => {
                  setMode(m);
                  setChoice(undefined);
                  setError('');
                }}
              >
                {m === 'photo' ? 'Photo' : 'Video'}
              </button>
            ))}
          </div>
        ) : (
          <span>{description}</span>
        )}
      </div>
      {list.isLoading ? (
        <span role="status">Loading concepts…</span>
      ) : list.isError ? (
        <div role="alert">
          Could not load concepts.{' '}
          <button type="button" onClick={() => list.refetch()}>
            Retry
          </button>
        </div>
      ) : !concepts.length ? (
        <div>Train a {mode} concept in Edit Tag to add examples here.</div>
      ) : (
        <>
          <label className="capture-language">
            <select
              aria-label="Concept"
              onKeyDown={(e) => {
                if (e.key !== 'Escape') e.stopPropagation();
              }}
              disabled={busy}
              value={selected?.label ?? ''}
              onChange={(e) => {
                setChoice(e.target.value);
                setError('');
              }}
            >
              <option value="" disabled>
                Choose a {mode} concept
              </option>
              {concepts.map((c) => (
                <option key={c.label} value={c.label}>
                  {c.phrase}
                  {c.label !== c.phrase ? ' · ' + c.label : ''}
                  {c.busy ? ' (training)' : ''}
                </option>
              ))}
            </select>
          </label>
          <div className="concept-feedback">
            {[true, false].map((positive) => (
              <button
                type="button"
                key={String(positive)}
                disabled={!selected || busy}
                onClick={() => add(positive)}
              >
                {pending === positive
                  ? 'Queuing…'
                  : positive
                  ? '+ Positive'
                  : '− Negative'}
              </button>
            ))}
          </div>
          <span>
            {mixed && description + ' · '}
            {selected?.busy
              ? 'Keep labeling. New examples will train together in the next run.'
              : 'Selecting a class starts retraining.'}
          </span>
        </>
      )}
      {error && <div role="alert">{error}</div>}
    </section>
  );
}
