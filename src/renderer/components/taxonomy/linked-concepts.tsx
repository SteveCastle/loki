import { useContext, useState } from 'react';
import { useSelector } from '@xstate/react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { GlobalStateContext } from '../../state';
import {
  changeConcept,
  listLinkedConcepts,
  type ConceptMode,
  type LinkedConcept,
} from '../../query/tag-concepts';

type Props = {
  label: string;
  onTrain: (mode?: ConceptMode) => void;
  onChange: (mode: ConceptMode, phrase?: string) => void;
};

function details(concept: LinkedConcept) {
  const status: Record<string, string> = {
    pending: 'Queued',
    in_progress: 'Training',
    paused: 'Paused',
    error: 'Last run failed',
    cancelled: 'Last run cancelled',
  };
  return [
    concept.mode === 'photo' ? 'Photo' : 'Video',
    concept.temporal && 'Temporal',
    concept.origin === 'script' && 'Script',
    status[concept.state || ''] ||
      (concept.busy ? 'Training' : concept.trainedAt ? 'Ready' : 'Not trained'),
  ]
    .filter(Boolean)
    .join(' · ');
}

export default function LinkedConcepts({ label, onTrain, onChange }: Props) {
  const { libraryService } = useContext(GlobalStateContext);
  const token = useSelector(libraryService, (s) => s.context.authToken);
  const client = useQueryClient();
  const key = ['linked-concepts', label];
  const list = useQuery<LinkedConcept[], Error>(
    key,
    ({ signal }) => listLinkedConcepts(label, token, signal),
    {
      cacheTime: 0,
      retry: false,
      refetchInterval: (rows) => (rows?.some((c) => c.busy) ? 3000 : false),
    }
  );
  const concepts = list.data ?? [];
  const missing = (['video', 'photo'] as const).find(
    (mode) => !concepts.some((c) => c.mode === mode)
  );
  const [edit, setEdit] = useState<{
    id: string;
    action: 'delete' | 'rename';
  }>();
  const [input, setInput] = useState('');
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const phrase = input.trim();
  const valid =
    /[\p{L}\p{Nd}]/u.test(phrase) &&
    Array.from(phrase).length <= 120 &&
    !/\p{Cc}/u.test(phrase);

  async function save(concept: LinkedConcept) {
    if (!edit || concept.busy || pending) return;
    const rename = edit.action === 'rename';
    if (rename && (!valid || phrase === concept.phrase)) return;
    setPending(true);
    setError('');
    try {
      await changeConcept(
        concept,
        rename ? { action: 'rename', phrase } : { action: 'delete' },
        token
      );
      onChange(concept.mode, rename ? phrase : undefined);
      setEdit(undefined);
      client.removeQueries(['tag-concept', concept.mode, label]);
      client.invalidateQueries(['trained-concepts', concept.mode]);
      await client.invalidateQueries(key);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      client.invalidateQueries(key);
    } finally {
      setPending(false);
    }
  }

  return (
    <section
      className="input-modal-actions linked-concepts"
      aria-label="Search concepts"
    >
      <div className="input-modal-actions-label">Search concepts</div>
      {concepts.map((concept) => {
        const editing = edit?.id === concept.id && !concept.busy;
        const rename = edit?.action === 'rename';
        const open = (action: 'rename' | 'delete') => {
          setInput(concept.phrase);
          setError('');
          setEdit({ id: concept.id, action });
        };
        return (
          <div
            className="action-row"
            role="group"
            aria-label={concept.mode + ' concept ' + concept.phrase}
            key={concept.id}
          >
            <div className="action-row-text">
              <div className="action-row-title">{concept.phrase}</div>
              <div className="action-row-description">{details(concept)}</div>
            </div>
            {editing ? (
              <div className="concept-edit">
                {rename ? (
                  <label>
                    Trigger phrase
                    <input
                      type="text"
                      autoFocus
                      value={input}
                      disabled={pending}
                      onChange={(e) => setInput(e.target.value)}
                      onKeyDown={(e) => {
                        e.stopPropagation();
                        if (e.key === 'Escape') setEdit(undefined);
                        if (e.key === 'Enter' && !e.nativeEvent.isComposing)
                          save(concept);
                      }}
                    />
                    {!valid &&
                      'Enter up to 120 characters, including a letter or number.'}
                  </label>
                ) : (
                  <span>
                    Delete this concept and its saved example selections? The
                    tag, media and embeddings will stay. This cannot be undone.
                  </span>
                )}
                <div className="linked-buttons">
                  <button
                    type="button"
                    disabled={pending}
                    onClick={() => setEdit(undefined)}
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    className={rename ? 'apply' : 'danger'}
                    disabled={
                      pending ||
                      (rename && (!valid || phrase === concept.phrase))
                    }
                    onClick={() => save(concept)}
                  >
                    {pending
                      ? 'Saving…'
                      : rename
                      ? 'Save phrase'
                      : 'Delete concept'}
                  </button>
                </div>
              </div>
            ) : (
              <div className="linked-buttons">
                <button
                  type="button"
                  disabled={pending}
                  onClick={() => onTrain(concept.mode)}
                >
                  {concept.busy ? 'View job' : 'Retrain…'}
                </button>
                <button
                  type="button"
                  disabled={pending || concept.busy}
                  onClick={() => open('rename')}
                >
                  Rename
                </button>
                <button
                  type="button"
                  className="remove"
                  disabled={pending || concept.busy}
                  onClick={() => open('delete')}
                >
                  Delete
                </button>
              </div>
            )}
          </div>
        );
      })}
      {missing && (
        <div className="action-row">
          <div className="action-row-text">
            <div className="action-row-title">
              {concepts.length
                ? 'Add a ' + missing + ' concept'
                : 'Teach search this tag'}
            </div>
            {!concepts.length && (
              <div className="action-row-description">
                {list.isLoading
                  ? 'Loading concepts…'
                  : 'Choose photo or video examples for a search phrase'}
              </div>
            )}
          </div>
          <button
            type="button"
            disabled={pending}
            onClick={() => onTrain(concepts.length ? missing : undefined)}
          >
            Train concept…
          </button>
        </div>
      )}
      {list.error && (
        <div role="alert" className="action-row">
          {list.error.message}
          <button type="button" onClick={() => list.refetch()}>
            Retry
          </button>
        </div>
      )}
      {edit && error && <div role="alert">{error}</div>}
    </section>
  );
}
