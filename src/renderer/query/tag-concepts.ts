import { mediaServerBase } from '../platform';

export type ConceptMode = 'photo' | 'video';
export type ConceptMatch = {
  mode: ConceptMode;
  model: string;
  startMs: number;
  endMs: number;
};

export type FeedbackSource = {
  path: string;
  timeStamp?: number;
  conceptMatch?: ConceptMatch;
  momentConcept?: string;
};

export type ConceptSample = {
  path: string;
  timeStamp: number | null;
  tag: string;
  positive: boolean;
  /** Extra match or palette choice. Always included, even in "Use all". */
  manual?: boolean;
  /** Explicitly chosen non-match, kept across random draws. */
  pinned?: boolean;
  match?: ConceptMatch;
};
export type ConceptSelection = {
  label: string;
  phrase: string;
  temporal: boolean;
  /** When true, positives contains the exceptions to the whole tag. */
  all: boolean;
  positives: ConceptSample[];
  negatives: ConceptSample[];
};
export type TagConcept = {
  selection?: ConceptSelection;
  /** Original script-trained examples are retained outside the tag selection. */
  baseExamples?: boolean;
  trainedAt?: string;
  jobId?: string;
  /** Feedback joined a pending batch, possibly behind a running fit. */
  batched?: boolean;
  runningJobId?: string;
  state?: string;
  error?: string;
  logs?: string[];
  done?: number;
  total?: number;
};

type Token = string | null | undefined;
type PageOptions = {
  /** Explicit source tag in any category. Omit for the default pool. */
  sibling?: string;
  offset?: number;
  limit?: number;
  random?: boolean;
  signal?: AbortSignal;
};
type Candidates = {
  samples: ConceptSample[];
  total: number;
  tags: string[];
  category: string;
};

async function conceptRequest<T>(
  mode: ConceptMode | undefined,
  token: Token,
  body: Record<string, unknown>,
  signal?: AbortSignal
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${mediaServerBase}/api/tags/concepts`, {
      method: 'POST',
      signal,
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({ mode, ...body }),
    });
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new Error('Connect to the media server to manage concepts.');
  }
  if (response.status === 401 || response.status === 403) {
    throw new Error(
      'Sign in as a media server administrator to manage concepts.'
    );
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(
      data?.error ||
        (response.status === 413
          ? 'The selection is too large. Try fewer examples.'
          : 'Concept training requires an updated media server.')
    );
  }
  return data as T;
}

export function getTagConcept(mode: ConceptMode, label: string, token: Token) {
  return conceptRequest<TagConcept>(mode, token, { action: 'status', label });
}

export type LinkedConcept = {
  id: string;
  mode: ConceptMode;
  phrase: string;
  origin: 'tag' | 'script';
  temporal: boolean;
  busy: boolean;
  state?: string;
  trainedAt?: string;
};

export async function listLinkedConcepts(
  label: string,
  token: Token,
  signal?: AbortSignal
) {
  const result = await conceptRequest<{ concepts: LinkedConcept[] | null }>(
    undefined,
    token,
    { action: 'manage', label },
    signal
  );
  return result.concepts ?? [];
}

export function changeConcept(
  { id, mode }: LinkedConcept,
  change: { action: 'rename'; phrase: string } | { action: 'delete' },
  token: Token
) {
  return conceptRequest<{ ok: true }>(mode, token, { id, ...change });
}

export type TrainedConcept = {
  label: string;
  phrase: string;
  busy: boolean;
};

export async function listTrainedConcepts(
  mode: ConceptMode,
  token: Token,
  signal?: AbortSignal
) {
  const result = await conceptRequest<{ concepts: TrainedConcept[] | null }>(
    mode,
    token,
    { action: 'list' },
    signal
  );
  return result.concepts ?? [];
}

export function addConceptExamples(
  mode: ConceptMode,
  label: string,
  positive: boolean,
  samples: FeedbackSource[],
  token: Token
) {
  return conceptRequest<TagConcept>(mode, token, {
    action: 'add',
    label,
    positive,
    samples: samples.map(({ path, timeStamp, conceptMatch }) => {
      // Preserve the exact classified sample independently of the playback
      // position, which can point at a nearby frame or transcript cue.
      if (conceptMatch?.mode === mode) {
        return {
          path,
          timeStamp: (conceptMatch.startMs + conceptMatch.endMs) / 2000,
          match: conceptMatch,
        };
      }
      return { path, timeStamp: mode === 'video' ? timeStamp ?? null : null };
    }),
  });
}

export async function listConceptCandidates(
  mode: ConceptMode,
  label: string,
  positive: boolean,
  options: PageOptions,
  token: Token
) {
  const { signal, ...pageOptions } = options;
  const page = await conceptRequest<Candidates>(
    mode,
    token,
    {
      action: 'examples',
      label,
      positive,
      ...pageOptions,
    },
    signal
  );
  return { ...page, samples: page.samples ?? [], tags: page.tags ?? [] };
}

export function trainTagConcept(
  mode: ConceptMode,
  selection: ConceptSelection,
  token: Token
) {
  return conceptRequest<TagConcept>(mode, token, {
    action: 'train',
    label: selection.label,
    selection,
  });
}
