import type { Predicate } from './types';
import type { Item } from '../state';

// Rank fusion changes the sort key. Prefer the underlying match score when
// available, and never interpret a rank as a learned classifier's strength.
export function similarityBadge(
  item: Pick<Item, 'score' | 'similarityScore' | 'momentConcept' | 'momentConceptScore'>
): string | undefined {
  const score = item.momentConcept
    ? item.momentConceptScore
    : item.similarityScore ?? item.score;
  if (score == null || !Number.isFinite(score)) return undefined;
  const rounded = Math.round(score * 100);
  if (item.momentConcept) return `${rounded}/100`;
  // Reserve 100% for an exact match within floating-point tolerance.
  return score >= 0.999999 ? '100%' : `${Math.min(99, rounded)}%`;
}

export const SIGLIP = 'siglip2-base-patch16-224';
export const DINO = 'dinov2-base';
export const INDEX_OPTIONS_KEY = 'loki.video.indexOptions';
export type MomentScope = NonNullable<Predicate['scope']>;
export type VideoScope = Exclude<MomentScope, 'everything'>;
export type SearchMode = 'everything' | 'photo' | 'video';
export const momentNames = {
  all: 'Visuals + speech',
  both: 'Visuals only',
  transcript: 'Speech only',
  frames: 'Frames only',
  motion: 'Motion only',
};
export const momentScopes = Object.keys(momentNames) as VideoScope[];

export function includesSpeech(scope?: MomentScope) {
  return scope === 'transcript' || scope === 'all';
}

export function textOnly(p: Predicate) {
  return p.type === 'visual' && !p.nodes?.some((n) => n.kind !== 'text');
}

export function videoDefault(p?: Predicate): VideoScope {
  return !p || textOnly(p) ? 'all' : 'both';
}

export function searchLabel(p: Predicate) {
  if (!p.scope) return 'Photo';
  if (p.scope === 'everything') return 'Everything';
  return p.scope === videoDefault(p)
    ? 'Video'
    : `Video · ${momentNames[p.scope]}`;
}

export function isMomentSource(p: Predicate) {
  return p.type === 'similar' || p.type === 'clip' || p.type === 'visual';
}

export function hasText(p: Predicate) {
  return (
    p.type === 'visual' || !!p.text || !!p.nodes?.some((n) => n.kind === 'text')
  );
}

// Match image queries to the frame index the user last chose to build.
// Called only when applying a scope so app startup never touches storage.
export function preferredFrameModel() {
  try {
    const saved = JSON.parse(localStorage.getItem(INDEX_OPTIONS_KEY) ?? '{}');
    return saved?.model === DINO ? DINO : SIGLIP;
  } catch {
    return SIGLIP;
  }
}

// Existing tags and other filters stay in place. One visual chip controls
// retrieval, including any captured images and blended concepts it contains.
export function changeMomentScope(
  predicates: Predicate[],
  source: Predicate,
  scope?: MomentScope,
  frameModel?: string,
  refine = true
) {
  return predicates.map((p) => {
    if (p !== source && !p.scope) return p;
    const next = { ...p };
    if (p === source && scope) {
      next.scope = includesSpeech(scope) && !textOnly(p) ? 'both' : scope;
      next.frameModel = hasText(p)
        ? SIGLIP
        : frameModel ?? preferredFrameModel();
      next.refine = refine;
      delete next.blendMode;
    } else {
      delete next.scope;
      delete next.frameModel;
      delete next.momentTime;
      delete next.refine;
    }
    return next;
  });
}

// A video reference has a time, which a plain image blend node cannot carry.
// Replace the visual query rather than silently sampling the video's midpoint.
export function referenceQuery(
  predicates: Predicate[],
  mode: string,
  path: string,
  scope: MomentScope,
  frameModel: string,
  momentTime?: number,
  refine = true
): Predicate[] {
  const keep =
    mode === 'EXCLUSIVE' ? [] : predicates.filter((p) => !isMomentSource(p));
  return [
    ...keep,
    {
      type: 'similar',
      value: path,
      exclude: false,
      join: mode === 'OR' ? 'OR' : 'AND',
      scope,
      frameModel,
      momentTime,
      ...(!refine && { refine: false }),
    },
  ];
}

export function timeLabel(seconds: number): string {
  const ms = Math.round(seconds * 1000);
  const minutes = Math.floor(ms / 60000);
  return `${minutes}:${((ms % 60000) / 1000).toFixed(3).padStart(6, '0')}`;
}
