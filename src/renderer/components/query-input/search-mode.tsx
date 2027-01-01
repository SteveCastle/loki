import usePalettePopover from '../../hooks/usePalettePopover';
import {
  DINO,
  SIGLIP,
  hasText,
  includesSpeech,
  momentNames,
  momentScopes,
  preferredFrameModel,
  videoDefault,
  type MomentScope,
  type SearchMode as Mode,
  type VideoScope,
} from '../../query/moments';
import type { Predicate } from '../../query/types';
import {
  rememberSearchScope,
  savedScope,
  useSearchOptions,
} from '../../query/search-preferences';
import './query-input.css';
import SearchModeSwitch from '../search-mode-switch';

interface Props {
  source?: Predicate;
  scope?: MomentScope;
  videoScope: VideoScope;
  frameModel?: string;
  refine: boolean;
  onChange: (
    scope?: MomentScope,
    frameModel?: string,
    refine?: boolean
  ) => void;
}

function ModeIcon({ mode }: { mode: Mode }) {
  return (
    <svg
      width="15"
      height="15"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {mode === 'everything' && (
        <path d="M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z" />
      )}
      {mode === 'photo' && (
        <>
          <rect x="3" y="4" width="18" height="16" rx="2" />
          <circle cx="9" cy="9" r="1.4" />
          <path d="m4 19 6-6 3 3 4-5 4 4" />
        </>
      )}
      {mode === 'video' && (
        <>
          <rect x="2" y="4" width="20" height="16" rx="3" />
          <path d="m10 9 5 3-5 3Z" />
        </>
      )}
    </svg>
  );
}

const shortNames = {
  everything: 'Everything',
  all: 'Video',
  both: 'Visuals',
  transcript: 'Speech',
  frames: 'Frames',
  motion: 'Motion',
};

// Configure the next reference search without changing the current query.
export function ReferenceSearchMode({ path }: { path: string }) {
  const options = useSearchOptions();
  return (
    <SearchMode
      source={{ type: 'similar', value: path, exclude: false }}
      scope={savedScope(options, false)}
      videoScope={options.video}
      frameModel={options.frameModel}
      refine={options.refine}
      onChange={rememberSearchScope}
    />
  );
}

export default function SearchMode({
  source,
  scope,
  videoScope,
  frameModel,
  refine,
  onChange,
}: Props) {
  const { open, setOpen, root, trigger, panel, id } = usePalettePopover();
  const mode =
    scope === 'everything' ? 'everything' : scope ? 'video' : 'photo';
  const defaultScope = videoDefault(source);
  const label = !scope
    ? 'Photo'
    : scope === defaultScope
    ? 'Video'
    : shortNames[scope];
  const allowsSpeech = defaultScope === 'all';
  const restored =
    !allowsSpeech && includesSpeech(videoScope) ? 'both' : videoScope;

  return (
    <div
      className="query-video-scope"
      ref={root}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null))
          setOpen(false);
      }}
      onKeyDown={(event) => {
        if (!open) return;
        event.stopPropagation();
        if (event.key === 'Escape') {
          event.preventDefault();
          setOpen(false);
          trigger.current?.focus();
        }
      }}
    >
      <button
        ref={trigger}
        type="button"
        className="query-mode-trigger"
        aria-haspopup="dialog"
        aria-controls={open ? id : undefined}
        aria-expanded={open}
        aria-label={`Search options, ${label}`}
        title={`Search options · ${label}`}
        onClick={() => setOpen(!open)}
      >
        <ModeIcon mode={mode} />
        <span>{label}</span>
        <svg width="10" height="10" viewBox="0 0 12 12" aria-hidden="true">
          <path
            d="m2 4 4 4 4-4"
            stroke="currentColor"
            strokeWidth="1.6"
            fill="none"
          />
        </svg>
      </button>
      {open && (
        <div
          ref={panel}
          className="query-mode-options"
          role="dialog"
          aria-label="Media search"
          id={id}
        >
          <SearchModeSwitch
            mode={mode}
            onChange={(next) => {
              onChange(
                next === 'everything'
                  ? next
                  : next === 'video'
                  ? restored
                  : undefined
              );
              if (next !== 'video') {
                setOpen(false);
                trigger.current?.focus();
              }
            }}
          />
          {scope && scope !== 'everything' && (
            <>
              <label>
                Search in
                <select
                  value={scope}
                  onChange={(e) => onChange(e.target.value as VideoScope)}
                >
                  {momentScopes
                    .filter((s) => allowsSpeech || !includesSpeech(s))
                    .map((s) => (
                      <option key={s} value={s}>
                        {momentNames[s]}
                      </option>
                    ))}
                </select>
              </label>
              {source &&
                (scope === 'frames' || scope === 'both') &&
                !hasText(source) && (
                  <label>
                    Frame model
                    <select
                      value={frameModel ?? preferredFrameModel()}
                      onChange={(e) => onChange(scope, e.target.value)}
                    >
                      <option value={SIGLIP}>SigLIP 2</option>
                      <option value={DINO}>DINOv2</option>
                    </select>
                  </label>
                )}
              {scope !== 'transcript' && (
                <button
                  type="button"
                  role="switch"
                  aria-checked={refine}
                  className="query-mode-refine"
                  title="Check nearby frames for a more precise timestamp"
                  onClick={() => onChange(scope, undefined, !refine)}
                >
                  Refine timestamps
                  <span aria-hidden="true" />
                </button>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}
