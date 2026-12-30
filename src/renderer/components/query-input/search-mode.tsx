import {
  DINO,
  SIGLIP,
  hasText,
  includesSpeech,
  momentNames,
  momentScopes,
  videoDefault,
  type MomentScope,
} from '../../query/moments';
import type { Predicate } from '../../query/types';
import SearchModeSwitch from '../search-mode-switch';

interface Props {
  source?: Predicate;
  scope?: MomentScope;
  onChange: (
    scope?: MomentScope,
    frameModel?: string,
    refine?: boolean
  ) => void;
}

// The primary choice is what a result represents. Custom video controls are
// available both before the first text query and on a live reference chip.
export default function SearchMode({ source, scope, onChange }: Props) {
  const defaultScope = videoDefault(source);
  return (
    <div className="query-video-scope" onKeyDown={(e) => e.stopPropagation()}>
      <SearchModeSwitch
        mode={scope === 'everything' ? 'everything' : scope ? 'video' : 'photo'}
        onChange={(mode) =>
          onChange(
            mode === 'everything'
              ? 'everything'
              : mode === 'video'
              ? defaultScope
              : undefined
          )
        }
      />
      {scope && scope !== 'everything' && (
        <details>
          <summary>
            {scope === defaultScope ? 'Options' : momentNames[scope]}
          </summary>
          <label>
            Search in
            <select
              value={scope}
              onChange={(e) => onChange(e.target.value as MomentScope)}
            >
              {momentScopes.map((s) =>
                defaultScope === 'all' || !includesSpeech(s) ? (
                  <option key={s} value={s}>
                    {momentNames[s]}
                  </option>
                ) : null
              )}
            </select>
          </label>
          {source &&
            (scope === 'frames' || scope === 'both') &&
            !hasText(source) && (
              <label>
                Frame model
                <select
                  value={source.frameModel ?? SIGLIP}
                  onChange={(e) => onChange(scope, e.target.value)}
                >
                  <option value={SIGLIP}>SigLIP 2</option>
                  <option value={DINO}>DINOv2</option>
                </select>
              </label>
            )}
          {source && scope !== 'transcript' && (
            <label title="Check nearby frames for a more precise timestamp">
              <input
                type="checkbox"
                checked={source.refine !== false}
                onChange={(e) =>
                  onChange(scope, source.frameModel, e.target.checked)
                }
              />
              Refine timestamps
            </label>
          )}
        </details>
      )}
    </div>
  );
}
