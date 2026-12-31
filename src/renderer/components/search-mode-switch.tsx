import type { SearchMode } from '../query/moments';

const modes = {
  everything: [
    'Everything',
    'Photos, video thumbnails and moments inside videos',
  ],
  photo: ['Photo', 'Photos and one thumbnail per video'],
  video: ['Video', 'Moments inside videos'],
} as const;

export default function SearchModeSwitch({
  mode,
  onChange,
  index = false,
}: {
  mode: SearchMode;
  onChange: (mode: SearchMode) => void;
  index?: boolean;
}) {
  return (
    <div
      className="search-mode-switch"
      role="group"
      aria-label={index ? 'Index mode' : 'Search mode'}
    >
      {(Object.keys(modes) as SearchMode[]).map((key) => (
        <button
          key={key}
          type="button"
          aria-pressed={mode === key}
          title={modes[key][1]}
          onClick={() => mode !== key && onChange(key)}
        >
          {modes[key][0]}
        </button>
      ))}
    </div>
  );
}
