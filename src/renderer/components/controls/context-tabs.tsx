import { useId, useState, type KeyboardEvent, type ReactNode } from 'react';

const sections = {
  Search: {
    title: 'Find similar media and people, or build the search index',
    icon: 'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6',
  },
  Metadata: {
    title: 'Tags, descriptions, transcripts, file info and faces',
    icon: 'M3 3h9l9 9-9 9-9-9ZM9 8a1 1 0 1 1-2 0 1 1 0 1 1 2 0Z',
  },
  Previews: {
    title: 'Thumbnails, pins and wallpaper',
    icon: 'M3 4h18v16H3ZM3 16l6-6 7 7m-2-2 3-3 4 4M16 8h.1',
  },
  Create: {
    title: 'Open an editor or transform media',
    icon: 'M4 17 17 4l3 3L7 20H4Zm10-10 3 3M5 4v6M2 7h6m10 8v6m-3-3h6',
  },
  Train: {
    title: 'Search concepts and LoRA training',
    icon: 'm2 9 10-5 10 5-10 5Zm4 2v6l6 3 6-3v-6m4-2v7',
  },
  Cleanup: {
    title: 'Review duplicates, deduplicate files and merge items',
    icon: 'M3 3h13v4M3 3v13h4M8 8h13v13H8Zm4 6h5',
  },
  Jobs: {
    title: 'Saved workflows and transforms, active jobs',
    icon: 'M9 6h12M9 12h12M9 18h12M3 6h1m-1 6h1m-1 6h1',
  },
};

export type ContextTab = keyof typeof sections;

type Props = {
  tabs: ContextTab[];
  active: ContextTab;
  onSelect: (tab: ContextTab) => void;
  jobCount: number;
  panels: Record<ContextTab, ReactNode>;
};

// Mount on first use. This keeps work like fetching example choices out of
// the opening path, and preserves edits, index options and saved-item undo.
function Panel({
  id,
  active,
  children,
}: {
  id: string;
  active: boolean;
  children: ReactNode;
}) {
  const [visited, setVisited] = useState(active);
  if (active && !visited) setVisited(true);
  return (
    <div
      role="tabpanel"
      className="context-panel"
      id={id}
      aria-labelledby={id + '-tab'}
      hidden={!active}
    >
      {visited && children}
    </div>
  );
}

export default function ContextTabs({
  tabs,
  active,
  onSelect,
  jobCount,
  panels,
}: Props) {
  const prefix = useId();
  const navigate = (event: KeyboardEvent<HTMLButtonElement>, i: number) => {
    let next: number;
    switch (event.key) {
      case 'ArrowUp':
      case 'ArrowLeft':
        next = (i + tabs.length - 1) % tabs.length;
        break;
      case 'ArrowDown':
      case 'ArrowRight':
        next = (i + 1) % tabs.length;
        break;
      case 'Home':
        next = 0;
        break;
      case 'End':
        next = tabs.length - 1;
        break;
      default:
        return;
    }
    event.preventDefault();
    event.stopPropagation();
    onSelect(tabs[next]);
    document.getElementById(prefix + tabs[next] + '-tab')?.focus();
  };
  return (
    <div className="context-sections">
      <div
        role="tablist"
        aria-label="Actions"
        aria-orientation="vertical"
        className="context-tabs"
      >
        {tabs.map((tab, i) => (
          <button
            key={tab}
            type="button"
            id={prefix + tab + '-tab'}
            role="tab"
            aria-controls={prefix + tab}
            aria-selected={active === tab}
            tabIndex={active === tab ? 0 : -1}
            title={sections[tab].title}
            onClick={() => onSelect(tab)}
            onKeyDown={(event) => navigate(event, i)}
          >
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.75"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d={sections[tab].icon} />
            </svg>
            {tab}
            {tab === 'Jobs' && jobCount > 0 && (
              <span
                className="context-count"
                aria-label={jobCount + ' active jobs'}
              >
                {jobCount}
              </span>
            )}
          </button>
        ))}
      </div>
      {tabs.map((tab) => (
        <Panel key={tab} id={prefix + tab} active={tab === active}>
          {panels[tab]}
        </Panel>
      ))}
    </div>
  );
}
