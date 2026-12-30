import { useContext, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { useSelector } from '@xstate/react';
import { useQuery } from '@tanstack/react-query';
import { GlobalStateContext } from '../../state';
import {
  loadTagsForScope,
  tagScopeQueryKey,
  type TagConcept,
} from '../../hooks/useTagSearch';
import { SUGGESTED_CATEGORY } from '../../search/tag-scopes';
import './concept-source-picker.css';

type Props = {
  label: string;
  category: string;
  positive: boolean;
  value: string;
  onChange: (tag: string) => void;
  disabled: boolean;
};

const pageSize = 10;
const categoryName = (name: string) => name || 'Uncategorized';

function SourceDialog({
  label,
  value,
  defaultSource,
  choose,
  close,
}: Pick<Props, 'label' | 'value'> & {
  defaultSource: string;
  choose: (tag: string) => void;
  close: () => void;
}) {
  const { libraryService } = useContext(GlobalStateContext);
  const session = useSelector(libraryService, (s) => s.context.initSessionId);
  const tags = useQuery(
    tagScopeQueryKey('all', session),
    () => loadTagsForScope('all'),
    {
      staleTime: Infinity,
      retry: false,
    }
  );
  const dialog = useRef<HTMLDialogElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState<string>();
  const [page, setPage] = useState(0);
  useLayoutEffect(() => {
    const el = dialog.current!;
    // The browser's top layer keeps the chooser clear of the scrolling grid.
    if (el.showModal) el.showModal();
    else el.open = true;
    input.current?.focus();
    return () => el.close?.();
  }, []);

  // Keep the shared cache intact. Show curated tags first without sorting
  // the much larger machine-suggested set on the renderer thread.
  const { categories, sources } = useMemo(() => {
    const names = new Set<string>();
    const curated: TagConcept[] = [];
    const suggested: TagConcept[] = [];
    for (const tag of tags.data ?? []) {
      if (!tag.label || tag.label === label) continue;
      names.add(tag.category || '');
      (tag.category === SUGGESTED_CATEGORY ? suggested : curated).push(tag);
    }
    return {
      categories: [...names].sort((a, b) =>
        categoryName(a).localeCompare(categoryName(b))
      ),
      sources: curated.concat(suggested),
    };
  }, [tags.data, label]);
  const matches = useMemo(() => {
    const query = search.trim().toLowerCase();
    if (!query && filter === undefined) return sources;
    const result: TagConcept[] = [];
    for (const tag of sources) {
      if (filter !== undefined && (tag.category || '') !== filter) continue;
      const name = tag.label.toLowerCase();
      if (query && name === query) result.unshift(tag);
      else if (name.includes(query)) result.push(tag);
    }
    return result;
  }, [filter, search, sources]);
  const last = Math.max(0, Math.ceil(matches.length / pageSize) - 1);
  const current = Math.min(page, last);
  const start = current * pageSize;

  return (
    <dialog
      ref={dialog}
      className="concept-source-dialog"
      aria-label="Choose source tag"
      onClick={(e) => {
        if (e.target === e.currentTarget) close();
      }}
      onCancel={close}
      onKeyDown={(e) => {
        if (e.key === 'Escape') {
          e.preventDefault();
          e.stopPropagation();
          close();
        }
      }}
    >
      <div className="concept-source-body">
        <header>
          <strong>Choose source tag</strong>
          <button
            type="button"
            className="ts-close"
            onClick={close}
            aria-label="Close tag picker"
          >
            ×
          </button>
        </header>
        <div className="concept-source-filters">
          <input
            ref={input}
            type="search"
            aria-label="Search tags"
            placeholder="Search tags"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(0);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && matches.length === 1)
                choose(matches[0].label);
            }}
          />
          <select
            aria-label="Source category"
            value={filter === undefined ? '' : categories.indexOf(filter)}
            onChange={(e) => {
              const key = e.target.value;
              setFilter(key === '' ? undefined : categories[Number(key)]);
              setPage(0);
            }}
          >
            <option value="">All categories</option>
            {categories.map((name, i) => (
              <option key={name} value={i}>
                {categoryName(name)}
              </option>
            ))}
          </select>
        </div>
        <button
          type="button"
          className="concept-source-option"
          aria-label="Use default source"
          aria-pressed={!value}
          onClick={() => choose('')}
        >
          <span>{defaultSource}</span>
          <small>Default</small>
        </button>
        <div className="concept-source-list" key={start}>
          {tags.isLoading ? (
            <p role="status">Loading tags…</p>
          ) : tags.isError ? (
            <p role="alert">
              Couldn’t load tags.{' '}
              <button
                type="button"
                className="ts-btn"
                onClick={() => tags.refetch()}
              >
                Retry
              </button>
            </p>
          ) : !matches.length ? (
            <p role="status">No matching tags.</p>
          ) : (
            matches.slice(start, start + pageSize).map((tag) => (
              <button
                className="concept-source-option"
                type="button"
                key={tag.label}
                aria-label={tag.label}
                title={tag.label}
                aria-pressed={value === tag.label}
                onClick={() => choose(tag.label)}
              >
                <span>{tag.label}</span>
                <small>{categoryName(tag.category)}</small>
              </button>
            ))
          )}
        </div>
        {last > 0 && (
          <div className="concept-pages">
            <button
              type="button"
              className="ts-btn"
              disabled={!current}
              onClick={() => setPage(current - 1)}
            >
              Previous tags
            </button>
            <span aria-live="polite">
              {start + 1}–{Math.min(start + pageSize, matches.length)} of{' '}
              {matches.length.toLocaleString()}
            </span>
            <button
              type="button"
              className="ts-btn"
              disabled={current === last}
              onClick={() => setPage(current + 1)}
            >
              Next tags
            </button>
          </div>
        )}
      </div>
    </dialog>
  );
}

export default function ConceptSourcePicker({
  label,
  category,
  positive,
  value,
  disabled,
  onChange,
}: Props) {
  const [open, setOpen] = useState(false);
  const trigger = useRef<HTMLButtonElement>(null);
  const defaultSource = positive
    ? label
    : `Other tags in ${categoryName(category)}`;
  const close = () => {
    setOpen(false);
    trigger.current?.focus();
  };
  return (
    <>
      <button
        type="button"
        className="ts-btn concept-source-trigger"
        ref={trigger}
        disabled={disabled}
        aria-label="Source tag"
        aria-haspopup="dialog"
        aria-expanded={open}
        title={value || defaultSource}
        onClick={() => setOpen(true)}
      >
        <small>Source</small> <span>{value || defaultSource}</span>{' '}
        <span aria-hidden="true">▾</span>
      </button>
      {open && (
        <SourceDialog
          label={label}
          value={value}
          defaultSource={defaultSource}
          close={close}
          choose={(tag) => {
            close();
            onChange(tag);
          }}
        />
      )}
    </>
  );
}
