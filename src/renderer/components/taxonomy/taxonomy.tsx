import {
  Fragment,
  useState,
  useContext,
  useRef,
  useEffect,
  useMemo,
} from 'react';
import { useSelector } from '@xstate/react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { debounce } from 'lodash';
import { TAG_SEARCH_DEBOUNCE_MS } from '../../search/search-config';
import { Tooltip } from 'react-tooltip';
import { GlobalStateContext } from '../../state';
import { getNextFilterMode } from '../../../settings';
import restart from '../../../../assets/restart.svg';
import group from '../../../../assets/group.svg';
import addMediaImage from '../../../../assets/add-media-image.svg';
import Skeleton, { SkeletonTheme } from 'react-loading-skeleton';
import 'react-loading-skeleton/dist/skeleton.css';

import Tag from './tag';
import VirtualizedTagGrid from './virtualized-tag-grid';
import TagListView from './tag-list-view';
import GroupedTagView from './grouped-tag-view';
import TagGroupModal from './tag-group-modal';
import {
  TagGroup,
  TagGrouping,
  ThumbnailShape,
  hiddenGroupLabels,
} from './tag-groups';
import { setCategoryTagGrouping } from './tag-group-actions';
import NewTagModal from './new-tag-modal';
import NewCategoryModal from './new-category-modal';
import PeopleGrid, {
  PEOPLE_CATEGORY,
  PersonEditModal,
  PeopleSearchResults,
  usePeople,
} from './people-grid';
import DuplicatesGrid, { DUPLICATES_CATEGORY } from './duplicates-grid';
import './taxonomy.css';
import Category, { SystemCategoryIcon } from './category';
import SuggestionSections from './suggestion-sections';
import { invoke } from '../../platform';
import QueryInput from '../query-input/QueryInput';
import QueryHistorySection from '../query-input/query-history-section';
import {
  useTagSearch,
  loadTagsForScope,
  tagScopeQueryKey,
} from '../../hooks/useTagSearch';
import { useMeaningMode } from '../../hooks/useMeaningMode';
import useVisualSearchAvailable from '../../hooks/useVisualSearchAvailable';
import { useFilterHistory } from '../../hooks/useFilterHistory';
import { useSearchActivity } from '../../hooks/useSearchActivity';
import SearchStatus from '../controls/search-status';
import { SUGGESTED_CATEGORY } from '../../search/tag-scopes';

const VIRTUALIZE_THRESHOLD = 300;

type Concept = {
  label: string;
  category: string;
  weight: number;
  // Optional so the shared useTagSearch results (TagConcept, description?:) are
  // assignable to Concept-typed row renderers.
  description?: string;
  // Tag group within the category; only the per-category load carries it.
  group?: string | null;
};

type TagViewMode = 'card' | 'list';

type Category = {
  label: string;
  weight: number;
  description: string;
  tagViewMode?: TagViewMode;
  // 'off' lists the category's tags flat, ignoring its tag groups. Absent
  // (older server) reads as 'on'.
  tagGrouping?: TagGrouping;
  // Shape of the tag cards; absent (older server) reads as 'landscape'.
  thumbnailShape?: ThumbnailShape;
  // Client-side entries that are not category rows (Duplicates): no tags,
  // no rename/delete/drop-to-move, no "+" — a panel behind a category label.
  synthetic?: boolean;
  // Machine-managed categories (Suggested, People, Duplicates): listed after
  // the user's own categories, behind a divider, never renamed or deleted
  // from the sidebar, and marked with an icon (see category.tsx).
  system?: boolean;
  icon?: SystemCategoryIcon;
};

// Categories the app manages rather than the user: the autotagger's bucket,
// the face-identity mirror, and the duplicate-review panel.
const SYSTEM_CATEGORIES = new Set<string>([
  SUGGESTED_CATEGORY,
  PEOPLE_CATEGORY,
  DUPLICATES_CATEGORY,
]);

const SYSTEM_ICONS: Record<string, SystemCategoryIcon> = {
  [SUGGESTED_CATEGORY]: 'suggested',
  [PEOPLE_CATEGORY]: 'people',
  [DUPLICATES_CATEGORY]: 'duplicates',
};

// Loaders for the three taxonomy slices. Each is a separate React Query so
// the panel can fetch categories cheaply, then lazy-load per-category tags
// and the full tag list (for search) only when needed.
async function loadCategories(): Promise<Category[]> {
  const result = await invoke('load-categories', []);
  return (result as Category[]) ?? [];
}

async function loadCategoryTags(categoryLabel: string): Promise<Concept[]> {
  if (!categoryLabel) return [];
  const result = await invoke('load-category-tags', [categoryLabel]);
  return (result as Concept[]) ?? [];
}

async function loadTagGroups(categoryLabel: string): Promise<TagGroup[]> {
  if (!categoryLabel) return [];
  const result = await invoke('load-tag-groups', [categoryLabel]);
  return Array.isArray(result) ? (result as TagGroup[]) : [];
}

// The sidebar deliberately searches EVERYTHING, machine-suggested tags
// included — it is the surface for exploring the whole taxonomy, and the cost
// is paid lazily (the query below is gated on the search input gaining focus).
// The command palette uses the 'curated' scope instead. Shared loader + key
// with useTagSearch so the sidebar's fetch and its type-ahead index are one
// request, not two.
const SIDEBAR_TAG_SCOPE = 'all' as const;

async function loadAllTags(): Promise<Concept[]> {
  return (await loadTagsForScope(SIDEBAR_TAG_SCOPE)) as Concept[];
}

export default function Taxonomy() {
  const categoryListRef = useRef<HTMLDivElement>(null);
  const { libraryService } = useContext(GlobalStateContext);
  const selectedTags = useSelector(libraryService, (state) => {
    return state.context.dbQuery.tags;
  });
  const initSessionId = useSelector(
    libraryService,
    (state) => state.context.initSessionId
  );
  const { applyTagPreview, filteringMode, applyTagToAll, libraryLayout } =
    useSelector(libraryService, (state) => {
      return state.context.settings;
    });

  // The unified query (chips) shown in QueryInput.
  const query = useSelector(libraryService, (state) => state.context.query);
  // The library search in flight: busy input + status row under it.
  const search = useSearchActivity(libraryService);
  // Session filter-state history + base row, rendered as one more section of
  // the suggestions pane while searching (QueryHistorySection).
  const filterHistory = useFilterHistory(libraryService);
  // View-only public visitors: no tag/category/person creation and no
  // apply-tag toggles; browsing, search, and reset stay.
  const canWrite = useSelector(
    libraryService,
    (state) => state.context.canWrite
  );
  const authToken = useSelector(
    libraryService,
    (state) => state.context.authToken
  );
  // Hidden tag groups (and their tags) stay out of the panel unless this
  // viewer setting brings them back.
  const showHiddenTagGroups = useSelector(
    libraryService,
    (state) => !!state.context.settings.showHiddenTagGroups
  );

  const state = useSelector(
    libraryService,
    (state) => state,
    (a, b) => {
      return a.matches(b);
    }
  );

  // Two-tier search state: tagFilterInput updates on every keystroke so the
  // input feels responsive; tagFilter is the debounced value dispatched to the
  // search worker. The actual match runs off-thread in milliseconds, so the
  // debounce only coalesces bursts of keystrokes; anything that queries the
  // database off this text (SuggestionSections) applies its own, longer one.
  // Results can't show before tagFilter is set, so this window IS the visible
  // type-ahead latency — keep it short.
  const [tagFilterInput, setTagFilterInput] = useState<string>('');
  const [tagFilter, setTagFilter] = useState<string>('');
  // "Search by meaning" mode: typed text commits as a visual: (text→image)
  // predicate instead of filtering the tag tree. Shared + sticky with the
  // command palette (useMeaningMode) — stays on until the user toggles it off.
  const { meaningMode } = useMeaningMode();
  // Vector search needs a reachable, logged-in media server (Electron); the
  // ✨ toggle is hidden and meaning mode force-disabled without one.
  const visualSearchAvailable = useVisualSearchAvailable(authToken);
  // Set once the search input has been focused. Used to warm the full-tag
  // fetch (and worker index) before the first keystroke so the initial search
  // isn't stalled waiting on the network. Stays true for the session — with
  // staleTime: Infinity the data is fetched at most once.
  const [searchFocused, setSearchFocused] = useState<boolean>(false);
  const debouncedSetTagFilter = useRef(
    debounce((value: string) => {
      setTagFilter(value);
    }, TAG_SEARCH_DEBOUNCE_MS)
  );
  useEffect(() => {
    // In meaning mode the text drives a semantic query, not tag-tree filtering
    // — drop any pending/active filter. (The toggle may flip from either this
    // sidebar or the command palette; both arrive here via useMeaningMode.)
    if (meaningMode) {
      setTagFilter('');
      debouncedSetTagFilter.current.cancel();
      return;
    }
    debouncedSetTagFilter.current(tagFilterInput);
  }, [tagFilterInput, meaningMode]);
  useEffect(() => {
    const debounced = debouncedSetTagFilter.current;
    return () => {
      debounced.cancel();
    };
  }, []);

  const [addingTag, setAddingTag] = useState<boolean>(false);
  const [addingPerson, setAddingPerson] = useState<boolean>(false);
  const [addingCategory, setAddingCategory] = useState<boolean>(false);
  const [editingTag, setEditingTag] = useState<string | null>(null);
  const [editingCategory, setEditingCategory] = useState<string | null>(null);
  // Group header "+": the group a new tag goes into.
  const [addingTagInGroup, setAddingTagInGroup] = useState<string | null>(
    null
  );
  // Create (label '') or rename (label = current name) a tag group.
  const [groupModal, setGroupModal] = useState<{ label: string } | null>(
    null
  );
  const queryClient = useQueryClient();
  const activeCategory = useSelector(
    libraryService,
    (state) => state.context.activeCategory
  );

  const isDisabled =
    state.matches({ library: 'boot' }) ||
    state.matches({ library: 'selectingDB' }) ||
    state.matches({ library: 'loadingFromFS' }) ||
    state.matches({ library: 'loadingDB' });

  function setActiveCategory(category: string) {
    libraryService.send({
      type: 'SET_ACTIVE_CATEGORY',
      data: { category },
    });
  }

  // User-initiated category click: clears any active search before switching
  // categories so the picked category is what the user actually sees.
  function handleCategoryClick(category: string) {
    if (tagFilterInput || tagFilter) {
      setTagFilterInput('');
      setTagFilter('');
      debouncedSetTagFilter.current.cancel();
    }
    setActiveCategory(category);
  }
  // Three separate queries, all under the 'taxonomy' prefix so existing
  // broad invalidations (`queryClient.invalidateQueries(['taxonomy'])`) keep
  // working. staleTime: Infinity means remounts within a session never refetch
  // — mutations and DB swaps (initSessionId) are what trigger reloads.
  // All three taxonomy fetches are gated on initSessionId, which the state
  // machine only assigns once it reaches its post-DB `init` state. The taxonomy
  // sidebar mounts during boot, so without this gate these queries fire before
  // load-db registers their IPC handlers and fail with "No handler registered"
  // on every launch (the fetch then succeeds on retry, but the error is logged).
  const { data: categories } = useQuery<Category[], Error>(
    ['taxonomy', 'categories', initSessionId],
    loadCategories,
    { enabled: !!initSessionId, staleTime: Infinity }
  );

  const { data: activeCategoryTags, isFetching: isFetchingCategoryTags } =
    useQuery<Concept[], Error>(
      ['taxonomy', 'category-tags', activeCategory, initSessionId],
      () => loadCategoryTags(activeCategory),
      { enabled: !!activeCategory && !!initSessionId, staleTime: Infinity }
    );

  // Tag groups are a user-category feature: the machine-managed categories
  // (Suggested, People, Duplicates) never show or fetch them.
  const groupsSupported =
    !!activeCategory && !SYSTEM_CATEGORIES.has(activeCategory);
  const {
    data: activeCategoryGroups,
    isFetching: isFetchingCategoryGroups,
  } = useQuery<TagGroup[], Error>(
    ['taxonomy', 'tag-groups', activeCategory, initSessionId],
    () => loadTagGroups(activeCategory),
    { enabled: groupsSupported && !!initSessionId, staleTime: Infinity }
  );

  // Warmed as soon as the search input gains focus (or, as a fallback, on the
  // first keystroke) so the fetch + worker indexing overlap with the user
  // composing their query — by the time they type, the data is usually already
  // cached and indexed, so the initial search isn't stalled on the network.
  const { data: allTagsData, isFetching: isFetchingAllTags } = useQuery<
    Concept[],
    Error
  >(tagScopeQueryKey(SIDEBAR_TAG_SCOPE, initSessionId), loadAllTags, {
    enabled: (searchFocused || !!tagFilterInput) && !!initSessionId,
    staleTime: Infinity,
  });

  // Display categories alphabetically regardless of their stored weight order.
  // Weight still controls drag-reorder persistence and edit-modal logic; we
  // only sort here for the rendered list, the auto-select fallback, and the
  // scroll-to-active behaviour below.
  const sortedCategories = useMemo(() => {
    if (!categories) return [] as Category[];
    const list = [...categories];
    // Duplicates is a special case of a category like People, but unlike
    // People it has no rows in the category table: the entry is synthesized
    // here so the panel has a place in the list. Always present — it is the
    // only way to reach the review panel. A real category with the same
    // label wins.
    if (!list.some((c) => c.label === DUPLICATES_CATEGORY)) {
      list.push({
        label: DUPLICATES_CATEGORY,
        weight: Number.MAX_SAFE_INTEGER,
        description:
          'Visually identical items found by the duplicate scan, for review',
        synthetic: true,
      });
    }
    const byLabel = (a: Category, b: Category) =>
      a.label.localeCompare(b.label, undefined, { sensitivity: 'base' });
    // The user's curated categories come first, alphabetically; the
    // machine-managed ones (Suggested, People, Duplicates) sit together at
    // the bottom behind a divider, so the list reads "mine, then the app's".
    const curated = list
      .filter((c) => !SYSTEM_CATEGORIES.has(c.label))
      .sort(byLabel);
    const system = list
      .filter((c) => SYSTEM_CATEGORIES.has(c.label))
      .sort(byLabel)
      .map((c) => ({ ...c, system: true, icon: SYSTEM_ICONS[c.label] }));
    return [...curated, ...system];
  }, [categories]);

  // Indexed lookup so the edit-category modal can pull description / view mode
  // without scanning the list every render.
  const categoriesByLabel = useMemo(() => {
    if (!categories) return {} as Record<string, Category>;
    const map: Record<string, Category> = {};
    for (const c of categories) map[c.label] = c;
    return map;
  }, [categories]);

  const activeTagGrouping: TagGrouping =
    categoriesByLabel[activeCategory]?.tagGrouping === 'off' ? 'off' : 'on';
  const hasTagGroups = groupsSupported && (activeCategoryGroups?.length ?? 0) > 0;
  // Grouped layout only when browsing (search spans categories), the category
  // has groups, and its toggle is on. Otherwise: the flat list, unchanged.
  const groupingActive =
    !tagFilter && hasTagGroups && activeTagGrouping === 'on';

  // Ensure activeCategory is valid; if not, reset to the first available category.
  // Suspended while a search is active — during search no category should be selected.
  useEffect(() => {
    if (!sortedCategories.length) return;
    if (tagFilter) return;
    const exists = sortedCategories.some((c) => c.label === activeCategory);
    if (!exists) {
      setActiveCategory(sortedCategories[0].label);
    }
  }, [sortedCategories, activeCategory, tagFilter]);

  // When a search becomes active, clear the active category — the user is now
  // searching across categories, not viewing one.
  useEffect(() => {
    if (tagFilter) {
      setActiveCategory('');
    }
  }, [tagFilter]);

  // Given every Category is 20 pixels tall, this will scroll to the active category
  // when it is not visible in the list by setting the scrollTop of the categoryListRef

  if (categoryListRef.current && activeCategory && sortedCategories.length) {
    const activeCategoryIndex = sortedCategories.findIndex(
      (category) => category.label === activeCategory
    );
    if (activeCategoryIndex > -1) {
      const activeCategoryTop =
        activeCategoryIndex * 25.5 - categoryListRef.current.clientHeight / 2;
      categoryListRef.current.scrollTop = activeCategoryTop;
    }
  }

  // Tag search runs through the shared singleton worker via useTagSearch. It
  // takes the RAW input, not the debounced tagFilter: the hook applies its own
  // short debounce, and stacking this component's 150ms on top of it was pure
  // added latency once a search started answering in milliseconds. Explicitly
  // the 'all' scope: the sidebar searches the complete taxonomy,
  // machine-suggested tags included, unlike the command palette.
  const tagSearchText = meaningMode ? '' : tagFilterInput;
  const { results: searchResults } = useTagSearch(
    tagSearchText,
    !!tagSearchText,
    SIDEBAR_TAG_SCOPE
  );

  // People list (shared cache) so search results can tell which People
  // matches resolve to an actual person — those render as person cards; the
  // rest (server away, person row gone) stay ordinary tag cards.
  const { data: searchPeople } = usePeople(!!tagFilter);

  const tags = useMemo(() => {
    if (tagFilter) {
      // Worker-ranked, pre-capped matches across all categories. Briefly empty
      // (or showing the prior query's results) until the worker responds —
      // acceptable for an async search and imperceptible at this debounce.
      return searchResults;
    }
    // Tags in a hidden group leave the panel in either layout — grouped (the
    // group's header goes too, see groupTags) or flat with grouping off.
    const hidden = showHiddenTagGroups
      ? null
      : hiddenGroupLabels(activeCategoryGroups);
    return (activeCategoryTags ?? [])
      .filter((t) => !(hidden?.size && t.group && hidden.has(t.group)))
      .sort((a, b) => a.weight - b.weight);
  }, [
    tagFilter,
    searchResults,
    activeCategoryTags,
    activeCategoryGroups,
    showHiddenTagGroups,
  ]);

  if (!categories || state.matches('loadingDB') || state.matches('selectingDB')) {
    return (
      <div className={`Placeholder`}>
        <div className={`inner`}>
          <SkeletonTheme baseColor="#202020" highlightColor="#444">
            <Skeleton />
          </SkeletonTheme>
        </div>
      </div>
    );
  }
  return (
    <>
      <div
        className={`Taxonomy`}
        style={{
          marginTop: libraryLayout === 'left' ? '20px' : '0',
        }}
      >
        <div className="search">
          <QueryInput
            query={query}
            textValue={tagFilterInput}
            onTextChange={setTagFilterInput}
            filteringMode={filteringMode}
            onCycleFilterMode={() =>
              libraryService.send({
                type: 'CHANGE_SETTING',
                data: { filteringMode: getNextFilterMode(filteringMode) },
              })
            }
            onFocus={() => setSearchFocused(true)}
            onSubmitText={() => {
              // Commit the top tag suggestion as a predicate, then clear text.
              const top = searchResults[0];
              if (top) {
                libraryService.send({
                  type: 'ADD_PREDICATE',
                  data: {
                    predicate: {
                      type: 'tag',
                      value: top.label,
                      exclude: false,
                      join: filteringMode === 'OR' ? 'OR' : 'AND',
                    },
                  },
                });
                setTagFilterInput('');
                setTagFilter('');
                debouncedSetTagFilter.current.cancel();
              }
            }}
            onRemovePredicate={(key) =>
              libraryService.send({
                type: 'REMOVE_PREDICATE',
                data: { key },
              })
            }
            onToggleExclude={(key) =>
              libraryService.send({
                type: 'TOGGLE_EXCLUDE',
                data: { key },
              })
            }
            onSetPredicateJoin={(key, join) =>
              libraryService.send({
                type: 'SET_PREDICATE_JOIN',
                data: { key, join },
              })
            }
            onWidenPredicate={(key) =>
              libraryService.send({
                type: 'WIDEN_PREDICATE',
                data: { key },
              })
            }
            onUpdatePredicateBlend={(key, patch) =>
              libraryService.send({
                type: 'UPDATE_PREDICATE_BLEND',
                data: { key, patch },
              })
            }
            onAddBlendNode={(key, node) =>
              libraryService.send({
                type: 'ADD_BLEND_NODE',
                data: { key, node },
              })
            }
            onRemoveBlendNode={(key, index) =>
              libraryService.send({
                type: 'REMOVE_BLEND_NODE',
                data: { key, index },
              })
            }
            onUpdateBlendNode={(key, index, patch) =>
              libraryService.send({
                type: 'UPDATE_BLEND_NODE',
                data: { key, index, patch },
              })
            }
            onSetBlendMode={(key, mode) =>
              libraryService.send({
                type: 'SET_BLEND_MODE',
                data: { key, mode },
              })
            }
            onScopeQuery={(predicates) =>
              libraryService.send({ type: 'APPLY_QUERY_STATE', data: { predicates } })
            }
            onSubmitVisual={
              visualSearchAvailable
                ? (t, scope, refine) => {
                    libraryService.send({
                      type: 'ADD_PREDICATE',
                      data: {
                        predicate: {
                          type: 'visual',
                          value: t,
                          scope,
                          ...(refine === false && { refine }),
                          exclude: false,
                          join: filteringMode === 'OR' ? 'OR' : 'AND',
                        },
                      },
                    });
                    setTagFilterInput('');
                    setTagFilter('');
                    debouncedSetTagFilter.current.cancel();
                  }
                : undefined
            }
            onClearText={() => {
              setTagFilterInput('');
              setTagFilter('');
              debouncedSetTagFilter.current.cancel();
              setEditingTag(null);
            }}
            onClearAll={() => {
              libraryService.send({ type: 'CLEAR_QUERY' });
              setTagFilterInput('');
              setTagFilter('');
              debouncedSetTagFilter.current.cancel();
              setEditingTag(null);
            }}
            disabled={isDisabled}
            busy={search.busy}
            busyKind={search.description?.kind}
            pendingKeys={search.pendingKeys}
            onCancelBusy={search.cancel}
          />
          {search.busy && <SearchStatus activity={search} />}
        </div>
        {/* Body row: fills the height left under the search bar so the inner
            scroll areas size against that remaining height (not the whole
            panel) — otherwise their bottoms overhang the panel and the last
            row is clipped instead of scrollable. */}
        <div className="taxonomy-body">
        <div className="controls">
          <button
            data-tooltip-id="reset-query-tag"
            data-tooltip-delay-show={500}
            onClick={() =>
              libraryService.send({
                type: 'CLEAR_QUERY_TAG',
              })
            }
          >
            <img src={restart} />
          </button>
          {canWrite && (
          <>
          <button
            className={`${applyTagToAll ? 'active' : ''}`}
            data-tooltip-id="apply-tag-to-all"
            data-tooltip-delay-show={500}
            onClick={() =>
              libraryService.send({
                type: 'CHANGE_SETTING',
                data: { applyTagToAll: !applyTagToAll },
              })
            }
          >
            <img src={group} />
          </button>
          <button
            className={`${applyTagPreview ? 'active' : ''}`}
            data-tooltip-id="apply-tag-preview"
            data-tooltip-delay-show={500}
            onClick={() =>
              libraryService.send({
                type: 'CHANGE_SETTING',
                data: { applyTagPreview: !applyTagPreview },
              })
            }
          >
            <img src={addMediaImage} />
          </button>
          </>
          )}
        </div>
        <div className="categories-column">
          {canWrite && (
            <div
              className={`new-category`}
              onClick={() => setAddingCategory(true)}
            >
              <div className="category-label">+</div>
            </div>
          )}
          <div className={`categories`} ref={categoryListRef}>
            {sortedCategories.map((category, i) => {
              // One divider ahead of the first machine-managed category.
              const firstSystem =
                !!category.system && !sortedCategories[i - 1]?.system;
              return (
                <Fragment key={category.label}>
                  {firstSystem && (
                    <div
                      className="category-divider"
                      role="separator"
                      title="Managed by the app: auto-tag suggestions, people, and duplicate review"
                    />
                  )}
                  <Category
                    category={category}
                    activeCategory={activeCategory}
                    setActiveCategory={handleCategoryClick}
                    handleEditAction={setEditingCategory}
                  />
                </Fragment>
              );
            })}
          </div>
        </div>
        {activeCategory && canWrite && activeCategory !== DUPLICATES_CATEGORY && (
          <div className="new-tag-column">
            <div
              className={`new-tag`}
              onClick={() =>
                // People is face-managed: "+" creates a person (which creates
                // its tag through the server bridge), not a bare tag — a bare
                // tag in People would have no person row behind it.
                activeCategory === PEOPLE_CATEGORY
                  ? setAddingPerson(true)
                  : setAddingTag(true)
              }
            >
              <div className="tag-label">+</div>
            </div>
            {groupsSupported && !tagFilter && (
              <button
                className="tag-group-control"
                data-tooltip-id="new-tag-group"
                data-tooltip-delay-show={500}
                onClick={() => setGroupModal({ label: '' })}
              >
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />
                  <path d="M12 10.5v5M9.5 13h5" />
                </svg>
              </button>
            )}
            {hasTagGroups && !tagFilter && (
              <button
                className={`tag-group-control ${
                  activeTagGrouping === 'on' ? 'active' : ''
                }`}
                data-tooltip-id="toggle-tag-groups"
                data-tooltip-content={
                  activeTagGrouping === 'on'
                    ? 'Groups on: click to list tags flat, ignoring groups'
                    : 'Groups off: click to show tags under their groups'
                }
                data-tooltip-delay-show={500}
                onClick={() =>
                  setCategoryTagGrouping(
                    queryClient,
                    libraryService,
                    activeCategory,
                    activeTagGrouping === 'on' ? 'off' : 'on'
                  )
                }
              >
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true">
                  <path d="M4 5h16M7 9h13M7 12h13M4 16h16M7 20h13" />
                </svg>
              </button>
            )}
          </div>
        )}
        {(() => {
          // The search-results area holds two panes: the tag results (cards /
          // list) on the left and the SuggestionSections column (categories /
          // paths / description / hash) on the right. taxonomy.css drives the
          // responsive two-column ⇄ stacked behaviour via a container query on
          // `.search-results`; here we only decide which panes exist so empty
          // regions collapse instead of reserving blank space.

          // People-category matches that resolve to a person leave the tag
          // grid and render as person cards (face crop + person controls) in
          // a strip above it — as a plain tag card a person has no thumbnail
          // (their preview is a face crop, not a tag preview) and the tag
          // edit/delete controls would desync the person table. Unresolved
          // ones (people list unavailable, person row gone) stay ordinary
          // tag cards rather than disappearing.
          const personNames = new Set(
            (searchPeople ?? []).map((p) => p.name)
          );
          const isPersonMatch = (t: Concept) =>
            t.category === PEOPLE_CATEGORY && personNames.has(t.label);
          const peopleMatches = tagFilter ? tags.filter(isPersonMatch) : [];
          const gridTags = tagFilter
            ? tags.filter((t: Concept) => !isPersonMatch(t))
            : tags;

          const resultsEl = (() => {
            if (!(activeCategory || tagFilter)) {
              return <div className={`tags`} />;
            }
            // People is a special case of a tag category: person names are
            // real tags (kept in sync server-side), but browsing the category
            // shows person cards with face crops and person-aware management
            // (rename/merge/delete through /api/people). Search results show
            // People matches through PeopleSearchResults (see above).
            if (!tagFilter && activeCategory === PEOPLE_CATEGORY) {
              return <PeopleGrid isDisabled={isDisabled} />;
            }
            // Duplicates is the other special case: no tags at all, just the
            // review panel for the groups the find-duplicates scan recorded.
            if (!tagFilter && activeCategory === DUPLICATES_CATEGORY) {
              return <DuplicatesGrid isDisabled={isDisabled} />;
            }
            // Search results span categories — always use card style.
            // For an active category, honour its persisted tagViewMode.
            const activeViewMode: TagViewMode = tagFilter
              ? 'card'
              : (categoriesByLabel[activeCategory]
                  ?.tagViewMode as TagViewMode) || 'card';
            // Card shape likewise: the category's own, landscape for search.
            const activeShape: ThumbnailShape =
              !tagFilter &&
              categoriesByLabel[activeCategory]?.thumbnailShape === 'portrait'
                ? 'portrait'
                : 'landscape';
            // Reordering by drag is meaningless when results are sorted by
            // search relevance — disable DnD while a search is active.
            const disableReorder = !!tagFilter;

            // Skeleton placeholder while the per-category tags (or the full
            // tag list for search) load for the first time. `data === undefined`
            // means React Query hasn't returned yet; once a category is cached
            // or after an optimistic mutation we keep prior data and skip this
            // branch so the panel doesn't flash empty on refetch.
            // Groups are waited for too, so a grouped category doesn't flash
            // flat for a frame before its headers arrive.
            const isLoadingTags = tagFilter
              ? allTagsData === undefined && isFetchingAllTags
              : (activeCategoryTags === undefined && isFetchingCategoryTags) ||
                (groupsSupported &&
                  activeCategoryGroups === undefined &&
                  isFetchingCategoryGroups);
            if (isLoadingTags) {
              if (activeViewMode === 'list') {
                return (
                  <div className="tag-list-view">
                    <SkeletonTheme baseColor="#202020" highlightColor="#444">
                      {Array.from({ length: 16 }).map((_, i) => (
                        <Skeleton
                          key={i}
                          height={28}
                          style={{ marginBottom: 4 }}
                        />
                      ))}
                    </SkeletonTheme>
                  </div>
                );
              }
              return (
                <div className="tags">
                  <SkeletonTheme baseColor="#202020" highlightColor="#444">
                    {Array.from({ length: 18 }).map((_, i) => (
                      <Skeleton key={i} height={60} />
                    ))}
                  </SkeletonTheme>
                </div>
              );
            }
            if (groupingActive) {
              return (
                <GroupedTagView
                  category={activeCategory}
                  tags={tags}
                  groups={activeCategoryGroups ?? []}
                  showHidden={showHiddenTagGroups}
                  viewMode={activeViewMode}
                  thumbnailShape={activeShape}
                  selectedTags={selectedTags}
                  isDisabled={isDisabled}
                  handleEditAction={setEditingTag}
                  onAddTagToGroup={setAddingTagInGroup}
                  onRenameGroup={(label) => setGroupModal({ label })}
                />
              );
            }
            if (activeViewMode === 'list') {
              return (
                <TagListView
                  tags={tags}
                  selectedTags={selectedTags}
                  isDisabled={isDisabled}
                  handleEditAction={setEditingTag}
                  disableReorder={disableReorder}
                />
              );
            }
            // Blended search view: when there are matches in the Suggested
            // category, render non-Suggested results as cards on top and
            // Suggested results as a compact list below. Both sections are
            // virtualized — `<Tag>` triggers an IPC preview fetch on mount,
            // so rendering all matches at once would saturate the IPC layer.
            if (tagFilter) {
              const suggestedTags = gridTags.filter(
                (t: Concept) => t.category === 'Suggested'
              );
              if (suggestedTags.length > 0) {
                const mainTags = gridTags.filter(
                  (t: Concept) => t.category !== 'Suggested'
                );
                return (
                  <div className="tags-blended">
                    {mainTags.length > 0 && (
                      <div className="tags-blended-cards">
                        <VirtualizedTagGrid
                          tags={mainTags}
                          selectedTags={selectedTags}
                          isDisabled={isDisabled}
                          handleEditAction={setEditingTag}
                          disableReorder={disableReorder}
                        />
                      </div>
                    )}
                    <div className="suggested-section">
                      <div className="suggested-heading">Suggested</div>
                      <TagListView
                        tags={suggestedTags}
                        selectedTags={selectedTags}
                        isDisabled={isDisabled}
                        handleEditAction={setEditingTag}
                        disableReorder={disableReorder}
                      />
                    </div>
                  </div>
                );
              }
            }
            // Searching with zero (non-person) tag matches: collapse the tag
            // grid entirely (return null) so the suggestions column can take
            // the full width instead of sitting beside an empty grid. Person
            // matches still render via the people strip.
            if (tagFilter && gridTags.length === 0) {
              return null;
            }
            // Virtualize whenever searching (results can be large and each
            // <Tag> mounts an IPC preview fetch), or when browsing a
            // category that exceeds the static threshold.
            if (tagFilter || gridTags.length > VIRTUALIZE_THRESHOLD) {
              return (
                <VirtualizedTagGrid
                  tags={gridTags}
                  selectedTags={selectedTags}
                  isDisabled={isDisabled}
                  handleEditAction={setEditingTag}
                  disableReorder={disableReorder}
                  thumbnailShape={activeShape}
                />
              );
            }
            return (
              <div
                className={activeShape === 'portrait' ? 'tags portrait' : 'tags'}
              >
                {tags.map((tag: Concept) => (
                  <Tag
                    isDisabled={isDisabled}
                    tags={tags}
                    tag={{
                      label: tag.label,
                      weight: tag.weight,
                      category: tag.category,
                    }}
                    active={selectedTags.includes(tag.label)}
                    handleEditAction={setEditingTag}
                    disableReorder={disableReorder}
                    key={tag.label}
                  />
                ))}
              </div>
            );
          })();

          const peopleEl =
            peopleMatches.length > 0 ? (
              <PeopleSearchResults
                names={peopleMatches.map((t: Concept) => t.label)}
                isDisabled={isDisabled}
              />
            ) : null;

          const showSuggestions = !!tagFilter;
          const hasResults = resultsEl !== null || peopleEl !== null;
          const wrapperClass = [
            'search-results',
            hasResults ? 'has-results' : 'no-results',
            showSuggestions ? 'has-suggestions' : '',
          ]
            .filter(Boolean)
            .join(' ');

          // The outer .search-results-container exists only to establish the
          // container-query context: a container query can style a container's
          // descendants but not the container element itself, so the
          // stacked⇄two-column switch must live on the inner .search-results.
          return (
            <div className="search-results-container">
              <div className={wrapperClass}>
                {hasResults && (
                  <div className="results-pane">
                    {peopleEl}
                    {resultsEl}
                  </div>
                )}
                {showSuggestions && (
                  <div className="suggestions-pane">
                    <SuggestionSections
                      text={tagFilter}
                      categories={categories ?? []}
                      onAdd={(predicate) =>
                        libraryService.send({
                          type: 'ADD_PREDICATE',
                          data: {
                            predicate: {
                              ...predicate,
                              join: filteringMode === 'OR' ? 'OR' : 'AND',
                            },
                          },
                        })
                      }
                    />
                    {/* Session filter-state history, in-flow with the other
                        type-ahead sections (it used to be a dropdown that
                        covered the updating results). Applying an entry (or
                        the base row) replaces the whole query, so the typed
                        text is cleared alongside. */}
                    <QueryHistorySection
                      query={query}
                      text={tagFilter}
                      history={filterHistory.history}
                      onApplyHistory={(entry) => {
                        filterHistory.onApplyHistory(entry);
                        setTagFilterInput('');
                        setTagFilter('');
                        debouncedSetTagFilter.current.cancel();
                      }}
                      baseLabel={filterHistory.baseLabel}
                      baseCount={filterHistory.baseCount}
                      onApplyBase={() => {
                        filterHistory.onApplyBase();
                        setTagFilterInput('');
                        setTagFilter('');
                        debouncedSetTagFilter.current.cancel();
                      }}
                    />
                  </div>
                )}
              </div>
            </div>
          );
        })()}
        </div>
      </div>
      {activeCategory && addingTag ? (
        <NewTagModal
          categoryLabel={activeCategory}
          allowGroups={groupsSupported}
          handleClose={() => setAddingTag(false)}
        />
      ) : null}
      {activeCategory && addingTagInGroup !== null ? (
        <NewTagModal
          categoryLabel={activeCategory}
          groupLabel={addingTagInGroup}
          allowGroups={groupsSupported}
          handleClose={() => setAddingTagInGroup(null)}
        />
      ) : null}
      {activeCategory && groupModal ? (
        <TagGroupModal
          categoryLabel={activeCategory}
          groups={activeCategoryGroups ?? []}
          currentValue={groupModal.label}
          handleClose={() => setGroupModal(null)}
        />
      ) : null}
      {addingPerson ? (
        <PersonEditModal
          person={null}
          people={[]}
          handleClose={() => setAddingPerson(false)}
        />
      ) : null}
      {addingCategory ? (
        <NewCategoryModal
          handleClose={() => setAddingCategory(false)}
          setCategory={setActiveCategory}
        />
      ) : null}
      {editingTag ? (() => {
        // The tag being edited may live outside the active category — in
        // search mode `activeCategory` is intentionally cleared, so fall back
        // to allTagsData to recover the tag's real category. That list is thin
        // (no descriptions), so the description below is only a head start:
        // NewTagModal fetches the authoritative value for the tag it opens on.
        // categoryLabel isn't used by the edit flow itself (only the create
        // flow consumes it for cache keys), but we pass the real category for
        // correctness.
        const editingTagConcept =
          (activeCategoryTags || []).find(
            (t: Concept) => t.label === editingTag
          ) ||
          (allTagsData || []).find(
            (t: Concept) => t.label === editingTag
          ) ||
          null;
        const editingCategoryLabel =
          editingTagConcept?.category || activeCategory || '';
        return (
          <NewTagModal
            categoryLabel={editingCategoryLabel}
            handleClose={() => setEditingTag(null)}
            currentValue={editingTag}
            currentDescription={editingTagConcept?.description || ''}
            groupLabel={editingTagConcept?.group ?? null}
            allowGroups={
              !!editingCategoryLabel &&
              !SYSTEM_CATEGORIES.has(editingCategoryLabel)
            }
          />
        );
      })() : null}
      {editingCategory ? (
        <NewCategoryModal
          handleClose={() => setEditingCategory(null)}
          setCategory={setActiveCategory}
          currentValue={editingCategory}
          currentDescription={
            categoriesByLabel[editingCategory]?.description || ''
          }
          currentTagViewMode={
            (categoriesByLabel[editingCategory]?.tagViewMode as TagViewMode) ||
            'card'
          }
          currentTagGrouping={
            categoriesByLabel[editingCategory]?.tagGrouping === 'off'
              ? 'off'
              : 'on'
          }
          currentThumbnailShape={
            categoriesByLabel[editingCategory]?.thumbnailShape === 'portrait'
              ? 'portrait'
              : 'landscape'
          }
        />
      ) : null}
      <Tooltip
        id="reset-query-tag"
        content={`Reset tag filter.`}
        place="right"
      />
      <Tooltip
        id="apply-tag-to-all"
        content={`Apply tag to all media in list view.`}
        place="right"
      />
      <Tooltip
        id="new-tag-group"
        content={`New tag group in this category.`}
        place="right"
      />
      <Tooltip id="toggle-tag-groups" place="right" />
      <Tooltip
        id="apply-tag-preview"
        content={`Update tag image when aplying tag.`}
        place="right"
      />
    </>
  );
}
