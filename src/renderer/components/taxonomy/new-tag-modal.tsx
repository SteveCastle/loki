import { useContext, useEffect, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import cancel from '../../../../assets/cancel.svg';
import useOnClickOutside from '../../hooks/useOnClickOutside';
import { invoke } from '../../platform';
import { GlobalStateContext } from '../../state';
import { TagGroup, sortGroups } from './tag-groups';
import TagConceptEditor from './tag-concept-editor';
import LinkedConcepts from './linked-concepts';
import type { ConceptMode, ConceptSelection } from '../../query/tag-concepts';

import './new-modal.css';

type CachedConcept = {
  label: string;
  category: string;
  weight: number;
  description?: string;
  thumbnail_path_600?: string | null;
  group?: string | null;
};

type Props = {
  categoryLabel: string;
  handleClose: () => void;
  currentValue?: string;
  currentDescription?: string;
  // The group the tag starts in: the tag's current group when editing, or
  // the header whose "+" opened a create. Absent = ungrouped.
  groupLabel?: string | null;
  // False for the machine-managed categories (Suggested, People, Duplicates),
  // which have no groups: the Group field is hidden.
  allowGroups?: boolean;
};

// Group <select> values that aren't group names. NUL can't be typed into a
// group name, so these never collide with a real one.
const NO_GROUP = '\u0000none';
const NEW_GROUP = '\u0000new';

export default function NewTagModal({
  categoryLabel,
  handleClose,
  currentValue = '',
  currentDescription = '',
  groupLabel = null,
  allowGroups = true,
}: Props) {
  const [newLabel, setNewLabel] = useState<string>(currentValue);
  const [groupChoice, setGroupChoice] = useState<string>(
    groupLabel || NO_GROUP
  );
  const [newGroupName, setNewGroupName] = useState('');
  const groupTouched = useRef(false);
  const [description, setDescription] = useState<string>(currentDescription);
  const [training, setTraining] = useState(false);
  const [mode, setMode] = useState<ConceptMode>('video');
  const [drafts, setDrafts] = useState<Partial<Record<ConceptMode, ConceptSelection>>>({});
  const ref = useRef(null);
  useOnClickOutside(ref, () => {
    if (!training) handleClose();
  });
  const queryClient = useQueryClient();
  const { libraryService } = useContext(GlobalStateContext);
  const isEditing = Boolean(currentValue);

  // The all-tags list is deliberately thin (label/category/weight only — see
  // loadAllTags in src/main/taxonomy.ts), so descriptions are fetched one tag
  // at a time. Without this, opening Edit on a tag that HAS a description shows
  // an empty box — the existing note is invisible and uneditable. That was
  // already the case in web mode, where the server's tags endpoint never
  // returned the field; both platforms now fetch it the same way.
  type TagDetail = {
    description?: string;
    category?: string;
    group?: string | null;
  } | null;
  const { data: tagDetail } = useQuery<TagDetail, Error>(
    ['taxonomy', 'tag-detail', currentValue],
    async () => (await invoke('get-tag', [currentValue])) as TagDetail,
    { enabled: isEditing, staleTime: Infinity }
  );

  // Groups belong to the tag's own category, which (opened from search
  // results) the caller may only have guessed; the fetched detail is exact.
  const groupCategory = tagDetail?.category || categoryLabel;
  const { data: categoryGroups } = useQuery<TagGroup[], Error>(
    ['taxonomy', 'tag-groups-for-modal', groupCategory],
    async () => {
      const result = await invoke('load-tag-groups', [groupCategory]);
      return Array.isArray(result) ? sortGroups(result as TagGroup[]) : [];
    },
    { enabled: allowGroups && !!groupCategory, staleTime: 0 }
  );
  const groups = categoryGroups ?? [];

  // The description currently stored for this tag: the baseline the save
  // compares against, so an untouched box never issues a write. Seeded with
  // whatever the caller already knew, then replaced by the fetched value.
  const [savedDescription, setSavedDescription] =
    useState<string>(currentDescription);
  const descriptionTouched = useRef(false);

  useEffect(() => {
    const fetched = tagDetail?.description;
    if (typeof fetched !== 'string') return;
    setSavedDescription(fetched);
    // Don't clobber edits the user made while the fetch was in flight.
    if (!descriptionTouched.current) setDescription(fetched);
  }, [tagDetail]);

  // The group stored for this tag: the baseline for "did the group change".
  const [savedGroup, setSavedGroup] = useState<string | null>(
    isEditing ? groupLabel : null
  );
  useEffect(() => {
    if (!tagDetail || tagDetail.group === undefined) return;
    setSavedGroup(tagDetail.group || null);
    if (!groupTouched.current) setGroupChoice(tagDetail.group || NO_GROUP);
  }, [tagDetail]);

  const creatingGroup = groupChoice === NEW_GROUP;
  const newGroupTrimmed = newGroupName.trim();
  // The group the tag should end up in, or null for ungrouped. A "new" group
  // whose name already exists just reuses that group.
  const targetGroup: string | null = creatingGroup
    ? newGroupTrimmed || null
    : groupChoice === NO_GROUP
    ? null
    : groupChoice;
  const canSubmit =
    newLabel.trim().length > 0 && (!creatingGroup || newGroupTrimmed !== '');

  // Creates the new group if one was named, then files the tag under the
  // target group when it differs from where the tag already is.
  async function applyGroup(tagLabel: string, from: string | null) {
    if (!allowGroups) return;
    if (
      creatingGroup &&
      newGroupTrimmed &&
      !groups.some((g) => g.label === newGroupTrimmed)
    ) {
      await invoke('create-tag-group', [groupCategory, newGroupTrimmed]);
    }
    if (targetGroup !== from) {
      await invoke('set-tag-group', [tagLabel, targetGroup]);
    }
  }

  function handleSubmit() {
    if (!canSubmit) return;
    async function submit() {
      if (isEditing) {
        try {
          if (newLabel !== currentValue) {
            await invoke('rename-tag', [currentValue, newLabel]);
          }
          if (description !== savedDescription) {
            await invoke('update-tag-description', [newLabel, description]);
          }
          await applyGroup(newLabel, savedGroup);
          setNewLabel('');
          handleClose();
          queryClient.invalidateQueries({ queryKey: ['taxonomy'] });
          queryClient.invalidateQueries({ queryKey: ['metadata'] });
        } catch (err) {
          console.error('[new-tag-modal] edit failed', err);
          libraryService.send({
            type: 'ADD_TOAST',
            data: {
              type: 'error',
              title: 'Failed to update tag',
              message: String(err),
            },
          });
        }
        return;
      }

      // Optimistic create. Targets:
      //   - ['taxonomy', 'category-tags', categoryLabel, ...]  (active panel)
      //   - ['taxonomy', 'all-tags', ...]                      (search index)
      // Snapshot both so we can roll back on failure.
      const tagsSnapshot = queryClient.getQueriesData<CachedConcept[]>({
        queryKey: ['taxonomy', 'category-tags', categoryLabel],
      });
      const allSnapshot = queryClient.getQueriesData<CachedConcept[]>({
        queryKey: ['taxonomy', 'all-tags'],
      });

      const buildNewTag = (existing: CachedConcept[]): CachedConcept => {
        const maxWeight = existing.reduce(
          (m, t) => Math.max(m, t.weight ?? 0),
          0
        );
        return {
          label: newLabel,
          category: categoryLabel,
          weight: maxWeight + 1,
          description,
          thumbnail_path_600: null,
          // A brand-new group isn't in the groups cache yet; until the
          // refetch the tag shows as Ungrouped rather than nowhere.
          group: creatingGroup ? null : targetGroup,
        };
      };

      queryClient.setQueriesData<CachedConcept[]>(
        { queryKey: ['taxonomy', 'category-tags', categoryLabel] },
        (old) => {
          if (!old) return old;
          return [...old, buildNewTag(old)];
        }
      );
      queryClient.setQueriesData<CachedConcept[]>(
        { queryKey: ['taxonomy', 'all-tags'] },
        (old) => {
          if (!old) return old;
          // Thin shape — this cache entry never carries description/thumbnail.
          const { label, category, weight } = buildNewTag(old);
          return [...old, { label, category, weight }];
        }
      );

      const submittedLabel = newLabel;
      setNewLabel('');
      handleClose();

      try {
        await invoke('create-tag', [submittedLabel, categoryLabel, 0]);
        await applyGroup(submittedLabel, null);
        if (description) {
          await invoke('update-tag-description', [submittedLabel, description]);
        }
        queryClient.invalidateQueries({ queryKey: ['taxonomy'] });
        queryClient.invalidateQueries({ queryKey: ['metadata'] });
      } catch (err) {
        console.error('[new-tag-modal] create failed', err);
        for (const [key, value] of tagsSnapshot) {
          queryClient.setQueryData(key, value);
        }
        for (const [key, value] of allSnapshot) {
          queryClient.setQueryData(key, value);
        }
        libraryService.send({
          type: 'ADD_TOAST',
          data: {
            type: 'error',
            title: 'Failed to create tag',
            message: String(err),
          },
        });
      }
    }
    submit();
  }

  async function handleApplyElo() {
    try {
      const result = await invoke('apply-elo-ordering', [currentValue]);
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'success',
          title: `Reordered ${(result as any).count} items by ELO ranking`,
        },
      });
      libraryService.send({ type: 'SORTED_WEIGHTS' });
      queryClient.invalidateQueries({ queryKey: ['taxonomy'] });
      queryClient.invalidateQueries({ queryKey: ['metadata'] });
    } catch (e) {
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Failed to apply ELO ordering',
          message: String(e),
        },
      });
    }
  }

  async function handleConsolidateFiles() {
    try {
      const targetDir = await invoke('select-directory', [undefined]);
      if (!targetDir) return;

      const result = await invoke('consolidate-tag-files', [
        currentValue,
        targetDir,
      ]);
      const { copied, errors } = result as any;
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: errors > 0 ? 'error' : 'success',
          title: `Copied ${copied} files to ${targetDir}`,
          message: errors > 0 ? `${errors} files failed to copy` : undefined,
        },
      });
      queryClient.invalidateQueries({ queryKey: ['taxonomy'] });
      queryClient.invalidateQueries({ queryKey: ['metadata'] });
    } catch (e) {
      libraryService.send({
        type: 'ADD_TOAST',
        data: {
          type: 'error',
          title: 'Failed to consolidate files',
          message: String(e),
        },
      });
    }
  }

  if (training) {
    return (
      <div className="ts-backdrop" ref={ref}>
        <TagConceptEditor
          key={mode}
          label={currentValue}
          mode={mode}
          onMode={setMode}
          draft={drafts[mode]}
          setDraft={(draft) => setDrafts((prev) => ({ ...prev, [mode]: draft }))}
          onBack={() => setTraining(false)}
        />
      </div>
    );
  }

  return (
    <div className="input-modal">
      <div className="input-modal-content tag-settings" ref={ref}>
        <div className="input-modal-header">
          <div className="input-modal-title">
            {isEditing ? 'Edit Tag' : 'New Tag'}
          </div>
          <div
            className="input-modal-close"
            onClick={() => {
              setNewLabel('');
              handleClose();
            }}
          >
            <img src={cancel} />
          </div>
        </div>

        <div className="input-modal-properties">
          <label>Name</label>
          <input
            autoFocus
            type="text"
            onChange={(e) => {
              e.stopPropagation();
              setNewLabel(e.currentTarget.value);
            }}
            value={newLabel}
            onKeyDown={(e) => {
              e.stopPropagation();
              if (e.key === 'Enter') {
                handleSubmit();
              }
            }}
          />
          <label>Description</label>
          <textarea
            value={description}
            onChange={(e) => {
              e.stopPropagation();
              descriptionTouched.current = true;
              setDescription(e.currentTarget.value);
            }}
            onKeyDown={(e) => {
              e.stopPropagation();
            }}
            placeholder="Optional notes about this tag..."
          />
          {allowGroups && (
            <>
              <label>Group</label>
              <select
                className="input-modal-select"
                value={groupChoice}
                onChange={(e) => {
                  groupTouched.current = true;
                  setGroupChoice(e.currentTarget.value);
                }}
                onKeyDown={(e) => e.stopPropagation()}
              >
                <option value={NO_GROUP}>No group</option>
                {groups.map((g) => (
                  <option key={g.label} value={g.label}>
                    {g.label}
                  </option>
                ))}
                {/* The tag's group before the groups list has loaded. */}
                {groupChoice !== NO_GROUP &&
                  groupChoice !== NEW_GROUP &&
                  !groups.some((g) => g.label === groupChoice) && (
                    <option value={groupChoice}>{groupChoice}</option>
                  )}
                <option value={NEW_GROUP}>New group…</option>
              </select>
              {creatingGroup && (
                <input
                  autoFocus
                  type="text"
                  placeholder="New group name"
                  value={newGroupName}
                  onChange={(e) => {
                    e.stopPropagation();
                    setNewGroupName(e.currentTarget.value);
                  }}
                  onKeyDown={(e) => {
                    e.stopPropagation();
                    if (e.key === 'Enter') handleSubmit();
                  }}
                />
              )}
            </>
          )}
        </div>

        {isEditing && (
          <>
            <div className="input-modal-divider" />
            <LinkedConcepts
              label={currentValue}
              onTrain={(target) => {
                if (target) setMode(target);
                setTraining(true);
              }}
              onChange={(target, phrase) => {
                setDrafts((prev) => {
                  const draft = prev[target];
                  return {
                    ...prev,
                    [target]: draft && phrase ? { ...draft, phrase } : undefined,
                  };
                });
              }}
            />
            <div className="input-modal-divider" />
            <div className="input-modal-actions">
              <div className="input-modal-actions-label">Actions</div>
              <div className="action-row">
                <div className="action-row-text">
                  <div className="action-row-title">
                    Apply ELO as custom order
                  </div>
                  <div className="action-row-description">
                    Seed custom sort weights from Battle Mode ELO rankings
                  </div>
                </div>
                <button onClick={handleApplyElo}>Apply</button>
              </div>
              <div className="action-row">
                <div className="action-row-text">
                  <div className="action-row-title">
                    Consolidate files to directory
                  </div>
                  <div className="action-row-description">
                    Copy tagged files into a chosen folder and update references
                  </div>
                </div>
                <button onClick={handleConsolidateFiles}>Choose...</button>
              </div>
            </div>
          </>
        )}

        <div className="input-modal-divider" />
        <div className="input-modal-footer">
          <button
            className="btn-cancel"
            onClick={() => {
              setNewLabel('');
              handleClose();
            }}
          >
            Cancel
          </button>
          <button
            className="btn-save"
            onClick={handleSubmit}
            disabled={!canSubmit}
          >
            {isEditing ? 'Save' : 'Create'}
          </button>
        </div>
      </div>
    </div>
  );
}
