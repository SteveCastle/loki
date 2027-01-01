import { useContext, memo, useRef, useEffect, useState } from 'react';
import { useSelector } from '@xstate/react';
import {
  invoke,
  isElectron,
  mediaServerBase,
  mediaServerConfigured,
} from '../../platform';
import { GlobalStateContext, Item } from '../../state';
import { uniqueId } from 'lodash';
import { displayTagLabel } from '../../tag-display';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import './tags.css';
import TimestampTooltip from './timestamp-tooltip';
import GenerateTags from './generate-tags';
import { CheckIcon, CopyIcon } from './section-action-icons';
import {
  usePeople,
  PersonEditModal,
  Person,
} from '../taxonomy/people-grid';

type Tag = {
  tag_label: string;
  category_label?: string;
  weight?: number;
  time_stamp: number;
};

type Metadata = {
  path: string;
  tags: Tag[];
};
const loadTagsByMediaPath = (media: Item) => async (): Promise<Metadata> => {
  let metadata: any;
  metadata = await invoke(
    'load-tags-by-media-path',
    [media]
  );

  metadata = metadata || { path: media.path, tags: [] };
  return metadata as Metadata;
};

// Removing a person's tag from an item means "this person is not in this
// item": their faces on it must leave the group too (veto + cannot-links on
// the server, so clustering can't put them back). In web mode the assignment
// DELETE endpoint does this itself; Electron's delete goes straight to SQLite
// via IPC, so the face discard needs this explicit server call.
const rejectPersonFaces = async (
  path: string,
  personName: string,
  authToken: string | null
) => {
  const res = await fetch(`${mediaServerBase}/api/media/reject-person`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
    },
    credentials: 'include',
    body: JSON.stringify({ path, name: personName }),
  });
  // 404 = tag label isn't a person (or already gone) — nothing to discard.
  if (!res.ok && res.status !== 404) {
    throw new Error((await res.text()) || `HTTP ${res.status}`);
  }
};

const updateTimestamp = async ({ 
  path, 
  tagLabel, 
  oldTimestamp, 
  newTimestamp 
}: { 
  path: string; 
  tagLabel: string; 
  oldTimestamp: number; 
  newTimestamp: number; 
}) => {
  await invoke('update-timestamp', [path, tagLabel, oldTimestamp, newTimestamp]);
};

const removeTimestamp = async ({ 
  path, 
  tagLabel, 
  timestamp 
}: { 
  path: string; 
  tagLabel: string; 
  timestamp: number; 
}) => {
  console.log('Frontend: removing timestamp', { path, tagLabel, timestamp });
  await invoke('remove-timestamp', [path, tagLabel, timestamp]);
};

interface Props {
  item: Item;
  enableTagGeneration?: boolean;
}

// Copies the item's tags as one comma-separated line (each tag once, as shown).
function CopyTags({ labels }: { labels: string[] }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return undefined;
    const t = setTimeout(() => setCopied(false), 1500);
    return () => clearTimeout(t);
  }, [copied]);
  return (
    <div className="section-action">
      <button
        type="button"
        className="section-action-pill"
        title="Copy all tags, comma-separated"
        onClick={async () => {
          try {
            await navigator.clipboard.writeText(Array.from(new Set(labels)).join(', '));
            setCopied(true);
          } catch (err) {
            console.error('Failed to copy tags: ', err);
          }
        }}
      >
        {copied ? <CheckIcon /> : <CopyIcon />}
        <span>{copied ? 'Copied' : 'Copy'}</span>
      </button>
    </div>
  );
}


function Tags({ item, enableTagGeneration = false }: Props) {
  const { libraryService } = useContext(GlobalStateContext);
  const queryClient = useQueryClient();
  const containerRef = useRef<HTMLDivElement>(null);
  const [isVisible, setIsVisible] = useState(enableTagGeneration); // Always visible for metadata panel
  const [confirmingKey, setConfirmingKey] = useState<string | null>(null);
  // Person behind an open settings modal (rename/merge/delete), reached via
  // the 👤 icon on a People chip. The people list is the shared cache from
  // usePeople — one fetch serves every Tags mount; when it's unavailable
  // (no media server) the icon stays decorative.
  const [editingPerson, setEditingPerson] = useState<Person | null>(null);
  const { data: people } = usePeople(isVisible);
  const canWrite = useSelector(
    libraryService,
    (state) => state.context.canWrite
  );
  const authToken = useSelector(
    libraryService,
    (state) => state.context.authToken
  );
  const hidePeopleTags = useSelector(
    libraryService,
    (state) => state.context.settings.hidePeopleTags
  );
  const hideSuggestedTags = useSelector(
    libraryService,
    (state) => state.context.settings.hideSuggestedTags
  );
  const queryTags = useSelector(
    libraryService,
    (state) => (state.context.dbQuery?.tags as string[] | undefined) ?? []
  );
  
  // Reset visibility when item changes (for detail views)
  useEffect(() => {
    if (!enableTagGeneration) {
      setIsVisible(false);
    }
  }, [item.path, enableTagGeneration]);
  
  // For detail views, use intersection observer to only load when visible
  useEffect(() => {
    if (enableTagGeneration) return; // Skip for metadata panel
    
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setIsVisible(true);
          observer.disconnect(); // Only load once when first visible
        }
      },
      { threshold: 0.1, rootMargin: '50px' } // Load slightly before visible
    );
    
    if (containerRef.current) {
      observer.observe(containerRef.current);
    }
    
    return () => observer.disconnect();
  }, [enableTagGeneration, isVisible]); // Re-observe when visibility resets
  
  const { data, error, isLoading } = useQuery<Metadata, Error>({
    queryKey: ['tags-by-path', item.path],
    queryFn: loadTagsByMediaPath(item),
    retry: true,
    enabled: isVisible, // Only run query when visible
    staleTime: enableTagGeneration ? 0 : 5 * 60 * 1000, // 5 minutes for detail views
    cacheTime: enableTagGeneration ? 5 * 60 * 1000 : 10 * 60 * 1000, // Longer cache for detail views
  });

  const { mutate } = useMutation({
    mutationFn: async (vars: { path: string; tag: Tag }) => {
      // This button removes one chip. A whole-file chip (0 or legacy
      // NULL) must leave this label's timestamped assignments intact.
      const result = await invoke('delete-assignment', [
        vars.path,
        { ...vars.tag, exactTimestamp: true },
      ]);
      // Electron only: web mode's DELETE /api/assignments discards the faces
      // server-side already. Best-effort — the tag is gone either way, but
      // surface a failure so a still-grouped face isn't a silent surprise.
      if (
        isElectron &&
        mediaServerConfigured &&
        vars.tag.category_label === 'People' &&
        !result?.hasRemaining
      ) {
        try {
          await rejectPersonFaces(vars.path, vars.tag.tag_label, authToken);
        } catch (err) {
          libraryService.send({
            type: 'ADD_TOAST',
            data: {
              type: 'error',
              title: 'Face not discarded from group',
              message: `The tag was removed, but discarding the face from “${displayTagLabel(
                vars.tag.tag_label
              )}” failed: ${String(err)}`,
            },
          });
        }
      }
    },
    onSuccess: (_, { path }) => {
      libraryService.send({ type: 'DELETED_ASSIGNMENT' });
      queryClient.invalidateQueries({
        queryKey: ['tags-by-path', path],
      });
      queryClient.invalidateQueries({ queryKey: ['tags-by-path', 'selection'] });
      queryClient.invalidateQueries({ queryKey: ['metadata'] });
      // Face counts in the People grid change when faces are discarded.
      queryClient.invalidateQueries({ queryKey: ['taxonomy'] });
    },
  });

  const { mutate: mutateUpdateTimestamp } = useMutation({
    mutationFn: updateTimestamp,
    onSuccess: () => {
      queryClient.invalidateQueries({
        queryKey: ['tags-by-path', item.path],
      });
      queryClient.invalidateQueries({ queryKey: ['metadata'] });
    },
  });

  const { mutate: mutateRemoveTimestamp } = useMutation({
    mutationFn: removeTimestamp,
    onSuccess: () => {
      console.log('Remove timestamp success, invalidating queries...');
      queryClient.invalidateQueries({
        queryKey: ['tags-by-path', item.path],
      });
      queryClient.invalidateQueries({ queryKey: ['metadata'] });
    },
    onError: (error) => {
      console.error('Remove timestamp error:', error);
    },
  });

  if (!isVisible) {
    return <div ref={containerRef} className={`Tags`} style={{ minHeight: '20px' }} />;
  }
  
  if (isLoading || !data) return <div ref={containerRef} className={`Tags`} />;
  if (error) return <div ref={containerRef} className={`Tags`}><p>{error.message}</p></div>;
  const visibleTags = (data.tags || []).filter((tag) => {
    if (enableTagGeneration) return true;
    // Both buckets are AI-generated, but each has its own toggle: Suggested
    // comes from the auto-tagger, People from face clustering.
    if (hideSuggestedTags && tag.category_label === 'Suggested') {
      return false;
    }
    if (hidePeopleTags && tag.category_label === 'People') {
      return false;
    }
    return true;
  });
  return (
    <div ref={containerRef} className={`Tags`}>
      <ul>
        {visibleTags
          .map((tag, idx) => {
            const liKey = `${tag.tag_label}-${tag.time_stamp || 0}-${idx}`;
            const isSelected = queryTags.includes(tag.tag_label);
            const isConfirming = confirmingKey === liKey;
            // People tags come from face clustering, not hand tagging — mark
            // them with a subtle person glyph + tint so they read as clusters.
            const isPersonTag = tag.category_label === 'People';
            const className = [
              isSelected ? 'selected' : '',
              isConfirming ? 'confirming' : '',
              isPersonTag ? 'person-tag' : '',
            ]
              .filter(Boolean)
              .join(' ');
            return (
              <li
                key={liKey}
                className={className || undefined}
                onClick={() => {
                  if (isConfirming) return; // Don't navigate while confirming
                  libraryService.send({
                    type: 'SET_QUERY_TAG',
                    data: { tag: tag.tag_label },
                  });
                }}
              >
                {tag.time_stamp ? (
                  <>
                    <span
                      data-tooltip-id={`tooltip-${tag.tag_label}-${tag.time_stamp}-${idx}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        libraryService.send('SET_VIDEO_TIME', {
                          timeStamp: tag.time_stamp,
                          eventId: uniqueId(),
                        });
                      }}
                    >
                      🕑
                    </span>
                    <TimestampTooltip
                      id={`tooltip-${tag.tag_label}-${tag.time_stamp}-${idx}`}
                      timestamp={tag.time_stamp}
                      canEdit={canWrite}
                      onEdit={(newTimestamp) => {
                        console.log('Editing timestamp:', { 
                          path: item.path, 
                          tagLabel: tag.tag_label, 
                          oldTimestamp: tag.time_stamp, 
                          newTimestamp 
                        });
                        mutateUpdateTimestamp({
                          path: item.path,
                          tagLabel: tag.tag_label,
                          oldTimestamp: tag.time_stamp,
                          newTimestamp,
                        });
                      }}
                      onRemove={() => {
                        console.log('Removing timestamp:', { 
                          path: item.path, 
                          tagLabel: tag.tag_label, 
                          timestamp: tag.time_stamp 
                        });
                        mutateRemoveTimestamp({
                          path: item.path,
                          tagLabel: tag.tag_label,
                          timestamp: tag.time_stamp,
                        });
                      }}
                    />
                  </>
                ) : null}
                <span>
                  {isPersonTag &&
                    (() => {
                      const person = (people ?? []).find(
                        (p) => p.name === tag.tag_label
                      );
                      // With the person resolved the glyph becomes the door to
                      // their settings — name an "Unknown #N" right from the
                      // chip. Without it (list loading / server away) it stays
                      // the decorative cluster marker.
                      return (
                        <button
                          type="button"
                          className="person-tag-icon"
                          disabled={!person || !canWrite}
                          title={
                            person
                              ? 'Open person settings — name, merge, or delete this group'
                              : 'Face cluster (People)'
                          }
                          aria-label={
                            person
                              ? `Edit person ${displayTagLabel(tag.tag_label)}`
                              : undefined
                          }
                          onClick={(e) => {
                            e.stopPropagation();
                            if (person && canWrite) setEditingPerson(person);
                          }}
                        >
                          👤
                        </button>
                      );
                    })()}
                  {displayTagLabel(tag.tag_label)}
                </span>
                {!canWrite ? null : isConfirming ? (
                  <span className="confirm-actions">
                    <button
                      className="confirm"
                      title="Confirm remove"
                      onClick={(e) => {
                        e.stopPropagation();
                        setConfirmingKey(null);
                        mutate({ path: item.path, tag });
                      }}
                    >
                      ✓
                    </button>
                    <button
                      className="cancel"
                      title="Cancel"
                      onClick={(e) => {
                        e.stopPropagation();
                        setConfirmingKey(null);
                      }}
                    >
                      ✕
                    </button>
                  </span>
                ) : (
                  <button
                    title="Remove tag"
                    onClick={(e) => {
                      e.stopPropagation();
                      setConfirmingKey(liKey);
                    }}
                  >
                    ❌
                  </button>
                )}
              </li>
            );
          })}
        {item.elo && <li>{item.elo.toFixed(0)}</li>}
      </ul>
      {enableTagGeneration && (
        <div className="tags-actions">
          {visibleTags.length > 0 && <CopyTags labels={visibleTags.map((t) => displayTagLabel(t.tag_label))} />}
          {canWrite && <GenerateTags path={item.path} />}
        </div>
      )}
      {editingPerson && (
        <PersonEditModal
          person={editingPerson}
          people={people ?? []}
          handleClose={() => setEditingPerson(null)}
        />
      )}
    </div>
  );
}

export default memo(Tags, (prevProps, nextProps) => {
  return prevProps.item.path === nextProps.item.path && 
         prevProps.enableTagGeneration === nextProps.enableTagGeneration;
});
