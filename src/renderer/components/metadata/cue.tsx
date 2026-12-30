import { useContext, useEffect, useRef, useState } from 'react';
import { useSelector } from '@xstate/react';
import { useQueryClient } from '@tanstack/react-query';
import { transcript } from '../../platform';
import { GlobalStateContext } from '../../state';
import { VttCue } from 'main/parse-vtt';
import { uniqueId } from 'xstate/lib/utils';
import { convertVTTTimestampToSeconds } from './timed-transcript';
export { convertVTTTimestampToSeconds };

type Props = {
  cue: VttCue;
  cueIndex: number;
  mediaPath: string;
  readOnly?: boolean;
  setScrollTop: (scrollTop: number) => void;
  followVideoTime?: boolean;
  /** Substring to highlight within the cue text. Empty string disables. */
  searchQuery?: string;
  /** Whether this cue is the active search match (extra-bright highlight). */
  isCurrentMatch?: boolean;
  /**
   * If true, mount this cue in edit mode. Used by the parent to focus a
   * freshly-inserted cue. Only the initial render reads this value;
   * subsequent prop changes don't toggle the local edit state.
   */
  autoEdit?: boolean;
};

/**
 * Wrap every case-insensitive occurrence of `query` in `text` with a
 * <mark> element so the search hits stand out. Returns plain text when
 * the query is empty.
 */
function highlightMatches(
  text: string,
  query: string,
  isCurrent: boolean
): React.ReactNode {
  if (!query) return text;
  const parts: React.ReactNode[] = [];
  const lowerText = text.toLowerCase();
  const lowerQuery = query.toLowerCase();
  let i = 0;
  let key = 0;
  while (i < text.length) {
    const idx = lowerText.indexOf(lowerQuery, i);
    if (idx === -1) {
      parts.push(text.slice(i));
      break;
    }
    if (idx > i) parts.push(text.slice(i, idx));
    parts.push(
      <mark
        key={`m-${key++}`}
        className={`transcript-match${isCurrent ? ' current' : ''}`}
      >
        {text.slice(idx, idx + query.length)}
      </mark>
    );
    i = idx + query.length;
  }
  return <>{parts}</>;
}

function usePrevious<T>(value: T): T {
  // The ref object is a generic container whose current property is mutable ...
  // ... and can hold any value, similar to an instance property on a class
  const ref: any = useRef<T>();
  // Store current value in ref
  useEffect(() => {
    ref.current = value;
  }, [value]); // Only re-run if value changes
  // Return previous value (happens before update in useEffect above)
  return ref.current;
}

export function Cue({
  cue,
  cueIndex,
  mediaPath,
  readOnly = false,
  setScrollTop,
  followVideoTime = false,
  searchQuery = '',
  isCurrentMatch = false,
  autoEdit = false,
}: Props) {
  const { libraryService } = useContext(GlobalStateContext);
  const queryClient = useQueryClient();
  const { actualVideoTime } = useSelector(
    libraryService,
    (state) => state.context.videoPlayer
  );

  const [isEditing, setIsEditing] = useState(autoEdit && !readOnly);
  const [editStartTime, setEditStartTime] = useState(cue.startTime);
  const [editEndTime, setEditEndTime] = useState(cue.endTime);
  const [editText, setEditText] = useState(cue.text);
  const [isSaving, setIsSaving] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);

  const startTimeInSeconds = convertVTTTimestampToSeconds(cue.startTime);
  const endTimeInSeconds = convertVTTTimestampToSeconds(cue.endTime);
  const isActive =
    actualVideoTime >= startTimeInSeconds && actualVideoTime < endTimeInSeconds;
  const previousIsActive = usePrevious(isActive);
  const ref = useRef<HTMLLIElement>(null);
  const textAreaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (isActive && !previousIsActive && ref.current && followVideoTime) {
      setScrollTop(ref.current.offsetTop);
    }
  }, [actualVideoTime, followVideoTime]);

  useEffect(() => {
    if (isEditing && textAreaRef.current) {
      textAreaRef.current.focus();
      textAreaRef.current.setSelectionRange(
        textAreaRef.current.value.length,
        textAreaRef.current.value.length
      );
    }
  }, [isEditing]);

  const handleSave = async () => {
    if (isSaving || readOnly) return;

    setIsSaving(true);
    try {
      await transcript.modifyTranscript({
        mediaPath,
        cueIndex,
        startTime: editStartTime !== cue.startTime ? editStartTime : undefined,
        endTime: editEndTime !== cue.endTime ? editEndTime : undefined,
        text: editText !== cue.text ? editText : undefined,
      });

      // Invalidate the transcript query to refresh the data
      queryClient.invalidateQueries({ queryKey: ['transcript', mediaPath] });

      setIsEditing(false);
    } catch (error) {
      console.error('Failed to save transcript changes:', error);
    } finally {
      setIsSaving(false);
    }
  };

  const handleCancel = () => {
    setEditStartTime(cue.startTime);
    setEditEndTime(cue.endTime);
    setEditText(cue.text);
    setIsEditing(false);
  };

  const handleDelete = async (e: React.MouseEvent) => {
    e.stopPropagation();
    if (isDeleting || readOnly) return;
    setIsDeleting(true);
    try {
      await transcript.deleteTranscriptCue({ mediaPath, cueIndex });
      queryClient.invalidateQueries({ queryKey: ['transcript', mediaPath] });
    } catch (err) {
      console.error('Failed to delete cue:', err);
      setIsDeleting(false);
    }
  };

  const handleDoubleClick = () => {
    if (isEditing || readOnly) return;
    setEditStartTime(cue.startTime);
    setEditEndTime(cue.endTime);
    setEditText(cue.text);
    setIsEditing(true);
  };

  const handleTextKeyDown = (e: React.KeyboardEvent) => {
    // Stop event bubbling to prevent hotkey system from capturing
    e.stopPropagation();

    if (e.key === 'Enter' && !e.shiftKey) {
      // Enter saves; Shift+Enter still inserts a newline.
      e.preventDefault();
      handleSave();
    } else if (e.key === 'Escape') {
      e.preventDefault();
      handleCancel();
    }
  };

  const handleTimeKeyDown = (e: React.KeyboardEvent) => {
    // Stop event bubbling to prevent hotkey system from capturing
    e.stopPropagation();

    if (e.key === 'Enter') {
      e.preventDefault();
      handleSave();
    } else if (e.key === 'Escape') {
      e.preventDefault();
      handleCancel();
    }
  };

  const handleInputChange = (
    e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>
  ) => {
    // Stop event bubbling to prevent any interference
    e.stopPropagation();
  };

  const handleCueClick = () => {
    if (!isEditing) {
      const timeStamp = convertVTTTimestampToSeconds(cue.startTime);
      libraryService.send('SET_VIDEO_TIME', {
        timeStamp,
        eventId: uniqueId(),
      });
    }
  };

  return (
    <li
      ref={ref}
      data-cue-index={cueIndex}
      className={[
        'cue-container',
        isActive ? 'active' : '',
        isEditing ? 'editing' : '',
        isCurrentMatch ? 'current-match' : '',
      ].join(' ')}
    >
      <div
        className="cue"
        onClick={handleCueClick}
        onDoubleClick={readOnly ? undefined : handleDoubleClick}
      >
        <div className="cue-header">
          <div className="timestamps">
            {isEditing ? (
              <>
                <input
                  type="text"
                  className="time-input start-time"
                  value={editStartTime}
                  onChange={(e) => {
                    handleInputChange(e);
                    setEditStartTime(e.target.value);
                  }}
                  onKeyDown={handleTimeKeyDown}
                  placeholder="00:00:00.000"
                />
                <span className="time-separator">→</span>
                <input
                  type="text"
                  className="time-input end-time"
                  value={editEndTime}
                  onChange={(e) => {
                    handleInputChange(e);
                    setEditEndTime(e.target.value);
                  }}
                  onKeyDown={handleTimeKeyDown}
                  placeholder="00:00:00.000"
                />
              </>
            ) : (
              <>
                <span className="start-time">{cue.startTime}</span>
                <span className="time-separator">→</span>
                <span className="end-time">{cue.endTime}</span>
              </>
            )}
          </div>
          {isEditing && (
            <div className="edit-actions">
              <button
                className="save-btn"
                onClick={handleSave}
                disabled={isSaving}
                title="Save (Enter; Shift+Enter for newline)"
              >
                {isSaving ? '⟳' : '✓'}
              </button>
              <button
                className="cancel-btn"
                onClick={handleCancel}
                title="Cancel (Escape)"
              >
                ✕
              </button>
            </div>
          )}
        </div>
        <div className="cue-content">
          {isEditing ? (
            <textarea
              ref={textAreaRef}
              className="text-input"
              value={editText}
              onChange={(e) => {
                handleInputChange(e);
                setEditText(e.target.value);
              }}
              onKeyDown={handleTextKeyDown}
              placeholder="Transcript text..."
              rows={Math.max(2, editText.split('\n').length)}
            />
          ) : (
            <div className="text-display">
              {highlightMatches(cue.text, searchQuery, isCurrentMatch)}
            </div>
          )}
        </div>
      </div>
      {!isEditing && !readOnly && (
        <>
          <button
            type="button"
            className="cue-delete-btn"
            onClick={handleDelete}
            disabled={isDeleting}
            aria-label="Delete cue"
            title="Delete cue"
          >
            ✕
          </button>
          <div className="edit-hint">Double-click to edit</div>
        </>
      )}
    </li>
  );
}
