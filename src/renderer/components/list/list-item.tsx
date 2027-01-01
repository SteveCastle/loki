import React, {
  useContext,
  useRef,
  useCallback,
  useMemo,
  useEffect,
} from 'react';
import { useSelector } from '@xstate/react';
import { useDrag } from 'react-dnd';
import { GlobalStateContext } from '../../state';
import { Item } from '../../state';
import { Image } from '../media-viewers/image';
import { Video } from '../media-viewers/video';
import { Audio } from '../media-viewers/audio';
import { getFileType, FileTypes } from '../../../file-types';
import useMediaDimensions from 'renderer/hooks/useMediaDimensions';
import { ScaleModeOption } from 'settings';
import useTagDrop from 'renderer/hooks/useTagDrop';
import './list-item.css';
import Tags from '../metadata/tags';
import FilePathInfo from '../metadata/file-path-info';
import { similarityBadge, timeLabel } from '../../query/moments';
import { previewKey, previewSeconds } from '../../context-selection';

type Props = {
  item: Item;
  idx: number;
  scaleMode: ScaleModeOption;
  height: number;
  onDimensionsLoaded?: (itemKey: string, width: number, height: number) => void;
};

const LIST_LOAD_DELAY = 150; // ms delay before loading in list view to prevent loading during fast scroll

const GetPlayer = React.memo(
  (props: {
    path: string;
    mediaRef: React.RefObject<
      HTMLImageElement | HTMLVideoElement | HTMLAudioElement
    >;
    orientation: 'portrait' | 'landscape' | 'unknown';
    imageCache: 'thumbnail_path_1200' | 'thumbnail_path_600' | false;
    startTime?: number;
    isMoment?: boolean;
    frameMatch?: boolean;
    onMediaLoad?: React.ReactEventHandler<HTMLImageElement | HTMLVideoElement>;
  }) => {
    const {
      path,
      mediaRef,
      orientation,
      imageCache,
      startTime = 0,
      onMediaLoad,
    } = props;

    if (getFileType(path, Boolean(imageCache)) === FileTypes.Video) {
      return (
        <Video
          path={path}
          initialTimestamp={props.isMoment ? 0 : 0.5}
          isMoment={props.isMoment}
          frameMatch={props.frameMatch}
          scaleMode="cover"
          mediaRef={mediaRef as React.RefObject<HTMLVideoElement>}
          orientation={orientation}
          cache={imageCache}
          startTime={props.startTime}
          handleLoad={onMediaLoad}
          loadDelay={LIST_LOAD_DELAY}
        />
      );
    }
    if (getFileType(path) === FileTypes.Audio) {
      return (
        <Audio
          path={path}
          initialTimestamp={0}
          scaleMode="cover"
          mediaRef={mediaRef as React.RefObject<HTMLAudioElement>}
          orientation={orientation}
          cache={false}
          startTime={startTime}
        />
      );
    }
    if (getFileType(path) === FileTypes.Image) {
      return (
        <Image
          path={path}
          scaleMode="cover"
          mediaRef={mediaRef as React.RefObject<HTMLImageElement>}
          orientation={orientation}
          cache={imageCache}
          handleLoad={onMediaLoad}
          loadDelay={LIST_LOAD_DELAY}
        />
      );
    }
    return null;
  }
);

GetPlayer.displayName = 'GetPlayer';

// One Set per selection array, shared by every visible cell: a shift-range
// selection can hold hundreds of thousands of paths, and each cell runs its
// selector on every machine event.
const selectionSets = new WeakMap<string[], Set<string>>();
const EMPTY_SET = new Set<string>();
function selectionSet(selection: string[] | null | undefined): Set<string> {
  if (!selection || selection.length === 0) return EMPTY_SET;
  let set = selectionSets.get(selection);
  if (!set) {
    set = new Set(selection);
    selectionSets.set(selection, set);
  }
  return set;
}

function ListItemComponent({ item, idx, height, onDimensionsLoaded }: Props) {
  const momentTime = previewSeconds(item.timeStamp, item.momentStart != null);
  const frameMatch =
    item.momentStart != null &&
    item.momentStart === item.momentEnd &&
    item.conceptMatch?.mode === 'photo';
  const mediaRef = useRef<
    HTMLImageElement | HTMLVideoElement | HTMLAudioElement
  >(null);
  const { libraryService } = useContext(GlobalStateContext);
  // A boolean, so a cursor move re-renders only the two cells it touches.
  const isCursor = useSelector(
    libraryService,
    (state) => state.context.cursor === idx
  );
  // Highlight items in the context palette's multi-selection while it's open.
  const inContextSelection = useSelector(
    libraryService,
    (state) =>
      state.context.contextPalette.display &&
      (state.context.contextPalette.previewSelection
        ? selectionSet(state.context.contextPalette.previewSelection).has(
            previewKey(item.path, momentTime, item.momentStart != null)
          )
        : selectionSet(state.context.contextPalette.selection).has(item.path))
  );
  // Individual fields, never the settings object: every grid cell runs these,
  // and a whole-object selector re-rendered all of them on ANY setting change
  // (a volume drag sends one per input tick).
  const sortBy = useSelector(
    libraryService,
    (state) => state.context.settings.sortBy
  );
  const state = useSelector(
    libraryService,
    (state) => state,
    (a, b) => {
      return a.matches(b);
    }
  );
  const canDrag =
    state.matches({ library: 'loadedFromDB' }) && sortBy === 'weight';
  const showTags = useSelector(
    libraryService,
    (state) => state.context.settings.showTags
  );
  const showFileInfo = useSelector(
    libraryService,
    (state) => state.context.settings.showFileInfo
  );

  const imageCache = useSelector(libraryService, (state) => {
    return state.context.settings.listImageCache;
  });
  const {
    orientation,
    width: naturalWidth,
    height: naturalHeight,
  } = useMediaDimensions(
    mediaRef as React.RefObject<HTMLImageElement | HTMLVideoElement>
  );

  // Track if we've already reported dimensions to avoid duplicates
  const hasReportedRef = useRef(false);

  // Report dimensions when media loads (for masonry layout)
  // This effect handles videos and fallback cases
  useEffect(() => {
    if (
      onDimensionsLoaded &&
      !hasReportedRef.current &&
      naturalWidth > 0 &&
      naturalHeight > 0
    ) {
      const itemKey =
        item.timeStamp != null ? `${item.path}::${item.timeStamp}` : item.path;
      onDimensionsLoaded(itemKey, naturalWidth, naturalHeight);
      hasReportedRef.current = true;
    }
  }, [
    onDimensionsLoaded,
    naturalWidth,
    naturalHeight,
    item.path,
    item.timeStamp,
  ]);

  // Direct callback for when media loads - more reliable than useMediaDimensions
  // because it fires exactly when the element triggers its load event.
  // Handles both <img> (onLoad) and <video> (onLoadedData) elements.
  const handleMediaLoad = useCallback(
    (e: React.SyntheticEvent<HTMLImageElement | HTMLVideoElement>) => {
      if (onDimensionsLoaded && !hasReportedRef.current) {
        const el = e.currentTarget;
        let w = 0;
        let h = 0;
        if (el instanceof HTMLImageElement) {
          w = el.naturalWidth;
          h = el.naturalHeight;
        } else if (el instanceof HTMLVideoElement) {
          w = el.videoWidth;
          h = el.videoHeight;
        }
        if (w > 0 && h > 0) {
          const itemKey =
            item.timeStamp != null
              ? `${item.path}::${item.timeStamp}`
              : item.path;
          onDimensionsLoaded(itemKey, w, h);
          hasReportedRef.current = true;
        }
      }
    },
    [onDimensionsLoaded, item.path, item.timeStamp]
  );
  // No collect: nothing here consumes drag state, and collecting the client
  // offset would re-render this item on every dragover while it is dragged.
  const [, drag] = useDrag(
    () => ({
      type: 'MEDIA',
      item: item,
      canDrag,
    }),
    [item, canDrag]
  );

  const { drop, collectedProps, containerRef, isLeft } = useTagDrop(
    item,
    'LIST'
  );
  drag(drop(containerRef));

  const paletteOpen = () =>
    libraryService.getSnapshot().context.contextPalette.display;

  const handleClick = useCallback(
    (e: React.MouseEvent) => {
      // Ctrl/cmd+click while the context palette is open toggles this item
      // in the palette's selection instead of moving the cursor.
      if ((e.ctrlKey || e.metaKey) && paletteOpen()) {
        libraryService.send('EXTEND_CONTEXT_SELECTION', {
          mode: 'single',
          idx,
          path: item.path,
        });
        return;
      }
      libraryService.send('SET_CURSOR', { idx });
    },
    [libraryService, idx, item.path]
  );

  const handleContextMenu = useCallback(
    (e: React.MouseEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (paletteOpen() && (e.shiftKey || e.ctrlKey || e.metaKey)) {
        // Palette already open: modifier-right-clicks build the selection —
        // shift adds the whole range from the opening item, ctrl adds one.
        libraryService.send('EXTEND_CONTEXT_SELECTION', {
          mode: e.shiftKey ? 'range' : 'single',
          idx,
          path: item.path,
        });
        return;
      }
      if (e.shiftKey) {
        // Shift+right-click opens the palette targeting THIS file and anchors
        // it at this display index so a later shift+right-click can extend a
        // range from here. (Library-wide targeting lives on the panel
        // background's shift+right-click.)
        libraryService.send('SHOW_CONTEXT_PALETTE', {
          position: { x: e.clientX, y: e.clientY },
          target: {
            type: 'file',
            path: item.path,
            momentTime,
            searchPreview: item.momentStart != null,
            conceptMatch: item.conceptMatch,
            momentConcept: item.momentConcept,
          },
          idx,
        });
      } else {
        libraryService.send('SHOW_COMMAND_PALETTE', {
          position: { x: e.clientX, y: e.clientY },
        });
      }
    },
    [libraryService, idx, item.path, momentTime, item.momentStart, item.conceptMatch, item.momentConcept]
  );

  // Touch-only corner control (see list-item.css): opens this item
  // full-screen, the way a double-click does with a mouse. Selects the item
  // first so the expanded detail shows it, then asks Layout to collapse the
  // list. Stops propagation so the item's own click doesn't also run.
  const handleOpenFullscreen = useCallback(
    (e: React.MouseEvent) => {
      e.stopPropagation();
      libraryService.send('SET_CURSOR', { idx });
      window.dispatchEvent(new Event('loki-open-detail'));
    },
    [libraryService, idx]
  );

  const handleFilePathClick = useCallback(() => {
    libraryService.send('SET_FILE', { path: item.path });
  }, [libraryService, item.path]);
  const classNames = useMemo(
    () =>
      [
        'ListItem',
        isCursor ? 'selected' : '',
        inContextSelection ? 'context-selected' : '',
        collectedProps.isOver &&
        !collectedProps.isSelf &&
        collectedProps.itemType === 'MEDIA'
          ? 'hovered'
          : '',
        collectedProps.isOver &&
        !collectedProps.isSelf &&
        collectedProps.itemType === 'TAG'
          ? 'hovered-by-tag'
          : '',
        canDrag ? 'can-drag' : '',
        isLeft ? 'left' : 'right',
      ].join(' '),
    [
      isCursor,
      inContextSelection,
      canDrag,
      collectedProps.isOver,
      collectedProps.isSelf,
      collectedProps.itemType,
      isLeft,
    ]
  );

  const badge = similarityBadge(item);
  return (
    <div
      ref={containerRef}
      style={{
        height,
      }}
      className={classNames}
      title={
        item.supplemental && item.momentStart == null
          ? 'Photo match from a different model. Scores are not comparable.'
          : item.photoFallback
          ? 'Matched the video thumbnail using Photo search. No timestamp is available.'
          : item.momentConcept
          ? [
              `Concept match · ${item.momentConcept}`,
              badge && `${item.momentTemporal ? 'Temporal' : 'Linear'} classifier score · ${badge}`,
              item.momentTemporal &&
                `Linear score · ${Math.round((item.momentLinearScore ?? 0) * 100)}/100`,
              badge && 'The match cutoff is 50/100. This score does not estimate probability.',
              item.momentTranscript,
            ]
              .filter(Boolean)
              .join('\n')
          : item.supplemental
          ? 'Different model · No comparable indexed frame was available.'
          : frameMatch && badge
          ? 'Similarity to the frame at the displayed timestamp. The percentage is a similarity score, not a probability.'
          : item.momentTranscript || undefined
      }
      onClick={handleClick}
      onContextMenu={handleContextMenu}
    >
      <button
        type="button"
        className="touch-open"
        aria-label="Open full screen"
        onClick={handleOpenFullscreen}
        // Don't let the press start a drag of the item.
        onPointerDown={(e) => e.stopPropagation()}
      >
        <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true">
          <path
            d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </button>
      <div className="inner">
        <GetPlayer
          path={item.path}
          mediaRef={mediaRef}
          orientation={orientation}
          imageCache={imageCache}
          startTime={item.timeStamp}
          isMoment={item.momentStart != null}
          frameMatch={frameMatch}
          onMediaLoad={onDimensionsLoaded ? handleMediaLoad : undefined}
        />
      </div>
      {showTags === 'all' || showTags === 'list' ? (
        <div className="controls">
          <Tags item={item} enableTagGeneration={false} />
        </div>
      ) : null}
      {showFileInfo === 'all' || showFileInfo === 'list' ? (
        <FilePathInfo path={item.path} onNavigate={handleFilePathClick} />
      ) : null}
      {item.supplemental && item.momentStart == null ? (
        <div className="moment-badge">Alternate photo</div>
      ) : item.photoFallback ? (
        <div className="moment-badge">Photo match</div>
      ) : item.momentStart != null && item.timeStamp != null && (
        <div className={item.momentConcept || item.supplemental ? 'moment-badge has-concept' : 'moment-badge'}>
          {timeLabel(item.timeStamp)}
          {item.supplemental && (
            <span className="moment-concept">
              {item.conceptMatch?.mode === 'video' ? 'Motion' : 'Alternate frame'}
            </span>
          )}
          {item.momentConcept && (
            <span className="moment-concept">{item.momentConcept}</span>
          )}
        </div>
      )}
      {sortBy === 'similarity' && badge ? (
        <div className="score-badge">{badge}</div>
      ) : null}
    </div>
  );
}

export const ListItem = React.memo(
  ListItemComponent,
  (prevProps, nextProps) => {
    return (
      prevProps.item.path === nextProps.item.path &&
      prevProps.idx === nextProps.idx &&
      prevProps.height === nextProps.height &&
      prevProps.item.timeStamp === nextProps.item.timeStamp &&
      prevProps.item.momentStart === nextProps.item.momentStart &&
      prevProps.item.momentEnd === nextProps.item.momentEnd &&
      prevProps.item.momentTranscript === nextProps.item.momentTranscript &&
      prevProps.item.momentConcept === nextProps.item.momentConcept &&
      prevProps.item.momentConceptScore === nextProps.item.momentConceptScore &&
      prevProps.item.momentTemporal === nextProps.item.momentTemporal &&
      prevProps.item.momentLinearScore === nextProps.item.momentLinearScore &&
      prevProps.item.conceptMatch === nextProps.item.conceptMatch &&
      prevProps.item.supplemental === nextProps.item.supplemental &&
      prevProps.item.photoFallback === nextProps.item.photoFallback &&
      prevProps.item.elo === nextProps.item.elo &&
      prevProps.item.weight === nextProps.item.weight &&
      prevProps.item.similarityScore === nextProps.item.similarityScore &&
      prevProps.item.score === nextProps.item.score
    );
  }
);

ListItem.displayName = 'ListItem';
