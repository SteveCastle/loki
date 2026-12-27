export type ScaleModeOption = 'cover' | 'fit' | 'actual' | number;

export type OrderingOption = 'asc' | 'desc';

export type SortByOption =
  | 'name'
  | 'date'
  | 'modified'
  | 'weight'
  | 'shuffle'
  // Battle-mode pairing order: not user-selectable in the sort picker; set
  // automatically while battleMode is on (see CHANGE_SETTING / NEXT_BATTLE).
  | 'battle'
  | 'elo'
  | 'stream'
  | 'similarity';

export type FilterOption = 'all' | 'static' | 'video' | 'audio';

export type FilterModeOption = 'AND' | 'OR' | 'EXCLUSIVE';

export type ShowTagOptions = 'all' | 'list' | 'detail' | 'none';

export type ShowFileInfoOptions = 'all' | 'list' | 'detail' | 'none';

export type ControlMode = 'mouse' | 'touchpad';

export type LibraryLayout = 'left' | 'bottom';

export type ListImageCache =
  | 'thumbnail_path_1200'
  | 'thumbnail_path_600'
  | false;
export type DetailImageCache =
  | 'thumbnail_path_1200'
  | 'thumbnail_path_600'
  | false;

export type SettingKey =
  | 'scaleMode'
  | 'sortBy'
  | 'filters'
  | 'playSound'
  | 'volume'
  | 'comicMode'
  | 'showTagCount'
  | 'libraryLayout'
  | 'battleMode'
  | 'followTranscript'
  | 'showTags'
  | 'hideSuggestedTags'
  | 'hidePeopleTags'
  | 'showHiddenTagGroups'
  | 'showFileInfo'
  | 'showControls'
  | 'recursive'
  | 'controlMode'
  | 'autoPlay'
  | 'autoPlayTime'
  | 'autoPlayVideoLoops'
  | 'alwaysOnTop'
  | 'layoutMode'
  | 'useHLS'
  | 'subtitlesEnabled'
  | 'showDescriptionOverlay'
  | 'descriptionOverlaySize'
  | 'descriptionOverlayPadding'
  | 'showNewJobOutput';

export type LayoutModeOption = 'grid' | 'masonry';

export type Settings = {
  scaleMode: ScaleModeOption;
  scale: number;
  order: OrderingOption;
  sortBy: SortByOption;
  filters: FilterOption;
  playSound: boolean;
  volume: number;
  comicMode: boolean;
  showTagCount: boolean;
  libraryLayout: LibraryLayout;
  battleMode: boolean;
  showTags: ShowTagOptions;
  hideSuggestedTags: boolean;
  hidePeopleTags: boolean;
  showHiddenTagGroups: boolean;
  showFileInfo: ShowFileInfoOptions;
  showControls: boolean;
  recursive: boolean;
  applyTagToAll: boolean;
  followTranscript: boolean;
  applyTagPreview: boolean;
  filteringMode: FilterModeOption;
  listImageCache: ListImageCache;
  detailImageCache: DetailImageCache;
  controlMode: ControlMode;
  gridSize: [number, number];
  autoPlay: boolean;
  autoPlayTime: number | false;
  autoPlayVideoLoops: number | false;
  alwaysOnTop: boolean;
  layoutMode: LayoutModeOption;
  useHLS: boolean;
  subtitlesEnabled: boolean;
  showDescriptionOverlay: boolean;
  descriptionOverlaySize: number;
  descriptionOverlayPadding: number;
  showNewJobOutput: boolean;
};

export const SCALE_MODES = {
  title: 'Scale Mode',
  reload: false,
  display: 'image',
  key: 'scaleMode',
  options: {
    cover: {
      label: 'Cover',
      value: 'cover',
    },
    fit: {
      label: 'Fit',
      value: 'fit',
    },
    overscan: {
      label: 'Zoom',
      value: 140,
      increment: 10,
    },
    actual: {
      label: 'Actual',
      value: 'actual',
    },
  },
};

export const ORDERING = {
  title: 'Ordering',
  reload: false,
  display: 'image',
  options: {
    asc: {
      label: 'Ascending',
      value: 'asc',
    },
    desc: {
      label: 'Descending',
      value: 'desc',
    },
  },
};

export const SORT_BY = {
  title: 'Sort By',
  reload: false,
  display: 'image',
  resetCursor: true,
  options: {
    name: {
      label: 'Name',
      value: 'name',
    },
    date: {
      label: 'Date',
      value: 'date',
    },
    modified: {
      label: 'Modified',
      value: 'modified',
    },
    weight: {
      label: 'Custom',
      value: 'weight',
    },
    elo: {
      label: 'Elo',
      value: 'elo',
    },
    shuffle: {
      label: 'Shuffle',
      value: 'shuffle',
    },
  },
};

export const FILTERS = {
  title: 'Media Types',
  display: 'image',
  reload: false,
  resetCursor: true,
  options: {
    all: {
      label: 'All',
      value: 'all',
    },
    static: {
      label: 'Still',
      value: 'static',
    },
    video: {
      label: 'Motion',
      value: 'video',
    },
    audio: {
      label: 'Audio',
      value: 'audio',
    },
  },
};

type SettingsObject = {
  [key in SettingKey]: {
    title: string;
    display: string;
    reload: boolean;
    resetCursor?: boolean;
    options: {
      [key: string]: NumericStepOption & {
        label: string;
        value: string | number | boolean;
      };
    };
  };
};

export type NumericStepOption = {
  increment?: number;
  min?: number;
  max?: number;
  // Ascending list of values below 1 the stepper walks through before it
  // starts adding/subtracting whole units.
  fractionalSteps?: number[];
};

export const PLAY_SOUND = {
  title: 'Play Sound',
  reload: false,
  display: 'none',
  options: {
    name: {
      label: 'Yes',
      value: true,
    },
    date: {
      label: 'No',
      value: false,
    },
  },
};

export const COMIC_MODE = {
  title: 'Comic Mode',
  reload: false,
  display: 'image',
  options: {
    name: {
      label: 'Yes',
      value: true,
    },
    date: {
      label: 'No',
      value: false,
    },
  },
};

export const SHOW_TAG_COUNT = {
  title: 'Show Tag Count',
  reload: false,
  display: 'general',
  options: {
    name: {
      label: 'Yes',
      value: true,
    },
    date: {
      label: 'No',
      value: false,
    },
  },
};

export const BATTLE_MODE = {
  title: 'Battle Mode',
  reload: false,
  display: 'general',
  options: {
    name: {
      label: 'Yes',
      value: true,
    },
    date: {
      label: 'No',
      value: false,
    },
  },
};

export const SHOW_TAGS = {
  title: 'Show Tags',
  reload: false,
  display: 'general',
  options: {
    all: {
      label: 'All',
      value: 'all',
    },
    list: {
      label: 'List',
      value: 'list',
    },
    detail: {
      label: 'Detail',
      value: 'detail',
    },
    none: {
      label: 'None',
      value: 'none',
    },
  },
};

export const HIDE_SUGGESTED_TAGS = {
  title: 'Hide Suggested Tags',
  reload: false,
  display: 'general',
  options: {
    yes: {
      label: 'Yes',
      value: true,
    },
    no: {
      label: 'No',
      value: false,
    },
  },
};

// Face clustering writes People tags automatically, so they're AI-suggested
// like the autotagger's Suggested bucket — but they get their own toggle so
// hiding one kind doesn't force hiding the other.
export const HIDE_PEOPLE_TAGS = {
  title: 'Hide People (Face) Tags',
  reload: false,
  display: 'general',
  options: {
    yes: {
      label: 'Yes',
      value: true,
    },
    no: {
      label: 'No',
      value: false,
    },
  },
};

// Tag groups marked hidden are left out of the taxonomy panel; this brings
// them back (dimmed, so they can be unhidden). Per viewer, not per library.
export const SHOW_HIDDEN_TAG_GROUPS = {
  title: 'Show Hidden Tag Groups',
  reload: false,
  display: 'general',
  options: {
    yes: {
      label: 'Yes',
      value: true,
    },
    no: {
      label: 'No',
      value: false,
    },
  },
};

export const SHOW_FILE_INFO = {
  title: 'Show File Info',
  reload: false,
  display: 'general',
  options: {
    all: {
      label: 'All',
      value: 'all',
    },
    list: {
      label: 'List',
      value: 'list',
    },
    detail: {
      label: 'Detail',
      value: 'detail',
    },
    none: {
      label: 'None',
      value: 'none',
    },
  },
};

export const SHOW_CONTROLS = {
  title: 'Show Controls',
  reload: false,
  display: 'none',
  options: {
    yes: {
      label: 'Yes',
      value: true,
    },
    no: {
      label: 'No',
      value: false,
    },
  },
};

export const FOLLOW_TRANSCRIPT = {
  title: 'Follow Transcript',
  reload: false,
  display: 'none',
  options: {
    yes: {
      label: 'Yes',
      value: true,
    },
    no: {
      label: 'No',
      value: false,
    },
  },
};

export const RECURSIVE = {
  title: 'Recursive',
  reload: true,
  display: 'none',
  options: {
    yes: {
      label: 'Yes',
      value: true,
    },
    no: {
      label: 'No',
      value: false,
    },
  },
};

export const CONTROL_MODE = {
  title: 'Control Mode',
  reload: false,
  display: 'general',
  options: {
    mouse: {
      label: 'Mouse',
      value: 'mouse',
    },
    touchPad: {
      label: 'TouchPad',
      value: 'touchpad',
    },
  },
};

export const AUTO_PLAY = {
  title: 'Auto Play',
  reload: false,
  display: 'autoplay',
  options: {
    on: {
      label: 'On',
      value: true,
    },
    off: {
      label: 'Off',
      value: false,
    },
  },
};

export const AUTO_PLAY_TIME = {
  title: 'Time (seconds)',
  reload: false,
  display: 'autoplay',
  options: {
    off: {
      label: 'Off',
      value: false,
    },
    time: {
      label: '5',
      value: 5,
      increment: 5,
      // Below one second the stepper halves instead of subtracting whole
      // seconds, so autoplay can run at 1/2, 1/4 and 1/8 second.
      fractionalSteps: [0.125, 0.25, 0.5],
      min: 0.125,
    },
  },
};

export const AUTO_PLAY_VIDEO_LOOPS = {
  title: 'Video Loops',
  reload: false,
  display: 'autoplay',
  options: {
    off: {
      label: 'Off',
      value: false,
    },
    loops: {
      label: '1',
      value: 1,
      increment: 1,
    },
  },
};

export const LIBRARY_LAYOUT = {
  title: 'Library Position',
  reload: false,
  display: 'general',
  options: {
    name: {
      label: 'Left',
      value: 'left',
    },
    date: {
      label: 'Bottom',
      value: 'bottom',
    },
  },
};

export const VOLUME = {
  title: 'Volume',
  reload: false,
  display: 'none',
  options: {
    value: {
      label: '100%',
      value: 1.0,
      increment: 0.1,
      min: 0.0,
      max: 1.0,
    },
  },
};

export const ALWAYS_ON_TOP = {
  title: 'Always On Top',
  reload: false,
  display: 'none',
  options: {
    yes: {
      label: 'Yes',
      value: true,
    },
    no: {
      label: 'No',
      value: false,
    },
  },
};

export const LAYOUT_MODE = {
  title: 'Layout Mode',
  reload: false,
  display: 'listView',
  options: {
    grid: {
      label: 'Grid',
      value: 'grid',
    },
    masonry: {
      label: 'Masonry',
      value: 'masonry',
    },
  },
};

export const USE_HLS = {
  title: 'Use HLS Streaming',
  reload: false,
  display: 'general',
  options: {
    yes: {
      label: 'Yes',
      value: true,
    },
    no: {
      label: 'No',
      value: false,
    },
  },
};

export const SUBTITLES_ENABLED = {
  title: 'Subtitles',
  reload: false,
  display: 'none',
  options: {
    yes: {
      label: 'On',
      value: true,
    },
    no: {
      label: 'Off',
      value: false,
    },
  },
};

// When a job (or Studio) writes a new file, add it to the library on screen
// and move the cursor to it, whatever search or folder is showing
// (media-changes.ts). Off, the finished toast only links to the new files.
export const SHOW_NEW_JOB_OUTPUT = {
  title: 'Jump To New Job Output',
  reload: false,
  display: 'general',
  options: {
    yes: {
      label: 'Yes',
      value: true,
    },
    no: {
      label: 'No',
      value: false,
    },
  },
};

// Shows the media description as a closed-caption-style overlay across the
// bottom of the detail view.
export const SHOW_DESCRIPTION_OVERLAY = {
  title: 'Caption Overlay (descriptions; text in images)',
  reload: false,
  display: 'general',
  options: {
    yes: {
      label: 'Yes',
      value: true,
    },
    no: {
      label: 'No',
      value: false,
    },
  },
};

// Caption font size in pixels for the description overlay. The outline and
// shadow scale with it (em units in the CSS).
export const DESCRIPTION_OVERLAY_SIZE = {
  title: 'Overlay Font Size',
  reload: false,
  display: 'general',
  options: {
    size: {
      label: '18',
      value: 18,
      increment: 2,
      min: 10,
      max: 48,
    },
  },
};

// Horizontal padding for the description overlay, as a percentage of the
// panel width per side. Larger values pull the caption into a narrower
// column — easier to read on wide screens, at the cost of more lines.
export const DESCRIPTION_OVERLAY_PADDING = {
  title: 'Overlay Side Padding',
  reload: false,
  display: 'general',
  options: {
    percent: {
      label: '4',
      value: 4,
      increment: 2,
      min: 0,
      max: 40,
    },
  },
};

export function getNextFilterMode(
  currentMode: FilterModeOption
): FilterModeOption {
  switch (currentMode) {
    case 'AND':
      return 'OR';
    case 'OR':
      return 'EXCLUSIVE';
    case 'EXCLUSIVE':
      return 'AND';
    default:
      throw new Error(`Invalid filter mode: ${currentMode}`);
  }
}

export function clampVolume(volume: number): number {
  return Math.max(0, Math.min(1, volume));
}

const STEP_EPSILON = 1e-9;

/**
 * Next value for a numeric setting's +/- buttons. Returns null when the step
 * would leave the option's range, in which case the button is a no-op.
 *
 * Options carrying `fractionalSteps` walk that list below one unit (autoplay
 * time uses 1/8, 1/4, 1/2 second) and step by whole units above it.
 */
export function getSteppedSettingValue(
  option: NumericStepOption,
  currentValue: number,
  direction: 1 | -1
): number | null {
  const steps = option.fractionalSteps ?? [];
  const min = option.min ?? (steps.length ? steps[0] : 0);
  const { max } = option;

  // Stepping down out of one unit, or anywhere below it, walks the list.
  const inFractionalRange =
    direction === -1
      ? currentValue <= 1 + STEP_EPSILON
      : currentValue < 1 - STEP_EPSILON;

  let newValue: number;
  if (steps.length && inFractionalRange) {
    if (direction === -1) {
      const below = steps.filter((step) => step < currentValue - STEP_EPSILON);
      if (!below.length) return null;
      newValue = below[below.length - 1];
    } else {
      const above = steps.filter((step) => step > currentValue + STEP_EPSILON);
      newValue = above.length ? above[0] : 1;
    }
  } else {
    // Step by 1 at small values, otherwise by the option's increment, to give
    // more fine grained control at small numbers.
    const increment =
      direction === -1
        ? currentValue <= 5
          ? 1
          : option.increment ?? 1
        : currentValue < 5
        ? 1
        : option.increment ?? 1;
    newValue = currentValue + direction * increment;
  }

  if (newValue < min - STEP_EPSILON) return null;
  if (max !== undefined && newValue > max + STEP_EPSILON) return null;
  return newValue;
}

export const SETTINGS: SettingsObject = {
  scaleMode: SCALE_MODES,
  sortBy: SORT_BY,
  filters: FILTERS,
  playSound: PLAY_SOUND,
  volume: VOLUME,
  comicMode: COMIC_MODE,
  showTagCount: SHOW_TAG_COUNT,
  battleMode: BATTLE_MODE,
  libraryLayout: LIBRARY_LAYOUT,
  followTranscript: FOLLOW_TRANSCRIPT,
  showTags: SHOW_TAGS,
  hideSuggestedTags: HIDE_SUGGESTED_TAGS,
  hidePeopleTags: HIDE_PEOPLE_TAGS,
  showHiddenTagGroups: SHOW_HIDDEN_TAG_GROUPS,
  showFileInfo: SHOW_FILE_INFO,
  showControls: SHOW_CONTROLS,
  recursive: RECURSIVE,
  controlMode: CONTROL_MODE,
  autoPlay: AUTO_PLAY,
  autoPlayTime: AUTO_PLAY_TIME,
  autoPlayVideoLoops: AUTO_PLAY_VIDEO_LOOPS,
  alwaysOnTop: ALWAYS_ON_TOP,
  layoutMode: LAYOUT_MODE,
  useHLS: USE_HLS,
  subtitlesEnabled: SUBTITLES_ENABLED,
  showDescriptionOverlay: SHOW_DESCRIPTION_OVERLAY,
  descriptionOverlaySize: DESCRIPTION_OVERLAY_SIZE,
  descriptionOverlayPadding: DESCRIPTION_OVERLAY_PADDING,
  showNewJobOutput: SHOW_NEW_JOB_OUTPUT,
};
