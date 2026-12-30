import React, {
  useRef,
  useContext,
  useState,
  useCallback,
  useMemo,
  useLayoutEffect,
} from 'react';
import { useSelector } from '@xstate/react';
import { Tooltip } from 'react-tooltip';
import useComponentSize from '@rehooks/component-size';

// State & Hooks
import { GlobalStateContext } from '../../state';
import useOnClickOutside from '../../hooks/useOnClickOutside';
import { useAfterPaint } from '../../hooks/useAfterPaint';
import { absorbNextClick } from '../../absorb-next-click';
import { markPalette } from '../../palette-trace';
import filter from '../../filter';

// Child Components
import ProgressBar from './progress-bar';
import HotKeyOptions from './hotkey-options';
import Setting from './setting';
import DbPathWidget from './db-path';
import GridSizePicker from './gridsize-picker';
import CacheSetting from './cache-setting';
import LoginWidget from './login-widget';
import { ServerInstallWidget } from './server-install';
import CommandPaletteSearch from './command-palette-search';

// Assets (Icons)
import soundIcon from '../../../../assets/sound-high.svg';
import gearIcon from '../../../../assets/settings-3.svg';
import shuffleIcon from '../../../../assets/shuffle.svg';
import dbIcon from '../../../../assets/database.svg';
import keyboardIcon from '../../../../assets/keyboard.svg';
import autoplayIcon from '../../../../assets/autoplay.svg'; // Note: Used for 'autoPlayOptions' tab, but content missing
import gridIcon from '../../../../assets/view-grid.svg';
import imageIcon from '../../../../assets/image-2-fill.svg';
import noSoundIcon from '../../../../assets/sound-off.svg';
import recursiveIcon from '../../../../assets/recursive.svg';
import folderIcon from '../../../../assets/folder-open-fill.svg';
import lockIcon from '../../../../assets/lock-fill.svg';
import tag from '../../../../assets/tag.svg';
import rulerIcon from '../../../../assets/ruler-2-fill.svg';

// Settings & Types
import { SETTINGS, SettingKey, clampVolume } from 'settings'; // Assuming SETTINGS is an object and SettingKey is a type

// Platform
import { invoke, send, capabilities } from '../../platform';

// Styles
import './command-palette.css';

// --- Types ---

type TabType =
  | 'imageOptions'
  | 'listViewOptions'
  | 'dbOptions'
  | 'autoPlayOptions' // Added for completeness, though content is missing
  | 'hotKeyOptions'
  | 'generalOptions'
  | 'storedItems';

// eslint-disable-next-line @typescript-eslint/no-empty-interface
interface CommandPaletteProps {}
interface WindowControlsProps {
  onClose: () => void;
  onMinimize: () => void;
  onToggleFullscreen: () => void;
}
interface ActionButtonProps {
  icon: string;
  tooltipId?: string;
  tooltipContent?: string; // Pass content directly if preferred
  onClick: () => void;
  className?: string;
  isSelected?: boolean; // For highlighting active states like 'recursive'
  onMouseEnter?: () => void;
  onMouseLeave?: () => void;
}
interface ActionButtonsProps {
  libraryService: any; // Consider more specific type if possible
  recursive: boolean;
  playSound: boolean;
  showControls: boolean;
  alwaysOnTop: boolean;
}
interface MenuBarProps extends ActionButtonsProps {
  windowControlsProps: WindowControlsProps;
}
interface SettingsListProps {
  filterType: 'image' | 'general' | 'autoplay' | 'listView';
  battleMode: boolean;
  currentItem: any; // Type according to your item structure
}
interface MenuContentAreaProps extends SettingsListProps {
  activeTab: TabType;
  cursor: number;
  libraryLength: number;
  isLoading: boolean;
  libraryService: any; // Consider specific type
  storedCategories: { [key: string]: string };
  storedTags: { [key: string]: string[] };
}
interface TabSelectorProps {
  activeTab: TabType;
  onTabSelect: (tab: TabType) => void;
}

// --- Child Components ---

const WindowControls: React.FC<WindowControlsProps> = React.memo(
  ({ onClose, onMinimize, onToggleFullscreen }) => (
    <div className="windowControls">
      <span className="closeControl" onClick={onClose} />
      <span className="windowedControl" onClick={onMinimize} />
      <span className="fullScreenControl" onClick={onToggleFullscreen} />
    </div>
  )
);
WindowControls.displayName = 'WindowControls'; // Add display name

const ActionButton: React.FC<ActionButtonProps> = React.memo(
  ({
    icon,
    tooltipId,
    onClick,
    className = '',
    isSelected = false,
    onMouseEnter,
    onMouseLeave,
  }) => (
    <button
      data-tooltip-id={tooltipId}
      data-tooltip-delay-show={500}
      data-tooltip-offset={20}
      className={`menuIconButton ${className} ${
        isSelected ? 'selected' : ''
      }`.trim()}
      onClick={onClick}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
    >
      <img src={icon} alt={tooltipId || 'action button'} />
    </button>
  )
);
ActionButton.displayName = 'ActionButton'; // Add display name

const ActionButtons: React.FC<ActionButtonsProps> = React.memo(
  ({ libraryService, recursive, playSound, showControls, alwaysOnTop }) => {
    const [showVolumeControl, setShowVolumeControl] = useState(false);
    const volumeRef = useRef<HTMLInputElement>(null);
    const volumeContainerRef = useRef<HTMLDivElement>(null);
    const showTimeoutRef = useRef<NodeJS.Timeout>();
    const hideTimeoutRef = useRef<NodeJS.Timeout>();

    const volume = useSelector(
      libraryService,
      (state: any) => state.context.settings.volume
    );

    const sortBy = useSelector(
      libraryService,
      (state: any) => state.context.settings.sortBy
    );

    const hasVisual = useSelector(libraryService, (state: any) => {
      const predicates: Array<{ type: string }> =
        state.context.query?.predicates ?? [];
      // Keep in sync with queryHasVisual in state.tsx: every score-ranked
      // predicate type, including face-identity search.
      return predicates.some(
        (p) =>
          p.type === 'similar' ||
          p.type === 'visual' ||
          p.type === 'clip' ||
          p.type === 'face'
      );
    });

    const handleSettingChange = useCallback(
      (key: SettingKey, value: any, reload = false) => {
        const eventType = reload
          ? 'CHANGE_SETTING_AND_RELOAD'
          : 'CHANGE_SETTING';
        libraryService.send(eventType, { data: { [key]: value } });
      },
      [libraryService]
    );

    const handlePatreonClick = useCallback(() => {
      send('open-external', [
        'https://www.patreon.com/lowkeyviewer',
      ]);
    }, []);

    const handleVolumeContainerMouseEnter = useCallback(() => {
      if (hideTimeoutRef.current) clearTimeout(hideTimeoutRef.current);
      if (playSound) {
        showTimeoutRef.current = setTimeout(
          () => setShowVolumeControl(true),
          300
        ); // Delay showing
      }
    }, [playSound]);

    const handleVolumeContainerMouseLeave = useCallback(() => {
      if (showTimeoutRef.current) clearTimeout(showTimeoutRef.current);
      hideTimeoutRef.current = setTimeout(
        () => setShowVolumeControl(false),
        200
      ); // Delay hiding
    }, []);

    const handleSoundToggle = useCallback(() => {
      const newPlaySound = !playSound;
      handleSettingChange('playSound', newPlaySound);

      // If turning sound on, show volume control immediately
      if (newPlaySound) {
        if (hideTimeoutRef.current) clearTimeout(hideTimeoutRef.current);
        setShowVolumeControl(true);
      }
    }, [playSound, handleSettingChange]);

    return (
      <div className="menuBarRight">
        <ActionButton
          icon={imageIcon}
          onClick={() => libraryService.send('SELECT_FILE')}
          tooltipId="select-file"
        />
        <ActionButton
          icon={folderIcon}
          onClick={() => libraryService.send('SELECT_DIRECTORY')}
          tooltipId="select-directory"
        />
        <ActionButton
          icon={recursiveIcon}
          onClick={() => handleSettingChange('recursive', !recursive, true)}
          isSelected={recursive}
          tooltipId="recursive"
        />
        <ActionButton
          icon={shuffleIcon}
          onClick={() => libraryService.send('SHUFFLE')}
          tooltipId="shuffle"
        />
        {(hasVisual || sortBy === 'similarity') && (
          <ActionButton
            icon={rulerIcon}
            onClick={() => libraryService.send('SORTED_SCORE')}
            isSelected={sortBy === 'similarity'}
            tooltipId="sort-score"
          />
        )}
        <ActionButton
          icon={lockIcon}
          onClick={() => handleSettingChange('alwaysOnTop', !alwaysOnTop)}
          isSelected={alwaysOnTop}
          tooltipId="always-on-top"
        />
        <div
          ref={volumeContainerRef}
          className="volumeButtonContainer"
          onMouseEnter={handleVolumeContainerMouseEnter}
          onMouseLeave={handleVolumeContainerMouseLeave}
        >
          <ActionButton
            icon={playSound ? soundIcon : noSoundIcon}
            onClick={handleSoundToggle}
            tooltipId={showVolumeControl ? undefined : 'sound'}
          />
          {showVolumeControl && playSound && (
            <div className="volumeControlHover">
              <div className="volumeLabel">{Math.round(volume * 100)}%</div>
              <input
                ref={volumeRef}
                type="range"
                min="0"
                max="1"
                step="0.1"
                value={volume}
                onChange={(e) => {
                  const newVolume = clampVolume(parseFloat(e.target.value));
                  handleSettingChange('volume', newVolume);
                }}
                className="volumeSliderHover"
                aria-label="Volume"
              />
            </div>
          )}
        </div>
        <button
          data-tooltip-id="patreon-button"
          data-tooltip-offset={20}
          data-tooltip-delay-show={500}
          className="supportButton"
          onClick={handlePatreonClick}
        >
          Support
        </button>
      </div>
    );
  }
);
ActionButtons.displayName = 'ActionButtons'; // Add display name

const MenuBar: React.FC<MenuBarProps> = React.memo(
  ({ windowControlsProps, ...actionButtonsProps }) => (
    <div className="menuBar">
      <WindowControls {...windowControlsProps} />
      <ActionButtons {...actionButtonsProps} />
    </div>
  )
);
MenuBar.displayName = 'MenuBar'; // Add display name

const SettingsList: React.FC<SettingsListProps> = React.memo(
  ({ filterType, battleMode, currentItem }) => {
    const settingKeys = useMemo(() => {
      return Object.keys(SETTINGS).filter((key) => {
        const settingKey = key as SettingKey;
        const setting = SETTINGS[settingKey];
        // Special case: Exclude 'comicMode' if 'battleMode' is on and we are filtering for 'image'
        if (
          filterType === 'image' &&
          battleMode &&
          settingKey === 'comicMode'
        ) {
          return false;
        }
        // HLS streaming only exists against the media server (web mode).
        if (settingKey === 'useHLS' && !capabilities.hlsStreaming) {
          return false;
        }
        return setting.display === filterType;
      }) as SettingKey[];
    }, [filterType, battleMode]);

    return (
      <>
        {settingKeys.map((settingKey) => {
          const setting = SETTINGS[settingKey];
          return (
            <Setting
              settingKey={settingKey}
              key={settingKey}
              reload={setting.reload}
              resetCursor={setting.resetCursor}
              currentItem={currentItem}
            />
          );
        })}
      </>
    );
  }
);
SettingsList.displayName = 'SettingsList'; // Add display name

const StoredItemsView: React.FC<{
  storedCategories: { [key: string]: string };
  storedTags: { [key: string]: string[] };
}> = React.memo(({ storedCategories, storedTags }) => {
  return (
    <div className="tabContent">
      <div className="storedItemsContainer">
        <div className="storedItemsSection">
          <h3 className="sectionTitle">Stored Categories</h3>
          <div className="storedItemsList">
            {Object.entries(storedCategories).length === 0 ? (
              <div className="emptyState">No categories stored yet</div>
            ) : (
              Object.entries(storedCategories).map(([position, category]) => (
                <div key={position} className="storedItem">
                  <div className="itemRow">
                    <span className="hotKeyIndicator">Shift+{position}</span>
                    <span className="itemValue">{category || 'Empty'}</span>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        <div className="storedItemsSection">
          <h3 className="sectionTitle">Stored Tags</h3>
          <div className="storedItemsList">
            {Object.entries(storedTags).length === 0 ? (
              <div className="emptyState">No tags stored yet</div>
            ) : (
              Object.entries(storedTags).map(([position, tags]) => (
                <div key={position} className="storedItem">
                  <div className="itemRow">
                    <span className="hotKeyIndicator">{position}</span>
                    <div className="itemValue">
                      {tags && tags.length > 0 ? tags.join(', ') : 'Empty'}
                    </div>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        <div className="storedItemsHelp">
          <p>
            <strong>Usage:</strong>
          </p>
          <ul>
            <li>
              <strong>Alt+1-9:</strong> Store current category
            </li>
            <li>
              <strong>Shift+1-9:</strong> Switch to stored category
            </li>
            <li>
              <strong>Ctrl+1-9:</strong> Store currently active tags
            </li>
            <li>
              <strong>1-9:</strong> Apply stored tags to current item
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
});
StoredItemsView.displayName = 'StoredItemsView';

type UpdateStatus = 'idle' | 'checking' | 'checked';

interface UpdateCheckResult {
  currentVersion: string;
  latestVersion: string | null;
  updateAvailable: boolean;
  error: string | null;
}

const VersionInfo: React.FC = React.memo(() => {
  const [status, setStatus] = useState<UpdateStatus>('idle');
  const [result, setResult] = useState<UpdateCheckResult | null>(null);

  const handleCheckForUpdates = useCallback(async () => {
    setStatus('checking');
    try {
      const updateResult = (await invoke(
        'check-for-updates',
        []
      )) as UpdateCheckResult;
      setResult(updateResult);
      setStatus('checked');
    } catch {
      setResult({
        currentVersion: 'unknown',
        latestVersion: null,
        updateAvailable: false,
        error: 'Failed to check for updates',
      });
      setStatus('checked');
    }
  }, []);

  // Before the update check runs (and in web mode, where there's no main
  // process to ask) fall back to the version webpack baked in from
  // package.json — a hand-typed constant here goes stale every release.
  const currentVersion =
    result?.currentVersion || process.env.PACKAGE_VERSION || '2.31.0';

  return (
    <div className="versionContainer">
      <span className="versionBadge">v{currentVersion}</span>
      {status === 'idle' && (
        <button className="checkUpdateBtn" onClick={handleCheckForUpdates}>
          Check for updates
        </button>
      )}
      {status === 'checking' && (
        <span className="updateStatus checking">Checking…</span>
      )}
      {status === 'checked' && result && (
        <>
          {result.error ? (
            <span className="updateStatus error">{result.error}</span>
          ) : result.updateAvailable ? (
            <span className="updateStatus available">
              v{result.latestVersion} available
            </span>
          ) : (
            <span className="updateStatus current">Up to date</span>
          )}
        </>
      )}
    </div>
  );
});
VersionInfo.displayName = 'VersionInfo';

const MenuContentArea: React.FC<MenuContentAreaProps> = React.memo(
  ({
    activeTab,
    cursor,
    libraryLength,
    isLoading,
    libraryService,
    battleMode,
    currentItem,
    storedCategories,
    storedTags,
  }) => {
    const handleSetCursor = useCallback(
      (c: number) => {
        libraryService.send('SET_CURSOR', { idx: c, scrollToView: true });
      },
      [libraryService]
    );
    const canWrite = useSelector(
      libraryService,
      (state) => state.context.canWrite
    );

    const renderTabContent = () => {
      switch (activeTab) {
        case 'imageOptions':
          return (
            <div className="tabContent">
              <SettingsList
                filterType="image"
                battleMode={battleMode}
                currentItem={currentItem}
              />
            </div>
          );
        case 'listViewOptions':
          return (
            <div className="tabContent">
              <GridSizePicker />
              <SettingsList
                filterType="listView"
                battleMode={battleMode}
                currentItem={currentItem}
              />
            </div>
          );
        case 'dbOptions':
          // View-only public visitors keep the login widget (the discreet
          // sign-in path) but not the DB switcher.
          return (
            <div className="tabContent database-settings">
              {canWrite && <DbPathWidget />}
              <CacheSetting />
              <ServerInstallWidget />
              <LoginWidget />
            </div>
          );
        case 'hotKeyOptions':
          // Assuming HotKeyOptions doesn't need specific props from here
          return <HotKeyOptions />;
        case 'generalOptions':
          return (
            <div className="tabContent">
              <div className="scrollableTabContent">
                <SettingsList
                  filterType="general"
                  battleMode={battleMode}
                  currentItem={currentItem}
                />
                <VersionInfo />
              </div>
            </div>
          );
        case 'autoPlayOptions':
          return (
            <div className="tabContent">
              <SettingsList
                filterType="autoplay"
                battleMode={battleMode}
                currentItem={currentItem}
              />
            </div>
          );
        case 'storedItems':
          return (
            <StoredItemsView
              storedCategories={storedCategories}
              storedTags={storedTags}
            />
          );
        default:
          return null;
      }
    };

    return (
      <div className="menuContent">
        <ProgressBar
          value={cursor}
          total={libraryLength}
          isLoading={isLoading}
          setCursor={handleSetCursor}
        />
        <CommandPaletteSearch
          libraryService={libraryService}
          currentItem={currentItem}
        />

        {renderTabContent()}
      </div>
    );
  }
);
MenuContentArea.displayName = 'MenuContentArea'; // Add display name

const TabSelector: React.FC<TabSelectorProps> = React.memo(
  ({ activeTab, onTabSelect }) => {
    const tabs: { id: TabType; icon: string }[] = [
      { id: 'imageOptions', icon: imageIcon },
      { id: 'listViewOptions', icon: gridIcon },
      { id: 'dbOptions', icon: dbIcon },
      { id: 'autoPlayOptions', icon: autoplayIcon },
      { id: 'hotKeyOptions', icon: keyboardIcon },
      { id: 'storedItems', icon: tag },
      { id: 'generalOptions', icon: gearIcon },
    ];

    return (
      <div className="tabs">
        {tabs.map((tabInfo) => (
          <button
            key={tabInfo.id}
            className={activeTab === tabInfo.id ? 'active' : ''}
            onClick={() => onTabSelect(tabInfo.id)}
            aria-label={`${tabInfo.id} tab`} // Accessibility
          >
            <img src={tabInfo.icon} alt={`${tabInfo.id} options`} />
          </button>
        ))}
      </div>
    );
  }
);
TabSelector.displayName = 'TabSelector'; // Add display name

const CommandPaletteTooltips: React.FC = React.memo(() => (
  <>
    <Tooltip
      id="recursive"
      content="Include files from all subdirectories."
      place="top"
    />
    <Tooltip id="shuffle" content="Shuffle items in the list." place="top" />
    <Tooltip
      id="sort-score"
      content="Sort by visual similarity score."
      place="top"
    />
    <Tooltip
      id="always-on-top"
      content="Keep window always on top."
      place="top"
    />
    <Tooltip id="select-file" content="Select a file to view." place="top" />
    <Tooltip
      id="select-directory"
      content="Select a directory to browse."
      place="top"
    />
    <Tooltip
      id="patreon-button"
      content="Support development on Patreon"
      place="top"
    />
    {/* Add tooltips for other buttons if needed */}
  </>
));
CommandPaletteTooltips.displayName = 'CommandPaletteTooltips'; // Add display name

// The tooltips are pure decoration on a 500ms delay, but react-tooltip mounts a
// portal + positioning listener per instance — work the palette should not pay
// for in the commit that makes it visible. Mounting them one task later is
// invisible to the user and keeps the open path short. This wrapper exists so
// the deferral restarts on every open (it mounts with the palette, whereas
// CommandPalette itself stays mounted for the app's lifetime).
const DeferredCommandPaletteTooltips: React.FC = () => {
  const ready = useAfterPaint();
  return ready ? <CommandPaletteTooltips /> : null;
};
DeferredCommandPaletteTooltips.displayName = 'DeferredCommandPaletteTooltips';

// --- Main Component ---

const CommandPalette: React.FC<CommandPaletteProps> = () => {
  const { libraryService } = useContext(GlobalStateContext);

  // Selectors for Command Palette State
  const { display, position } = useSelector(
    libraryService,
    (state) => state.context.commandPalette
  );

  // Selectors for Library and Settings State
  const textFilter = useSelector(
    libraryService,
    (state) => state.context.textFilter
  );
  const cursor = useSelector(libraryService, (state) => state.context.cursor);
  const settings = useSelector(
    libraryService,
    (state) => state.context.settings
  );
  const isLoading = useSelector(libraryService, (state) =>
    state.matches('loadingFromFS')
  );
  const libraryLoadId = useSelector(
    libraryService,
    (state) => state.context.libraryLoadId
  );
  const rawLibrary = useSelector(
    libraryService,
    (state) => state.context.library
  );
  const storedCategories = useSelector(
    libraryService,
    (state) => state.context.storedCategories
  );
  const storedTags = useSelector(
    libraryService,
    (state) => state.context.storedTags
  );

  // Derived State
  const library = useMemo(
    () =>
      filter(
        libraryLoadId,
        textFilter,
        rawLibrary,
        settings.filters,
        settings.sortBy
      ),
    [libraryLoadId, textFilter, rawLibrary, settings.filters, settings.sortBy]
  );
  const currentItem = useMemo(() => library[cursor], [library, cursor]);
  // const fileType = useMemo(() => currentItem?.path ? getFileType(currentItem.path) : '', [currentItem]); // Uncomment if needed

  // Local State
  const [activeTab, setActiveTab] = useState<TabType>('imageOptions');
  const paletteRef = useRef<HTMLDivElement>(null);
  const { width, height } = useComponentSize(paletteRef); // Observe size changes
  const [computedPosition, setComputedPosition] = useState<{
    left: number;
    top: number;
  }>({ left: -9999, top: -9999 });
  const [positionReady, setPositionReady] = useState(false);

  // Positioning Logic - clamp within viewport with margins using latest measured size
  const getMenuPosition = useCallback(
    (x: number, y: number, w: number, h: number) => {
      const margin = 8;
      const maxLeft = Math.max(margin, window.innerWidth - w - margin);
      const maxTop = Math.max(margin, window.innerHeight - h - margin);
      const clampedLeft = Math.min(Math.max(x, margin), maxLeft);
      const clampedTop = Math.min(Math.max(y, margin), maxTop);
      return { left: clampedLeft, top: clampedTop };
    },
    []
  );

  const recomputePosition = useCallback(() => {
    const element = paletteRef.current;
    if (!element) return;
    // Use bounding rect for most accurate current size; fall back to observed size or minimums
    const rect = element.getBoundingClientRect();
    const paletteWidth = Math.max(rect.width || 0, width || 0, 400);
    const paletteHeight = Math.max(rect.height || 0, height || 0, 200);
    const px = typeof position?.x === 'number' ? position.x : 0;
    const py = typeof position?.y === 'number' ? position.y : 0;
    const next = getMenuPosition(px, py, paletteWidth, paletteHeight);
    setComputedPosition(next);
    setPositionReady(true);
  }, [getMenuPosition, position?.x, position?.y, width, height]);

  // Recompute after mount/show, on content resize, and on window resize
  useLayoutEffect(() => {
    if (!display) return;
    recomputePosition();
  }, [display, recomputePosition]);

  React.useEffect(() => {
    if (!display) return;
    const onResize = () => recomputePosition();
    window.addEventListener('resize', onResize);
    window.addEventListener('orientationchange', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      window.removeEventListener('orientationchange', onResize);
    };
  }, [display, recomputePosition]);

  // Reset readiness when hidden so first paint after reopen is measured/positioned
  React.useEffect(() => {
    if (!display) {
      setPositionReady(false);
      setComputedPosition({ left: -9999, top: -9999 });
    }
  }, [display]);

  // Focus the search input as soon as the palette is shown AND positioned, so
  // the user can start typing immediately. We gate on positionReady (the
  // palette renders visibility:hidden until then — a hidden element can't take
  // focus) and defer one frame so the focus lands after paint and after the
  // event that opened the palette, which could otherwise steal it back.
  React.useEffect(() => {
    if (!display || !positionReady) return undefined;
    const raf = requestAnimationFrame(() => {
      // This callback runs after the frame the palette became visible in, so
      // it is the closest thing to "the user can see it".
      markPalette('painted');
      const input = paletteRef.current?.querySelector<HTMLInputElement>(
        '.commandPaletteSearch input'
      );
      input?.focus();
    });
    return () => cancelAnimationFrame(raf);
  }, [display, positionReady]);

  // Close on Click Outside.
  //
  // In trackpad/touchpad mode the detail view binds its own onClick
  // (cursor advance/decrement). Without intervention the user's click
  // both closes the palette AND lands on the detail handler, jumping
  // to a different media item. Absorb the trailing `click` event in
  // the capture phase so it never reaches the React tree handlers.
  useOnClickOutside(paletteRef, (event) => {
    // Defensive: useOnClickOutside already checks `paletteRef.current
    // .contains(target)`, but that ref-based check has been observed to
    // misfire — clicks on pill × buttons inside the palette were
    // closing it. Walk up from the click target instead. If any
    // ancestor is a `.CommandPalette` (or this element itself is one),
    // the click originated inside and should not close.
    const target = event.target as HTMLElement | null;
    if (target && typeof target.closest === 'function') {
      if (target.closest('.CommandPalette')) {
        return;
      }
    }

    absorbNextClick();

    libraryService.send('HIDE_COMMAND_PALETTE');
  });

  // Window Control Callbacks (using useCallback)
  const handleClose = useCallback(
    () => send('shutdown', []),
    []
  );
  const handleMinimize = useCallback(
    () => send('minimize', []),
    []
  );
  const handleToggleFullscreen = useCallback(
    () => send('toggle-fullscreen', []),
    []
  );

  // Prepare props for child components
  const windowControlsProps: WindowControlsProps = {
    onClose: handleClose,
    onMinimize: handleMinimize,
    onToggleFullscreen: handleToggleFullscreen,
  };

  const actionButtonsProps: ActionButtonsProps = {
    libraryService,
    recursive: settings.recursive,
    playSound: settings.playSound,
    showControls: settings.showControls,
    alwaysOnTop: settings.alwaysOnTop,
  };

  const menuContentAreaProps: Omit<
    MenuContentAreaProps,
    | 'activeTab'
    | 'cursor'
    | 'libraryLength'
    | 'isLoading'
    | 'libraryService'
  > = {
    battleMode: settings.battleMode,
    currentItem: currentItem,
    filterType: 'image', // Default, but MenuContentArea uses activeTab to select SettingsList props
    storedCategories,
    storedTags,
  };

  // --- Render Logic ---
  if (!display) {
    return null;
  }

  // Open-path instrumentation (see ../../palette-trace). `render` is this
  // subtree being built; `position-ready` is after it has been measured and
  // clamped to the viewport, which is when it stops being visibility:hidden.
  markPalette('render');
  if (positionReady) markPalette('position-ready');

  const style: React.CSSProperties = positionReady
    ? {
        left: computedPosition.left,
        top: computedPosition.top,
        visibility: 'visible',
      }
    : { left: -9999, top: -9999, visibility: 'hidden' };

  return (
    <div
      className="CommandPalette"
      ref={paletteRef}
      tabIndex={-1} // Make it focusable if needed, e.g., for keyboard events
      style={style}
    >
      <MenuBar
        windowControlsProps={windowControlsProps}
        {...actionButtonsProps}
      />

      <div className="menuArea">
        <MenuContentArea
          activeTab={activeTab}
          cursor={cursor}
          libraryLength={library.length}
          isLoading={isLoading}
          libraryService={libraryService}
          {...menuContentAreaProps} // Pass battleMode and currentItem
        />
        <TabSelector activeTab={activeTab} onTabSelect={setActiveTab} />
      </div>

      <DeferredCommandPaletteTooltips />
    </div>
  );
};
// Add display name for the main component too for good measure
CommandPalette.displayName = 'CommandPalette';

export default CommandPalette;
