import { useState, useContext, useEffect } from 'react';
import { useSelector } from '@xstate/react';
import { GlobalStateContext } from '../../state';
import { defaultHotkeys } from '../../hotkey-defaults';
import { keyCombo } from '../../key-combo';

import './hotkey-options.css';

// These two act while Shift or Ctrl is held down, which no other key can do.
const HELD = ['toggleTagPreview', 'toggleTagAll'];

// "incrementCursor" -> "Increment cursor", "applyTag1" -> "Apply tag 1"
const label = (action: string) => {
  const words = action.replace(/([A-Z]|\d+)/g, ' $1').toLowerCase();
  return words.charAt(0).toUpperCase() + words.slice(1);
};
const shown = (combo: string) => combo.replace(/^ /, 'space');

export default function HotKeyOptions() {
  const { libraryService } = useContext(GlobalStateContext);
  const hotKeys = useSelector(libraryService, (state) => state.context.hotKeys);
  const [changing, setChanging] = useState<string | null>(null);
  const [refusal, setRefusal] = useState('');

  useEffect(() => {
    if (!changing) return undefined;
    // On the way down to the page, and no further: the press must not also do
    // what the key does now, or close this panel.
    const onKeyDown = (e: KeyboardEvent) => {
      e.preventDefault();
      e.stopImmediatePropagation();
      if (e.key === 'Escape') {
        setChanging(null);
        return;
      }
      const combo = keyCombo(e);
      if (!combo) return;
      const user = Object.keys(hotKeys).find(
        (action) => action !== changing && hotKeys[action] === combo
      );
      if (user) {
        setRefusal(`${shown(combo)} is already used for “${label(user)}”.`);
        return;
      }
      libraryService.send('CHANGE_HOTKEY', { data: { [changing]: combo } });
      setChanging(null);
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [changing, hotKeys, libraryService]);

  return (
    <div className="HotKeyOptions">
      <button
        type="button"
        className="HotKeyReset"
        disabled={!Object.keys(hotKeys).some((key) => hotKeys[key] !== defaultHotkeys[key])}
        onClick={() => {
          setChanging(null);
          libraryService.send('CHANGE_HOTKEY', { data: { ...defaultHotkeys } });
        }}
      >
        Reset shortcuts to defaults
      </button>
      {Object.entries(hotKeys).map(([key, value]) => (
        <div className="HotKeyOption" key={key}>
          <div className="HotKeyOptionKey">{label(key)}</div>
          {HELD.includes(key) ? (
            <div className="HotKeyOptionValue">{shown(value)}</div>
          ) : (
            <button
              type="button"
              className="HotKeyOptionValue"
              aria-label={`${label(key)}: ${shown(value)}. Click to change`}
              onClick={() => {
                setRefusal('');
                setChanging(changing === key ? null : key);
              }}
              onBlur={() => setChanging(null)}
            >
              {changing === key ? 'Press a key, Esc to keep' : shown(value)}
            </button>
          )}
          {changing === key && refusal ? (
            <div className="HotKeyOptionRefusal" role="alert">
              {refusal}
            </div>
          ) : null}
        </div>
      ))}
    </div>
  );
}
