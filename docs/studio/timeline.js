/*
 * slangfx studio — timeline panel.
 *
 * After-Effects-style editing surface: a zoomable time ruler (down to
 * individual frames), stacked tracks holding media / audio / fx clips, and
 * twirl-down property lanes with draggable keyframe diamonds.
 *
 * The timeline owns presentation + interaction state (zoom, scroll,
 * selection, expansion) and mutates the comp model directly, but defers
 * app-level policy — property lists, value setting semantics, playback —
 * to a `host` interface provided by app.js:
 *
 *   comp()                        the comp model
 *   time() / setTime(t)          playhead (comp seconds)
 *   playing()
 *   history                       comp.js History
 *   assetOf(id)                   media asset lookup ({duration} or null)
 *   propList(clip)                [{key,label,min,max,step,unit}] animatable props
 *   getProp(clip,key)             PropTrack | null (not yet created)
 *   valueAt(clip,key)             evaluated value at the playhead
 *   setPropValue(clip,key,v)      set honoring animation state
 *   toggleAnim(clip,key)          stopwatch
 *   toggleKey(clip,key)           add/remove key at playhead
 *   onModelChange({structural})   model mutated (app re-renders + saves)
 *   onSelect()                    selection changed
 *   addMediaAt(files,t,trackIdx)  drag-dropped files
 *   addAssetAt(assetId,t,trackIdx) an asset dragged out of the media bin
 *   retime(clips)                 open the speed / duration dialog
 *   status(msg)
 */

import {
  clipEnd, splitClip, uid, ensureDur, removeEmptyTracks,
  quantize, clamp, trackOf, findClip, EASING_LABELS, sortKeys, upsertKey,
  eachClipProp, effectsOf, reidEffects, hasSource, isAudioEffect,
  clipRate, clipReversed, clipLoopSpan, clipPingPong, clipSourceSpan, retimeClip,
  clipTimeRemap, srcTime, loopSrc, TIME_PROP,
  fitStart, trackWalls, newTrack,
} from './comp.js';
import { clipIcon } from './icons.js';
import { nearestGridLine, nextGridLine, gridLines, gridStep, gridGeometry, gridMode, gridSummary } from './beat-grid.js';

const TRACK_H = 36;
const PROP_H = 24;
const RULER_H = 28;
const HEAD_W = 252;
const SNAP_PX = 11;
const MIN_CLIP_FRAMES = 1;
const END_PAD = 90;   // px of grab-space kept past the comp end
const EDGE_EPS = 1e-4; // two clip edges this close are one cut

const fmtNum = (v) => {
  const n = +v;
  if (!Number.isFinite(n)) return '0';
  return Math.abs(n) >= 100 ? n.toFixed(1).replace(/\.0$/, '') : (+n.toFixed(3)).toString();
};

/** A clip's speed as a percentage — 100% is footage at its native rate. */
export const fmtSpeed = (rate) => `${+(rate * 100).toFixed(2)}%`;

export function fmtTimecode(t, fps) {
  if (!Number.isFinite(t)) return '-:--:--';
  const totalFrames = Math.round(t * fps);
  const f = totalFrames % fps;
  const s = Math.floor(totalFrames / fps);
  const mm = Math.floor(s / 60);
  const ss = s % 60;
  return `${mm}:${String(ss).padStart(2, '0')}:${String(f).padStart(2, '0')}`;
}

/* Wheel deltas arrive in pixels, lines, or pages depending on the browser
 * (Firefox reports lines for a mouse wheel). Native scrolling handles that
 * itself; scrolling by hand has to normalize first. */
function wheelPixels(e, pageH) {
  if (e.deltaMode === 1) return e.deltaY * TRACK_H;
  if (e.deltaMode === 2) return e.deltaY * pageH;
  return e.deltaY;
}

function parseTimecode(text, fps) {
  const parts = text.trim().split(':').map((p) => parseFloat(p));
  if (parts.some((p) => Number.isNaN(p))) return null;
  if (parts.length === 3) return parts[0] * 60 + parts[1] + parts[2] / fps;
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  if (parts.length === 1) return parts[0];
  return null;
}

/* One shared floating context menu (also used by the viewport gizmo). */
let menuEl = null;
function closeMenu() { menuEl?.remove(); menuEl = null; }
/**
 * @param {number} y   top edge for the menu — or, with `above`, the bottom
 *                     edge it should sit on (so it grows upwards).
 * @param {object} [opts] {above:boolean}
 */
export function showMenu(x, y, items, { above = false } = {}) {
  closeMenu();
  menuEl = document.createElement('div');
  menuEl.className = 'ctx-menu';
  for (const it of items) {
    if (it === '-') {
      const hr = document.createElement('div');
      hr.className = 'ctx-sep';
      menuEl.appendChild(hr);
      continue;
    }
    const row = document.createElement('div');
    row.className = 'ctx-item' + (it.checked ? ' checked' : '') + (it.danger ? ' danger' : '')
      + (it.disabled ? ' disabled' : '');
    row.addEventListener('pointerdown', (e) => e.stopPropagation());
    row.addEventListener('click', () => { if (it.disabled) return; closeMenu(); it.action(); });
    if (it.icon || it.trailing || it.detail) {
      // Structured row: optional leading icon (inline SVG string), an
      // optional description line under the label, and an optional secondary
      // action button at the right edge (e.g. delete).
      row.classList.add('has-trail');
      if (it.icon) {
        const ico = document.createElement('span');
        ico.className = 'ctx-ico';
        ico.innerHTML = it.icon;
        row.appendChild(ico);
      }
      const lab = document.createElement('span');
      lab.className = 'ctx-label';
      if (it.detail) {
        row.classList.add('has-detail');
        const title = document.createElement('span');
        title.className = 'ctx-title';
        title.textContent = it.label;
        const det = document.createElement('span');
        det.className = 'ctx-detail';
        det.textContent = it.detail;
        lab.append(title, det);
      } else {
        lab.textContent = it.label;
      }
      row.appendChild(lab);
      if (it.trailing) {
        const btn = document.createElement('button');
        btn.className = 'ctx-trail' + (it.trailing.danger ? ' danger' : '');
        btn.textContent = it.trailing.label;
        if (it.trailing.title) btn.title = it.trailing.title;
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          closeMenu();
          it.trailing.action();
        });
        row.appendChild(btn);
      }
    } else {
      row.textContent = it.label;
    }
    menuEl.appendChild(row);
  }
  document.body.appendChild(menuEl);
  const r = menuEl.getBoundingClientRect();
  // Grow upwards from `y` when asked (the ＋ Layer button lives at the
  // bottom of the window, where down is always the wrong way), and flip up
  // anyway if opening downwards would run off the bottom edge.
  let top = above ? y - r.height : y;
  if (!above && top + r.height > innerHeight - 6) top = y - r.height;
  menuEl.style.left = `${Math.max(6, Math.min(x, innerWidth - r.width - 6))}px`;
  menuEl.style.top = `${Math.max(6, Math.min(top, innerHeight - r.height - 6))}px`;
}
document.addEventListener('pointerdown', (e) => {
  if (menuEl && !menuEl.contains(e.target)) closeMenu();
});

export class Timeline {
  constructor(root, host) {
    this.host = host;
    this.pps = 60;                 // pixels per second
    this.snap = true;
    this.follow = true;            // auto-scroll during playback
    this.selClips = new Set();     // clip ids
    this.selKeys = new Set();      // key objects
    this.keyOwners = new Map();    // key object -> {clip, prop}
    this.expanded = new Set();     // clip ids with property lanes shown
    this.animInputs = [];          // [{clip, key, input}] refreshed per frame
    this.tool = 'select';          // 'select' | 'razor' (click a clip to cut it)
    this._buildDom(root);
    this._bindGlobal();
  }

  /* ---- DOM scaffold ------------------------------------------------- */

  _buildDom(root) {
    root.classList.add('tl');
    root.innerHTML = `
      <div class="tl-toolbar">
        <button class="btn tl-tb" data-act="home" title="to start (Home)">⏮</button>
        <button class="btn tl-tb" data-act="prev" title="previous frame (←)">◀</button>
        <button class="btn tl-tb tl-play" data-act="play" title="play / pause (Space)">▶</button>
        <button class="btn tl-tb" data-act="next" title="next frame (→)">▶</button>
        <button class="btn tl-tb" data-act="end" title="to end (End)">⏭</button>
        <input class="tl-time" spellcheck="false" title="playhead — m:ss:ff, editable">
        <span class="tl-sep"></span>
        <button class="btn tl-tb" data-act="split" title="split clip(s) at playhead (S)">✂</button>
        <button class="btn tl-tb tl-toggle" data-act="razor" title="split tool (C) — click a clip to cut it there · Shift+click cuts every track · Esc to leave">🔪</button>
        <button class="btn tl-tb tl-toggle" data-act="snap" title="snapping (frames, edges, playhead)">🧲</button>
        <button class="btn tl-tb tl-toggle" data-act="loop" title="loop playback">🔁</button>
        <span class="tl-sep"></span>
        <button class="btn tl-tb tl-toggle" data-act="grid-lines" title="show / hide the beat grid lines (snapping still works while they're hidden)">▥</button>
        <button class="btn tl-tb tl-beat-edit" data-act="beat-edit" title="cut to the beat — re-edit every track onto the snap track’s beat grid… (Shift+click: again with the last settings)">♩✂</button>
        <span class="tl-flex"></span>
        <span class="tl-zoom-label" title="timeline zoom"></span>
        <button class="btn tl-tb" data-act="zoom-out" title="zoom out (−)">−</button>
        <input type="range" class="tl-zoom" min="0" max="1" step="0.001" title="zoom — Ctrl+wheel on the timeline also zooms">
        <button class="btn tl-tb" data-act="zoom-in" title="zoom in (+)">＋</button>
        <button class="btn tl-tb" data-act="fit" title="fit whole comp">Fit</button>
      </div>
      <div class="tl-main">
        <div class="tl-heads">
          <div class="tl-corner">
            <button class="btn tl-add-layer" title="new layer — an adjustment layer for effects, a shape you draw on the preview, or a text title">＋ Layer</button>
          </div>
          <div class="tl-head-rows"></div>
        </div>
        <div class="tl-scroll">
          <div class="tl-content">
            <canvas class="tl-ruler"></canvas>
            <div class="tl-rows"></div>
            <div class="tl-gridwrap"><canvas class="tl-grid"></canvas></div>
            <div class="tl-playhead"><div class="tl-ph-cap"></div></div>
            <div class="tl-cutline" hidden><div class="tl-cut-tag"></div><div class="tl-cut-mark"></div></div>
          </div>
        </div>
      </div>
      <div class="tl-nav">
        <div class="tl-nav-pad"></div>
        <div class="tl-nav-track" title="visible range — drag to pan, drag an edge to zoom, double-click to fit">
          <canvas class="tl-nav-map"></canvas>
          <div class="tl-nav-ph"></div>
          <div class="tl-nav-win">
            <span class="tl-nav-grip l"></span>
            <span class="tl-nav-grip r"></span>
          </div>
        </div>
      </div>`;
    this.root = root;
    this.$ = (sel) => root.querySelector(sel);
    this.toolbar = this.$('.tl-toolbar');
    this.playBtn = this.$('.tl-play');
    this.nextBtn = root.querySelectorAll('[data-act=next]')[0];
    this.timeInput = this.$('.tl-time');
    this.zoomSlider = this.$('.tl-zoom');
    this.zoomLabel = this.$('.tl-zoom-label');
    this.headsEl = this.$('.tl-heads');
    this.headRows = this.$('.tl-head-rows');
    this.scrollEl = this.$('.tl-scroll');
    this.contentEl = this.$('.tl-content');
    this.ruler = this.$('.tl-ruler');
    this.rowsEl = this.$('.tl-rows');
    this.gridCanvas = this.$('.tl-grid');
    this.playheadEl = this.$('.tl-playhead');
    this.cutLine = this.$('.tl-cutline');
    this.navEl = this.$('.tl-nav-track');
    this.navMap = this.$('.tl-nav-map');
    this.navWin = this.$('.tl-nav-win');
    this.navPh = this.$('.tl-nav-ph');

    this.toolbar.addEventListener('click', (e) => {
      const act = e.target.closest('[data-act]')?.dataset.act;
      if (act) this._toolbarAction(act, e);
    });
    // "+ Layer" heads the layer-name column, so it sits in the corner cell
    // above the rows it creates. The host owns what a layer actually is.
    this.$('.tl-add-layer').addEventListener('click', (e) => {
      this.host.addLayerMenu?.(e.currentTarget);
    });
    // Right-clicking empty timeline space offers the same menu. Clips and
    // keyframes have their own, and the toolbar/corner are already buttons.
    this.root.addEventListener('contextmenu', (e) => {
      if (e.target.closest('.tl-clip, .tl-kf, .tl-kf-nav, .tl-toolbar, .tl-corner')) return;
      e.preventDefault();
      this.host.addLayerMenu?.({ x: e.clientX, y: e.clientY });
    });
    this.zoomSlider.addEventListener('input', () => {
      const [lo, hi] = this._zoomRange();
      const pps = lo * (hi / lo) ** parseFloat(this.zoomSlider.value);
      this._setZoom(pps, this.host.time());
    });
    this.timeInput.addEventListener('keydown', (e) => {
      e.stopPropagation();
      if (e.key === 'Enter') {
        const t = parseTimecode(this.timeInput.value, this.host.comp().fps);
        if (t != null) this.host.setTime(t);
        this.timeInput.blur();
      } else if (e.key === 'Escape') this.timeInput.blur();
    });

    this.scrollEl.addEventListener('scroll', () => {
      this._rowBottoms = null;   // cached drag hit-test rects moved
      this.headRows.style.transform = `translateY(${-this.scrollEl.scrollTop}px)`;
      this._drawRuler();
      this._syncNav();
      this._updateCutLine();
    });
    new ResizeObserver(() => {
      this._drawRuler();
      this._syncZoomSlider();
      this._drawNavMap();
    }).observe(this.scrollEl);

    /* Wheel over the lanes zooms around the cursor — the timeline's own
     * axis is time, so that's what the wheel should move through. The
     * horizontal scrollbar is gone (the nav bar below replaces it), so
     * trackpad deltaX pans instead, and Shift/Alt keeps the wheel on the
     * track list for comps too tall to fit. */
    this.scrollEl.addEventListener('wheel', (e) => {
      if (e.shiftKey || e.altKey) return;                  // vertical scroll
      if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        e.preventDefault();
        this.scrollEl.scrollLeft += e.deltaX;
        return;
      }
      if (!e.deltaY) return;
      e.preventDefault();
      const t = this._timeAtClientX(e.clientX);
      // Trackpads send many small deltas; scale the step by how big the
      // notch was so a mouse wheel still moves in confident jumps.
      const k = Math.min(Math.abs(e.deltaY) / 100, 1.5);
      this._setZoom(this.pps * (e.deltaY < 0 ? 1 + 0.25 * k : 1 / (1 + 0.25 * k)), t, e.clientX);
    }, { passive: false });

    /* The lanes hijack the wheel for zoom, so the layer-name column is the
     * plain vertical scroller for comps taller than the panel: wheel
     * anywhere over the heads moves the track list, and the lanes follow
     * through the shared scroll handler (which re-syncs the transform). */
    this.headsEl.addEventListener('wheel', (e) => {
      const max = this.scrollEl.scrollHeight - this.scrollEl.clientHeight;
      if (max <= 0) return;
      const dy = wheelPixels(e, this.scrollEl.clientHeight);
      if (!dy) return;
      e.preventDefault();
      this.scrollEl.scrollTop = clamp(this.scrollEl.scrollTop + dy, 0, max);
    }, { passive: false });

    this._bindNav();

    // Ruler scrubbing.
    this.ruler.addEventListener('pointerdown', (e) => {
      this.ruler.setPointerCapture(e.pointerId);
      this._scrubbing = true;
      this.host.setTime(this._timeAtClientX(e.clientX));
    });
    this.ruler.addEventListener('pointermove', (e) => {
      if (this._scrubbing) this.host.setTime(this._timeAtClientX(e.clientX));
    });
    this.ruler.addEventListener('pointerup', () => { this._scrubbing = false; });

    // Drag-drop media straight onto the timeline at the drop position —
    // OS files, or an already-imported asset dragged out of the media bin.
    this.scrollEl.addEventListener('dragover', (e) => { e.preventDefault(); e.stopPropagation(); });
    this.scrollEl.addEventListener('drop', (e) => {
      e.preventDefault();
      e.stopPropagation();
      const t = Math.max(0, this._timeAtClientX(e.clientX));
      const assetId = e.dataTransfer.getData('application/x-lowkey-asset');
      // Bin assets get a track of their own, even when dropped over a clip.
      if (assetId)
        this.host.addAssetAt(assetId, this._snapTime(t), null);
      else if (e.dataTransfer.files.length)
        this.host.addMediaAt([...e.dataTransfer.files], this._snapTime(t), this._trackIndexAtClientY(e.clientY));
    });

    // Split tool: the line follows the pointer, and a press anywhere on the
    // lanes is a cut — caught before clips, handles and keyframes see it.
    this.scrollEl.addEventListener('pointermove', (e) => this._updateCutLine(e));
    this.scrollEl.addEventListener('pointerleave', () => { this._cutPtr = null; this._updateCutLine(); });
    this.rowsEl.addEventListener('pointerdown', (e) => {
      if (this.tool !== 'razor' || e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();
      const { t, clip } = this._cutTarget(e.clientX, e.target.closest?.('.tl-clip'), e.shiftKey);
      if (e.shiftKey) this.cutAt(t);
      else if (clip) this.cutAt(t, clip.id);
    }, true);
    for (const ev of ['click', 'dblclick'])
      this.rowsEl.addEventListener(ev, (e) => { if (this.tool === 'razor') e.stopPropagation(); }, true);

    // Empty lane space: a click clears the selection, a drag box-selects
    // (scrolling at the edges). Razor presses never get here — the capture
    // handler above stops them.
    this.scrollEl.addEventListener('pointerdown', (e) => this._marqueeStart(e));
  }

  /** While an inspector grip is being dragged, intercept only that drag
   * before the normal media drop handlers. A track name is unambiguous
   * only on a one-clip track. null means create an adjustment layer. */
  beginEffectDrag(grip, accepts, move) {
    const add = this.$('.tl-add-layer');
    const label = add.textContent;
    const targets = new Map();
    const offer = (el, clip) => {
      if (!accepts(clip)) return;
      targets.set(el, clip);
      el.classList.add('fx-drop-ready');
    };
    const comp = this.host.comp();
    const byId = new Map();
    for (const track of comp.tracks) for (const clip of track.clips) byId.set(clip.id, clip);
    for (const el of this.rowsEl.querySelectorAll('.tl-clip')) {
      const clip = byId.get(el.dataset.clipId);
      if (clip) offer(el, clip);
    }
    for (const el of this.headRows.querySelectorAll('.tl-head-row.track')) {
      const clips = comp.tracks[+el.dataset.trackIdx]?.clips;
      if (clips?.length === 1) offer(el, clips[0]);
    }
    offer(add, null);
    if (targets.has(add)) add.textContent = '＋ New adjustment layer';

    let hover = null;
    const clear = () => {
      hover?.classList.remove('fx-drop-over');
      hover = null;
    };
    const finish = () => {
      clear();
      for (const el of targets.keys()) el.classList.remove('fx-drop-ready');
      add.textContent = label;
      grip.removeEventListener('dragend', finish);
      document.removeEventListener('dragstart', finish, true);
      document.removeEventListener('dragover', drag, true);
      document.removeEventListener('drop', drag, true);
      document.removeEventListener('dragleave', leave, true);
    };
    const leave = e => { if (!e.relatedTarget) clear(); };
    const drag = e => {
      // Parameter compilation can replace the inspector mid-drag. Don't
      // capture later file drops if the detached grip misses dragend.
      if (!e.dataTransfer.types.includes('application/x-lowkey-effects')) return finish();
      const el = e.target.closest?.('.fx-drop-ready');
      e.preventDefault();
      e.stopPropagation();
      if (hover !== el) clear();
      const valid = targets.has(el);
      e.dataTransfer.dropEffect = valid ? 'move' : 'none';
      if (e.type === 'drop') {
        finish();
        if (valid) move(targets.get(el));
      } else if (valid) {
        hover = el;
        hover.classList.add('fx-drop-over');
      }
    };
    grip.addEventListener('dragend', finish);
    document.addEventListener('dragstart', finish, true);
    document.addEventListener('dragover', drag, true);
    document.addEventListener('drop', drag, true);
    document.addEventListener('dragleave', leave, true);
  }

  _toolbarAction(act, e = null) {
    const h = this.host;
    const frame = 1 / h.comp().fps;
    switch (act) {
      case 'home': h.setTime(0); break;
      case 'end': h.setTime(h.comp().dur); break;
      case 'prev': h.setTime(h.time() - frame); break;
      case 'next': h.setTime(h.time() + frame); break;
      case 'play': h.togglePlay(); break;
      case 'split': this.splitAtPlayhead(); break;
      case 'razor': this.setTool(this.tool === 'razor' ? 'select' : 'razor'); break;
      case 'snap': this.snap = !this.snap; this._syncToggles(); break;
      case 'loop': h.toggleLoop(); this._syncToggles(); break;
      // Cut every track to the beat: the dialog, or Shift+click to run it
      // again straight away with the last settings (a new shuffle, say).
      case 'beat-edit': h.beatEdit?.({ again: !!e?.shiftKey }); break;
      // The same flag as the Snap grid section's "show lines" box, and the
      // same undoable edit, so the two never disagree.
      case 'grid-lines': {
        const comp = h.comp();
        if (!comp.grid) { h.status('no beat grid — right-click the music → Use as snap track'); break; }
        const show = comp.grid.show === false;
        h.history.record(comp, () => { comp.grid.show = show; });
        h.onModelChange({ structural: false });
        h.status(show ? 'beat grid lines shown' : 'beat grid lines hidden — snapping still follows the grid');
        break;
      }
      case 'zoom-in': this._setZoom(this.pps * 1.5, h.time()); break;
      case 'zoom-out': this._setZoom(this.pps / 1.5, h.time()); break;
      case 'fit': this.zoomFit(); break;
    }
  }

  _syncToggles() {
    this.root.querySelector('[data-act=snap]').classList.toggle('active', this.snap);
    this.root.querySelector('[data-act=razor]').classList.toggle('active', this.tool === 'razor');
    this.root.querySelector('[data-act=loop]').classList.toggle('active', this.host.looping());
    const grid = this.host.comp().grid;
    const gl = this.root.querySelector('[data-act=grid-lines]');
    gl.disabled = !grid;
    gl.classList.toggle('active', !!grid && grid.show !== false);
  }

  _bindGlobal() {
    document.addEventListener('keydown', (e) => {
      if (e.target.matches?.('input, textarea, select, [contenteditable]')) return;
      const h = this.host;
      const frame = 1 / h.comp().fps;
      const step = e.shiftKey ? 10 * frame : frame;
      if (e.code === 'Space') { e.preventDefault(); h.togglePlay(); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); h.setTime(h.time() - step); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); h.setTime(h.time() + step); }
      else if (e.key === 'Home') { e.preventDefault(); h.setTime(0); }
      else if (e.key === 'End') { e.preventDefault(); h.setTime(h.comp().dur); }
      else if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === 'd') {
        e.preventDefault();   // the browser's own Ctrl+D is "bookmark this page"
        this.duplicateSelection();
      }
      else if ((e.key === 's' || e.key === 'S') && !e.ctrlKey && !e.metaKey && !e.altKey) this.splitAtPlayhead();
      else if ((e.key === 'c' || e.key === 'C') && !e.ctrlKey && !e.metaKey && !e.altKey) this.setTool(this.tool === 'razor' ? 'select' : 'razor');
      else if (e.key === 'Escape' && this.tool === 'razor') this.setTool('select');
      else if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); this.deleteSelection(); }
      else if ((e.key === '=' || e.key === '+') && !e.ctrlKey) this._setZoom(this.pps * 1.5, h.time());
      else if (e.key === '-' && !e.ctrlKey) this._setZoom(this.pps / 1.5, h.time());
      else if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === 'z') { e.preventDefault(); h.undo(); }
      else if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === 'y' || (e.shiftKey && e.key.toLowerCase() === 'z'))) { e.preventDefault(); h.redo(); }
    });
  }

  /* ---- coordinates --------------------------------------------------- */

  _timeToX(t) { return t * this.pps; }
  _xToTime(x) { return x / this.pps; }

  _timeAtClientX(clientX) {
    const rect = this.scrollEl.getBoundingClientRect();
    return this._xToTime(clientX - rect.left + this.scrollEl.scrollLeft);
  }

  _trackIndexAtClientY(clientY) {
    // Row bottoms are cached until the next render or scroll: reading them
    // after a render forced a full timeline layout on every pointermove.
    this._rowBottoms ??= [...this.rowsEl.querySelectorAll('.tl-row.track')]
      .map((row) => row.getBoundingClientRect().bottom);
    const bottoms = this._rowBottoms;
    for (let i = 0; i < bottoms.length; i++) if (clientY < bottoms[i]) return i;
    return bottoms.length ? bottoms.length - 1 : null;
  }

  /** Re-render at most once per frame (drags fire pointermove far faster —
   * up to 1000 Hz on gaming mice — and each render rebuilds the rows). */
  _renderSoon() {
    if (this._renderQueued) return;
    this._renderQueued = requestAnimationFrame(() => {
      this._renderQueued = 0;
      this.render();
    });
  }

  /** Nearest magnet target (clip edges / playhead / comp bounds) within
   * snapping reach of `t`, or null. */
  _magnetTarget(t, { excludeClip = null, excludeIds = null, extraTargets = [] } = {}) {
    if (!this.snap) return null;
    const comp = this.host.comp();
    const targets = [0, comp.dur, this.host.time(), ...extraTargets];
    for (const track of comp.tracks)
      for (const c of track.clips) {
        if (c === excludeClip || excludeIds?.has(c.id)) continue;
        targets.push(c.start, clipEnd(c));
      }
    const thresh = SNAP_PX / this.pps;
    let best = null;
    let bestD = Infinity;
    for (const target of targets) {
      const d = Math.abs(t - target);
      if (d < thresh && d < bestD) { best = target; bestD = d; }
    }
    return best;
  }

  /** The snap track's musical grid, or null when there is none (or it is
   * switched off). Resolved from the comp each call: the grid is derived
   * from the clip it names, so moving that clip moves the grid. */
  _activeGrid() {
    const comp = this.host.comp();
    const grid = comp.grid;
    if (!grid || grid.enabled === false) return null;
    const clip = findClip(comp, grid.clipId)?.clip;
    return clip && gridStep(grid, clip) > 0 ? { grid, clip } : null;
  }

  /** The nearest grid line within snapping reach of t, or null. */
  _gridTarget(t) {
    const g = this.snap ? this._activeGrid() : null;
    if (!g) return null;
    const line = nearestGridLine(g.grid, g.clip, t);
    return line != null && Math.abs(line - t) < SNAP_PX / this.pps ? line : null;
  }

  /** A clip edge's snap target: the nearer of its magnet (another clip's
   * edge, the playhead) and the beat grid, a grid line taking ties — so a
   * dragged clip lands on a drum hit as readily as on a neighbour. Null
   * when neither is in reach. */
  _edgeTarget(t, opts = {}) {
    const m = this._magnetTarget(t, opts);
    const line = this._gridTarget(t);
    if (line == null) return m;
    if (m == null || Math.abs(line - t) <= Math.abs(m - t) + 1e-9) return line;
    return m;
  }

  /** Magnet targets (clip edges, playhead) and the beat grid compete: the
   * nearest within reach wins, a grid line taking ties. Failing both, the
   * frame grid is the fallback. */
  _snapTime(t, opts = {}) {
    const m = this._magnetTarget(t, opts);
    const g = this.snap ? this._activeGrid() : null;
    if (g) {
      const line = nearestGridLine(g.grid, g.clip, t);
      if (line != null && Math.abs(line - t) < SNAP_PX / this.pps
          && (m == null || Math.abs(line - t) <= Math.abs(m - t) + 1e-9))
        return Math.max(0, line);
    }
    if (m != null) return Math.max(0, m);
    return Math.max(0, quantize(t, this.host.comp().fps));
  }

  /* ---- zoom ----------------------------------------------------------- */

  _zoomRange() {
    // Fit leaves END_PAD after the comp end so edge handles stay grabbable.
    const w = Math.max(this.scrollEl.clientWidth - END_PAD - 8, 100);
    const comp = this.host.comp();
    const lo = Math.max(1e-3, w / Math.max(comp.dur, 0.5));
    const hi = Math.max(lo * 1.001, comp.fps * 80);  // ≥ 80 px per frame
    return [lo, hi];
  }

  _setZoom(pps, anchorTime = null, anchorClientX = null) {
    const [lo, hi] = this._zoomRange();
    pps = clamp(pps, lo, hi);
    if (pps === this.pps) return;
    let anchorPx;
    if (anchorTime != null) {
      anchorPx = anchorClientX != null
        ? anchorClientX - this.scrollEl.getBoundingClientRect().left
        : clamp(this._timeToX(anchorTime) - this.scrollEl.scrollLeft, 0, this.scrollEl.clientWidth);
    }
    this.pps = pps;
    this.render();
    if (anchorTime != null)
      this.scrollEl.scrollLeft = Math.max(0, this._timeToX(anchorTime) - anchorPx);
    this._drawRuler();
    this._syncNav();
  }

  _syncZoomSlider() {
    const [lo, hi] = this._zoomRange();
    this.pps = clamp(this.pps, lo, hi);
    this.zoomSlider.value = String(clamp(Math.log(this.pps / lo) / Math.log(hi / lo), 0, 1));
    const ppf = this.pps / this.host.comp().fps;
    this.zoomLabel.textContent = ppf >= 4 ? `${ppf.toFixed(0)} px/frame` : `${this.pps.toFixed(0)} px/s`;
  }

  zoomFit() {
    const [lo] = this._zoomRange();
    this.pps = lo;
    this.render();
    this.scrollEl.scrollLeft = 0;
    this._drawRuler();
    this._syncNav();
  }

  /* ---- navigator -------------------------------------------------------
   * A minimap under the lanes, standing in for the horizontal scrollbar it
   * replaces: the whole comp is the bar, the lit window is what you can
   * currently see. Drag the window to pan, drag either end to widen or
   * narrow the view (that IS the zoom), click anywhere to jump there.
   *
   * The window is derived state — scrollLeft and pps are still the truth —
   * so anything that scrolls or zooms lands here through _syncNav(). */

  /** Seconds spanned by the nav bar: the whole comp, always. It must NOT
   * depend on zoom — the lanes' trailing END_PAD is a pixel amount, so
   * folding it in here would rescale the map every time you zoomed and the
   * clips would visibly slide. Full width = comp duration, full stop; the
   * window is what moves. */
  _navSpan() {
    return Math.max(this.host.comp().dur, 1e-3);
  }

  _syncNav() {
    if (!this.navEl) return;
    const w = this.navEl.clientWidth;
    if (!w) return;
    this._navW = w;
    const span = this._navSpan();
    const view = this.scrollEl.clientWidth / this.pps;
    const t0 = this.scrollEl.scrollLeft / this.pps;
    const left = clamp((t0 / span) * w, 0, w);
    const width = clamp((view / span) * w, 8, w - left);
    this.navWin.style.left = `${left}px`;
    this.navWin.style.width = `${width}px`;
    this.navWin.classList.toggle('full', width >= w - 1);
    this._syncNavPlayhead();
  }

  /* Called every frame with the playhead, so it touches nothing but one
   * style property (the bar's width is cached by _syncNav). */
  _syncNavPlayhead() {
    if (!this.navPh || !this._navW) return;
    const w = this._navW;
    this.navPh.style.left = `${clamp((this.host.time() / this._navSpan()) * w, 0, w)}px`;
  }

  /** The clip overview. Cheap enough to redraw with every render(): it's a
   * handful of rounded rects at bar resolution. */
  _drawNavMap() {
    if (!this.navMap) return;
    const w = this.navEl.clientWidth;
    const h = this.navEl.clientHeight;
    if (!w || !h) return;
    const dpr = devicePixelRatio || 1;
    if (this.navMap.width !== Math.round(w * dpr) || this.navMap.height !== Math.round(h * dpr)) {
      this.navMap.width = Math.round(w * dpr);
      this.navMap.height = Math.round(h * dpr);
      this.navMap.style.width = `${w}px`;
      this.navMap.style.height = `${h}px`;
    }
    const ctx = this.navMap.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const comp = this.host.comp();
    const span = this._navSpan();
    const tracks = comp.tracks.filter((t) => t.clips.length);
    if (!tracks.length) return;
    const pad = 2;
    const rowH = Math.max(1, (h - pad * 2) / tracks.length);
    const barH = Math.max(1, Math.min(rowH - 1, 4));
    const COLORS = { media: '#3d6a9c', fx: '#7a5cb0', audio: '#3e9484' };
    tracks.forEach((track, i) => {
      const y = pad + i * rowH + (rowH - barH) / 2;
      for (const clip of track.clips) {
        const x = (clip.start / span) * w;
        const cw = Math.max(1.5, (clip.dur / span) * w);
        ctx.fillStyle = COLORS[clip.kind] ?? '#3d6a9c';
        ctx.globalAlpha = track.hidden ? 0.35 : 0.9;
        ctx.fillRect(x, y, cw, barH);
      }
    });
    ctx.globalAlpha = 1;
  }

  _bindNav() {
    const track = this.navEl;
    if (!track) return;
    new ResizeObserver(() => { this._drawNavMap(); this._syncNav(); }).observe(track);

    const timeAt = (clientX) => {
      const r = track.getBoundingClientRect();
      return clamp((clientX - r.left) / Math.max(r.width, 1), 0, 1) * this._navSpan();
    };
    /** Show [t0, t0 + view] — zoom follows from how wide the window is. */
    const showRange = (t0, view) => {
      const [lo, hi] = this._zoomRange();
      const pps = clamp(this.scrollEl.clientWidth / Math.max(view, 1e-3), lo, hi);
      if (pps !== this.pps) {
        this.pps = pps;
        this.render();
      }
      this.scrollEl.scrollLeft = Math.max(0, t0 * this.pps);
      this._drawRuler();
      this._syncNav();
    };

    track.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      const view = this.scrollEl.clientWidth / this.pps;
      const t0 = this.scrollEl.scrollLeft / this.pps;
      const grip = e.target.closest('.tl-nav-grip');
      const mode = grip ? (grip.classList.contains('l') ? 'l' : 'r')
        : e.target.closest('.tl-nav-win') ? 'pan' : 'jump';
      let start = { t: timeAt(e.clientX), t0, t1: t0 + view };
      if (mode === 'jump') {
        // Clicking bare bar centres the view there, then keeps panning.
        const nt0 = Math.max(0, start.t - view / 2);
        showRange(nt0, view);
        start = { t: start.t, t0: nt0, t1: nt0 + view };
      }
      try { track.setPointerCapture(e.pointerId); } catch {}
      track.classList.add('dragging');
      const move = (ev) => {
        const t = timeAt(ev.clientX);
        const d = t - start.t;
        const minView = this.scrollEl.clientWidth / this._zoomRange()[1];
        if (mode === 'l') {
          const nt0 = clamp(start.t0 + d, 0, start.t1 - minView);
          showRange(nt0, start.t1 - nt0);
        } else if (mode === 'r') {
          const nt1 = Math.max(start.t0 + minView, start.t1 + d);
          showRange(start.t0, nt1 - start.t0);
        } else {
          showRange(Math.max(0, start.t0 + d), start.t1 - start.t0);
        }
      };
      // Window-level, not capture-based: a drag that leaves the bar (or
      // the window) must still steer it.
      const up = () => {
        track.classList.remove('dragging');
        removeEventListener('pointermove', move);
        removeEventListener('pointerup', up);
        removeEventListener('pointercancel', up);
      };
      addEventListener('pointermove', move);
      addEventListener('pointerup', up);
      addEventListener('pointercancel', up);
      e.preventDefault();
    });

    track.addEventListener('dblclick', () => this.zoomFit());

    // Wheel on the bar zooms too, about the middle of the visible window.
    track.addEventListener('wheel', (e) => {
      e.preventDefault();
      const mid = (this.scrollEl.scrollLeft + this.scrollEl.clientWidth / 2) / this.pps;
      const k = Math.min(Math.abs(e.deltaY) / 100, 1.5);
      this._setZoom(this.pps * (e.deltaY < 0 ? 1 + 0.25 * k : 1 / (1 + 0.25 * k)), mid);
    }, { passive: false });
  }

  /* ---- ruler ----------------------------------------------------------- */

  _drawRuler() {
    const canvas = this.ruler;
    const w = this.scrollEl.clientWidth;
    const dpr = devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(RULER_H * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(RULER_H * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${RULER_H}px`;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const comp = this.host.comp();
    const fps = comp.fps;
    const x0 = this.scrollEl.scrollLeft;
    const styles = getComputedStyle(this.root);
    ctx.fillStyle = styles.getPropertyValue('--tl-ruler-bg') || '#14161b';
    ctx.fillRect(0, 0, w, RULER_H);

    // Pick a major step giving labels ≥ 64 px apart; sub-second steps are
    // whole frame counts so frame boundaries stay honest.
    const steps = [1 / fps, 2 / fps, 5 / fps, 10 / fps, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
    let step = steps[steps.length - 1];
    for (const s of steps) if (s * this.pps >= 64) { step = s; break; }
    const minor = step * this.pps >= 320 ? step / 10 : step / (step >= 1 ? 5 : 2);
    const frameW = this.pps / fps;

    // Frame grid when zoomed close.
    if (frameW >= 5) {
      ctx.fillStyle = 'rgba(255,255,255,0.06)';
      const first = Math.floor(x0 / frameW);
      for (let f = first; f * frameW < x0 + w; f++) {
        const x = f * frameW - x0;
        ctx.fillRect(x, RULER_H - 5, 1, 5);
      }
    }

    ctx.fillStyle = 'rgba(255,255,255,0.22)';
    const firstMinor = Math.floor(x0 / (minor * this.pps));
    for (let i = firstMinor; i * minor * this.pps < x0 + w; i++) {
      const x = i * minor * this.pps - x0;
      ctx.fillRect(x, RULER_H - 9, 1, 9);
    }

    ctx.font = '10px "Segoe UI", system-ui, sans-serif';
    ctx.textBaseline = 'top';
    const firstMajor = Math.floor(x0 / (step * this.pps));
    for (let i = firstMajor; i * step * this.pps < x0 + w; i++) {
      const t = i * step;
      const x = t * this.pps - x0;
      ctx.fillStyle = 'rgba(255,255,255,0.4)';
      ctx.fillRect(x, RULER_H - 13, 1, 13);
      ctx.fillStyle = t > comp.dur + 1e-9 ? 'rgba(200,205,215,0.3)' : 'rgba(200,205,215,0.85)';
      const label = step < 1 ? fmtTimecode(t, fps) : fmtTimecode(t, fps).replace(/:\d\d$/, '');
      ctx.fillText(label, x + 4, 3);
    }

    // Out-of-comp shade.
    const endX = comp.dur * this.pps - x0;
    if (endX < w) {
      ctx.fillStyle = 'rgba(0,0,0,0.35)';
      ctx.fillRect(Math.max(endX, 0), 0, w, RULER_H);
    }

    this._drawGrid(ctx, w, x0);
  }

  /* ---- beat grid -------------------------------------------------------
   * The snap track's bars/beats/subdivisions, as ticks on the ruler and
   * faint lines across the lanes. The lane canvas is viewport-sized and
   * sticky (a full-length canvas would blow the browser's size limit on a
   * long comp at high zoom), so it is repainted on scroll like the ruler. */

  _drawGrid(rulerCtx, w, x0) {
    const canvas = this.gridCanvas;
    const g = this._activeGrid();
    const showLines = g && g.grid.show !== false;
    const h = Math.max(0, this.scrollEl.clientHeight - RULER_H);
    const dpr = devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (!g) return;

    const step = gridStep(g.grid, g.clip);
    // Thin by on-screen density: past ~6px apart, subdivisions give way to
    // beats, and beats to bars, so the grid never turns into a wash. Drum
    // hits thin by strength instead — zoomed out, only the hard ones show.
    let minKind = 0;                                   // 0 sub · 1 beat · 2 bar
    const beatPx = (60 / g.grid.bpm / clipRate(g.clip)) * this.pps;
    const dense = step * this.pps < 6;
    if (dense) minKind = beatPx < 6 ? 2 : 1;
    const rank = { sub: 0, beat: 1, bar: 2, hit: 2 };
    const hits = gridMode(g.grid) === 'hits';
    const comp = this.host.comp();
    const lines = gridLines(g.grid, g.clip, x0 / this.pps, (x0 + w) / this.pps, 6000);
    for (const { t, kind, s, band } of lines) {
      if (rank[kind] < minKind || t < -1e-9 || t > comp.dur + 1e-9) continue;
      if (hits && dense && s < (beatPx < 6 ? 0.7 : 0.4)) continue;
      const x = Math.round(t * this.pps - x0) + 0.5;
      if (kind === 'hit') {
        // Kick teal, snare amber, hat pale; taller and brighter the harder it lands.
        const rgb = band === 0 ? '63,208,192' : band === 1 ? '255,176,80' : '200,205,225';
        rulerCtx.fillStyle = `rgba(${rgb},${(0.45 + 0.55 * s).toFixed(2)})`;
        rulerCtx.fillRect(x - 0.5, 0, 1, Math.round(3 + 6 * s));
        if (!showLines) continue;
        ctx.fillStyle = `rgba(${rgb},${(0.07 + 0.28 * s).toFixed(2)})`;
        ctx.fillRect(x - 0.5, 0, 1, h);
        continue;
      }
      rulerCtx.fillStyle = kind === 'bar' ? 'rgba(63,208,192,0.95)'
        : kind === 'beat' ? 'rgba(63,208,192,0.6)' : 'rgba(63,208,192,0.35)';
      rulerCtx.fillRect(x - 0.5, 0, 1, kind === 'bar' ? 9 : kind === 'beat' ? 6 : 3);
      if (!showLines) continue;
      ctx.fillStyle = kind === 'bar' ? 'rgba(63,208,192,0.34)'
        : kind === 'beat' ? 'rgba(63,208,192,0.16)' : 'rgba(63,208,192,0.08)';
      ctx.fillRect(x - 0.5, 0, 1, h);
    }
  }

  /* ---- rendering -------------------------------------------------------- */

  _layout() {
    const comp = this.host.comp();
    this.contentEl.style.width = `${this._timeToX(comp.dur) + END_PAD}px`;
  }

  /** Full rebuild of tracks, clips, and property lanes. */
  render() {
    if (this._renderQueued) { cancelAnimationFrame(this._renderQueued); this._renderQueued = 0; }
    this._rowBottoms = null;
    const comp = this.host.comp();
    this._layout();
    this._syncZoomSlider();
    this._syncToggles();
    this.headRows.replaceChildren();
    this.rowsEl.replaceChildren();
    this.animInputs = [];
    this.keyOwners = new Map();

    // Drop stale selection/expansion.
    const liveIds = new Set();
    for (const tr of comp.tracks) for (const c of tr.clips) liveIds.add(c.id);
    for (const id of [...this.selClips]) if (!liveIds.has(id)) this.selClips.delete(id);
    for (const id of [...this.expanded]) if (!liveIds.has(id)) this.expanded.delete(id);

    comp.tracks.forEach((track, trackIdx) => {
      this._renderTrackRow(track, trackIdx);
      const expandedClips = track.clips
        .filter((c) => this.expanded.has(c.id))
        .sort((a, b) => a.start - b.start);
      for (const clip of expandedClips)
        for (const propDef of this.host.propList(clip))
          this._renderPropRow(clip, propDef);
    });

    // Prune selKeys that no longer exist.
    for (const k of [...this.selKeys]) if (!this.keyOwners.has(k)) this.selKeys.delete(k);
    this._updateCutLine();

    this._drawRuler();
    this._drawNavMap();
    this._syncNav();
    this.updatePlayhead(true);
  }

  _mkHeadRow(cls, h) {
    const el = document.createElement('div');
    el.className = `tl-head-row ${cls}`;
    el.style.height = `${h}px`;
    this.headRows.appendChild(el);
    return el;
  }

  _mkRow(cls, h) {
    const el = document.createElement('div');
    el.className = `tl-row ${cls}`;
    el.style.height = `${h}px`;
    this.rowsEl.appendChild(el);
    return el;
  }

  /* ---- track row ---- */

  _renderTrackRow(track, trackIdx) {
    const comp = this.host.comp();
    const head = this._mkHeadRow('track', TRACK_H);

    const flagBtn = (cls, glyphOn, glyphOff, flag, title) => {
      const b = document.createElement('button');
      b.className = `tl-mini tl-flag ${cls}` + (track[flag] ? ' off' : '');
      b.textContent = track[flag] ? glyphOff : glyphOn;
      b.title = title;
      b.addEventListener('click', () => {
        this.host.history.record(comp, () => { track[flag] = !track[flag]; });
        this.host.onModelChange({ structural: true });
      });
      return b;
    };
    const eye = flagBtn('tl-eye', '👁', '👁', 'hidden',
      'show / hide this track’s visuals (audio is controlled by mute)');
    const spk = flagBtn('tl-spk', '🔊', '🔇', 'muted',
      'mute / unmute this track’s audio');

    const grip = document.createElement('span');
    grip.className = 'tl-track-grip';
    grip.textContent = '≡';
    grip.title = 'drag to reorder — clips here composite over lower tracks';

    const name = document.createElement('span');
    name.className = 'tl-track-name';
    name.textContent = track.name;
    name.title = 'double-click to rename';
    name.addEventListener('dblclick', () => {
      const input = document.createElement('input');
      input.className = 'tl-rename';
      input.value = track.name;
      const commit = () => {
        this.host.history.record(comp, () => { track.name = input.value.trim() || track.name; });
        this.host.onModelChange({ structural: false });
      };
      input.addEventListener('keydown', (e) => {
        e.stopPropagation();
        if (e.key === 'Enter') input.blur();
        if (e.key === 'Escape') { input.value = track.name; input.blur(); }
      });
      input.addEventListener('blur', commit);
      name.replaceChildren(input);
      input.focus();
      input.select();
    });

    const del = this._miniBtn('✕', 'delete track (and its clips)', false, () => {
      this.host.history.record(comp, () => {
        comp.tracks.splice(trackIdx, 1);
        removeEmptyTracks(comp);
      });
      this.host.onModelChange({ structural: true });
    });
    head.append(eye, spk, grip, name);
    // A colour-graded track says so; the badge opens the Color panel on it.
    if (this.host.trackGraded?.(track)) {
      const badge = document.createElement('button');
      badge.className = 'tl-mini tl-grade-badge';
      badge.textContent = '◐';
      badge.title = 'colour graded — every clip on this track takes the grade · click to open Color';
      badge.addEventListener('click', () => this.host.openColor?.(trackIdx));
      head.appendChild(badge);
    }
    head.appendChild(del);
    head.dataset.trackIdx = String(trackIdx);
    head.classList.toggle('sel', this._trackAllSelected(track));
    head.title = 'click: select this track’s clips · Ctrl+click: add / remove · Shift+click: range of tracks · drag: reorder';
    head.addEventListener('pointerdown', (e) => this._trackDragStart(e, trackIdx, head));

    const row = this._mkRow('track', TRACK_H);
    row.dataset.trackIdx = String(trackIdx);
    if (track.hidden) row.classList.add('hidden-track');
    for (const clip of track.clips) this._renderClip(row, track, clip, trackIdx);
  }

  _miniBtn(text, title, disabled, onClick) {
    const b = document.createElement('button');
    b.className = 'tl-mini';
    b.textContent = text;
    b.title = title;
    b.disabled = disabled;
    b.addEventListener('click', onClick);
    return b;
  }

  /* ---- track drag-reorder ---- */

  /** Head rows and body rows are appended in lockstep (one of each per
   * track, then per expanded prop lane), so the timeline groups into
   * per-track blocks by walking both lists and splitting on `.track`. */
  _trackBlocks() {
    const heads = [...this.headRows.children];
    const rows = [...this.rowsEl.children];
    const blocks = [];
    heads.forEach((headEl, i) => {
      if (headEl.classList.contains('track')) blocks.push({ els: [], h: 0 });
      const b = blocks[blocks.length - 1];
      b.els.push(headEl, rows[i]);
      b.h += headEl.offsetHeight;
    });
    for (const b of blocks) b.top = b.els[0].getBoundingClientRect().top;
    return blocks;
  }

  /** Drag a track head vertically to reorder tracks. Other blocks shift
   * out of the way live; the drop commits one splice to the model. A press
   * that never becomes a drag is a click: it selects the track's clips
   * (Ctrl/⌘ toggles the track, Shift selects the range of tracks). */
  _trackDragStart(e, trackIdx, head) {
    if (e.button !== 0) return;
    if (e.target.closest('button, input')) return;
    const comp = this.host.comp();
    const y0 = e.clientY;
    const pointerId = e.pointerId;
    let blocks = null;         // built once the drag passes the threshold
    let target = trackIdx;

    const move = (ev) => {
      if (ev.pointerId !== pointerId) return;
      if (!blocks) {
        if (Math.abs(ev.clientY - y0) < 5 || comp.tracks.length < 2) return;
        blocks = this._trackBlocks();
        this.root.classList.add('tl-reordering');
        for (const el of blocks[trackIdx].els) el.classList.add('tl-drag-src');
        try { head.setPointerCapture(pointerId); } catch {}
      }
      const src = blocks[trackIdx];
      const last = blocks[blocks.length - 1];
      const rawDy = ev.clientY - y0;
      const dy = clamp(rawDy,
        blocks[0].top - src.top,
        last.top + last.h - (src.top + src.h));
      // Judge the drop target from the unclamped intent — a hard fling
      // past either end must still land the track there, not tie on the
      // clamped midpoint.
      const center = src.top + rawDy + src.h / 2;
      target = 0;
      blocks.forEach((b, i) => {
        if (i === trackIdx) {
          for (const el of b.els) el.style.transform = `translateY(${dy}px)`;
          return;
        }
        const mid = b.top + b.h / 2;
        if (mid < center) target++;
        const shift = i > trackIdx
          ? (mid < center ? -src.h : 0)
          : (mid > center ? src.h : 0);
        for (const el of b.els) el.style.transform = shift ? `translateY(${shift}px)` : '';
      });
    };

    const finish = (commit, ev = null) => {
      removeEventListener('pointermove', move);
      removeEventListener('pointerup', up);
      removeEventListener('pointercancel', cancel);
      if (!blocks) {
        if (commit) this.selectTrackClips(trackIdx, {
          toggle: !!(ev?.ctrlKey || ev?.metaKey),
          range: !!ev?.shiftKey,
        });
        return;
      }
      for (const b of blocks) {
        for (const el of b.els) {
          el.style.transform = '';
          el.classList.remove('tl-drag-src');
        }
      }
      this.root.classList.remove('tl-reordering');
      if (commit && target !== trackIdx) {
        this.host.history.record(comp, () => {
          const [tr] = comp.tracks.splice(trackIdx, 1);
          comp.tracks.splice(target, 0, tr);
        });
        this.host.onModelChange({ structural: true });
      }
    };
    const up = (ev) => { if (ev.pointerId === pointerId) finish(true, ev); };
    const cancel = (ev) => { if (ev.pointerId === pointerId) finish(false); };
    addEventListener('pointermove', move);
    addEventListener('pointerup', up);
    addEventListener('pointercancel', cancel);
  }

  /**
   * Select clips by track (a click on a track head). Plain: that track's
   * clips. `toggle` (Ctrl/⌘): add the track's clips to the selection, or
   * take them out if they are all in it already. `range` (Shift): every
   * clip on the tracks from the last clicked track head to this one (with
   * Ctrl/⌘ too, added to the selection). The anchor is the track itself, so
   * reordering tracks between clicks still ranges from the right one.
   */
  selectTrackClips(trackIdx, { toggle = false, range = false } = {}) {
    const comp = this.host.comp();
    const track = comp.tracks[trackIdx];
    if (!track) return;
    const ids = (t) => t.clips.map((c) => c.id);
    const anchor = comp.tracks.indexOf(this._trackAnchor);
    let sel;
    if (range && anchor >= 0) {
      sel = toggle ? new Set(this._actSel()) : new Set();
      const [lo, hi] = anchor < trackIdx ? [anchor, trackIdx] : [trackIdx, anchor];
      for (let i = lo; i <= hi; i++) for (const id of ids(comp.tracks[i])) sel.add(id);
    } else if (toggle) {
      sel = new Set(this._actSel());
      const mine = ids(track);
      const all = mine.length > 0 && mine.every((id) => sel.has(id));
      for (const id of mine) { if (all) sel.delete(id); else sel.add(id); }
      this._trackAnchor = track;
    } else {
      sel = new Set(ids(track));
      this._trackAnchor = track;
    }
    this.selClips = sel;
    if (!toggle) this.selKeys.clear();
    this._refreshSelectionStyles();
    this.host.onSelect();
    const n = [...sel].length;
    this.host.status(n ? `${n} clip${n === 1 ? '' : 's'} selected` : 'nothing selected');
  }

  /* ---- clip ---- */

  _renderClip(row, track, clip, trackIdx) {
    const comp = this.host.comp();
    const el = document.createElement('div');
    const effects = effectsOf(clip);
    el.className = `tl-clip ${clip.kind}` +
      (clip.kind === 'fx' && effects.every((e) => e.fxKind === 'custom') && effects.length
        ? ' custom' : '') +
      (this.selClips.has(clip.id) ? ' sel' : '') +
      (clip.kind === 'fx' && !clip.enabled ? ' off' : '') +
      (clip.kind === 'media' && effects.some((e) => !isAudioEffect(e)) ? ' fxd' : '');
    el.style.left = `${this._timeToX(clip.start)}px`;
    const widthPx = Math.max(this._timeToX(clip.dur), 4);
    el.style.width = `${widthPx}px`;
    if (widthPx < 44) el.classList.add('tiny');
    if (widthPx < 16) el.classList.add('micro');
    el.dataset.clipId = clip.id;
    if (clip.kind === 'audio') this._paintWaveform(el, clip);

    const twirl = document.createElement('span');
    twirl.className = 'tl-twirl';
    twirl.textContent = this.expanded.has(clip.id) ? '▾' : '▸';
    twirl.title = 'show animatable properties';
    twirl.addEventListener('pointerdown', (e) => e.stopPropagation());
    twirl.addEventListener('click', (e) => {
      e.stopPropagation();
      if (this.expanded.has(clip.id)) this.expanded.delete(clip.id);
      else this.expanded.add(clip.id);
      this.render();
    });

    // What kind of layer this is, as a mark rather than a letter — the
    // same icon the ＋ Layer menu and the inspector use.
    const ico = document.createElement('span');
    ico.className = 'tl-clip-ico';
    ico.innerHTML = clipIcon(clip, this.host.assetOf(clip.assetId));

    const label = document.createElement('span');
    label.className = 'tl-clip-name';
    const visualFx = effects.filter((e) => !isAudioEffect(e)).length;
    const audioFx = effects.length - visualFx;
    const rate = clipRate(clip);
    const rev = clipReversed(clip);
    const lspan = clipLoopSpan(clip);
    const remap = clipTimeRemap(clip);
    const isSnap = comp.grid?.clipId === clip.id;
    if (isSnap) el.classList.add('snap-track');
    if (remap) el.classList.add('remapped');
    label.textContent = clip.name + (isSnap ? ` · ♩ ${gridSummary(comp.grid)}` : '')
      + (effects.length ? ` · ${effects.length} fx` : '')
      + (rate !== 1 ? ` · ${fmtSpeed(rate)}` : '') + (rev ? ' · ◀' : '') + (lspan ? ' · ⟳' : '')
      + (remap ? (remap.anim ? ' · ⧗' : ' · ❚❚') : '');
    label.title = [
      clip.name,
      remap ? (remap.anim ? `time remapped · ${remap.keys.length} keys` : 'freeze frame') : null,
      rate !== 1 ? `${fmtSpeed(rate)} speed` : null,
      rev ? 'plays in reverse' : null,
      clipPingPong(clip) ? `forward & backward over ${lspan.toFixed(2)}s` : lspan ? `cycles a ${lspan.toFixed(2)}s loop` : null,
      visualFx ? `${visualFx} visual effect${visualFx > 1 ? 's' : ''}` : null,
      audioFx ? `${audioFx} audio effect${audioFx > 1 ? 's' : ''}` : null,
    ].filter(Boolean).join(' · ');

    const kfCount = this._keyframeCount(clip);
    if (kfCount) {
      const dot = document.createElement('span');
      dot.className = 'tl-clip-kf';
      dot.textContent = `◆${kfCount}`;
      dot.title = `${kfCount} keyframe${kfCount > 1 ? 's' : ''}`;
      el.append(twirl, ico, label, dot);
    } else {
      el.append(twirl, ico, label);
    }

    // An edge that butts against a neighbour is a cut: dragging it rolls
    // the cut, so both clips change (see _clipPointerDown).
    const hl = document.createElement('div');
    hl.className = 'tl-handle l';
    const hr = document.createElement('div');
    hr.className = 'tl-handle r';
    const TRIM_TIP = 'drag to trim · Shift: ripple — later clips on this track follow';
    const ROLL_TIP = 'drag to move the cut — both clips adjust · Shift: ripple the clips after · Alt: trim this clip only';
    const cutL = track.clips.some((c) => c !== clip && Math.abs(clipEnd(c) - clip.start) < EDGE_EPS);
    const cutR = track.clips.some((c) => c !== clip && Math.abs(c.start - clipEnd(clip)) < EDGE_EPS);
    hl.classList.toggle('roll', cutL);
    hr.classList.toggle('roll', cutR);
    hl.title = cutL ? ROLL_TIP : TRIM_TIP;
    hr.title = cutR ? ROLL_TIP : TRIM_TIP;
    el.append(hl, hr);

    el.addEventListener('pointerdown', (e) => this._clipPointerDown(e, el, track, clip, trackIdx));
    el.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      // Right-clicking inside a shift-selection keeps it: the menu carries
      // selection-wide actions (stagger, delete) that need the whole set.
      if (!this.selClips.has(clip.id)) this._select(clip.id, false);
      this._clipMenu(e.clientX, e.clientY, clip);
    });
    el.addEventListener('dblclick', () => {
      if (this.expanded.has(clip.id)) this.expanded.delete(clip.id);
      else this.expanded.add(clip.id);
      this.render();
    });
    row.appendChild(el);
  }

  /* The asset's peaks image covers its whole source, so the clip just
   * windows it: background-size stretches the image to the source length
   * in clip pixels, background-position slides the trim offset off the
   * left edge, and it repeats because a clip longer than its source loops.
   * Zoom and trim therefore cost nothing — no sample data is touched. */
  _paintWaveform(el, clip) {
    const asset = this.host.assetOf(clip.assetId);
    if (!asset?.waveform || !(asset.duration > 0)) return;
    if (clipTimeRemap(clip)) return this._paintRemappedWaveform(el, clip, asset);
    // Retiming squeezes the source into fewer (or more) clip pixels, so the
    // whole mapping is in CLIP seconds: one source second is 1/rate of them.
    const perSec = this._timeToX(1) / clipRate(clip);
    const w = asset.duration * perSec;
    if (!(w > 0.5)) return;
    el.style.backgroundImage = `url(${asset.waveform})`;
    el.style.backgroundSize = `${w}px 100%`;
    const trim = ((clip.in % asset.duration) + asset.duration) % asset.duration;
    el.style.backgroundPosition = `${-trim * perSec}px center`;
    el.style.backgroundRepeat = 'repeat-x';
  }

  /* Under a time curve the source no longer maps to clip pixels at one
   * rate, so the peaks image can't be windowed with background tricks:
   * each clip pixel column copies the column of the source second the
   * curve shows there. The decoded image is cached on the asset; the first
   * paint after import waits for it and repaints once it lands. */
  _paintRemappedWaveform(el, clip, asset) {
    let img = asset._waveImg;
    if (!img || img.src !== asset.waveform) {
      img = asset._waveImg = new Image();
      img.onload = () => this.render();
      img.src = asset.waveform;
      return;
    }
    if (!img.complete || !img.naturalWidth) return;
    const w = Math.max(1, Math.round(this._timeToX(clip.dur)));
    const h = Math.max(1, img.naturalHeight);
    const cv = document.createElement('canvas');
    cv.width = w;
    cv.height = h;
    const ctx = cv.getContext('2d');
    const kx = img.naturalWidth / asset.duration;
    const secPerPx = clip.dur / w;
    for (let x = 0; x < w; x++) {
      const src = loopSrc(srcTime(clip, clip.start + (x + 0.5) * secPerPx), asset.duration);
      const sx = Math.min(img.naturalWidth - 1, Math.floor(src * kx));
      ctx.drawImage(img, sx, 0, 1, h, x, 0, 1, h);
    }
    el.style.backgroundImage = `url(${cv.toDataURL()})`;
    el.style.backgroundSize = `${w}px 100%`;
    el.style.backgroundPosition = '0 center';
    el.style.backgroundRepeat = 'no-repeat';
  }

  _keyframeCount(clip) {
    let n = 0;
    eachClipProp(clip, (p) => { if (p.anim) n += p.keys.length; });
    return n;
  }

  _clipMenu(x, y, clip) {
    const comp = this.host.comp();
    const asset = this.host.assetOf(clip.assetId);
    const sel = this.selClips.has(clip.id) ? this._selectionInOrder() : [];
    const items = [
      ...(sel.length > 1 ? [{
        label: `Stagger ${sel.length} clips`,
        action: () => this.staggerSelection(),
      }, '-'] : []),
      { label: 'Split at playhead', action: () => this.splitAtPlayhead() },
      {
        label: sel.length > 1 ? `Duplicate ${sel.length} clips` : 'Duplicate',
        detail: 'Ctrl+D',
        action: () => this.duplicateSelection(),
      },
      ...(clip.kind === 'media' ? [{
        label: 'Fit in frame',
        action: () => {
          const asset = this.host.assetOf(clip.assetId);
          const values = { x: comp.width / 2, y: comp.height / 2 };
          if (asset?.w) {
            const fit = Math.round(Math.min(comp.width / asset.w, comp.height / asset.h) * 10000) / 100;
            values.scaleX = fit;
            values.scaleY = fit;
          }
          this.host.history.record(comp, () => {
            for (const [k, v] of Object.entries(values)) {
              const prop = clip.props[k];
              if (prop.anim) {
                const t = clamp(quantize(this.host.time() - clip.start, comp.fps), 0, clip.dur);
                upsertKey(prop, t, v);
              } else {
                prop.v = v;
              }
            }
          });
          this.host.onModelChange({ structural: false });
          this.host.status(`${clip.name} fit to ${comp.width}×${comp.height}`);
        },
      }] : []),
      {
        label: 'Trim comp length to clip',
        action: () => {
          this.host.history.record(comp, () => {
            // The clip's exact end, not the nearest frame: rounding up left a
            // sliver past the clip (a black flash before every loop wrap),
            // rounding down cut a loop's cycle short (a skip at the wrap).
            comp.dur = Math.max(1 / comp.fps, clipEnd(clip));
            // Keep this endpoint through model updates and export fitting.
            comp.autoDuration = false;
          });
          this.host.setTime(Math.min(this.host.time(), comp.dur));
          this.host.onModelChange({ structural: false });
          this.zoomFit();
          this.host.status(`comp trimmed to ${fmtTimecode(comp.dur, comp.fps)}`);
        },
      },
      {
        label: 'Stretch clip to comp length',
        action: () => {
          this.host.history.record(comp, () => {
            clip.start = 0;
            clip.dur = Math.max(1 / comp.fps, comp.dur);
          });
          this.host.onModelChange({ structural: true });
          this.host.status(`${clip.name} spans the whole timeline` +
            (hasSource(clip) ? ' (loops past its source length)' : ''));
        },
      },
      {
        label: sel.length > 1 ? `Reset properties of ${sel.length} clips` : 'Reset properties',
        detail: 'every value back to its default — clears keyframes and drivers',
        action: () => this.host.resetProps?.(sel.length > 1 ? sel.map((s) => s.clip) : [clip]),
      },
      // Retiming is the other way to change a clip's length: instead of
      // showing more or less of the source, it plays the same source over
      // a different span of the comp.
      {
        label: sel.length > 1 ? `Retime ${sel.length} clips…` : 'Retime — speed / duration…',
        detail: sel.length > 1 ? null
          : `${fmtSpeed(clipRate(clip))}${clipReversed(clip) ? ' ◀' : ''} · ${fmtTimecode(clip.dur, comp.fps)}`,
        action: () => this.host.retime?.(sel.length > 1 ? sel.map((s) => s.clip) : [clip]),
      },
      // Time remapping: the After Effects model — the source time becomes
      // a keyframed property, so a frame can be pinned to a moment on the
      // timeline and everything between re-paces itself.
      ...(hasSource(clip) && asset?.kind !== 'image' ? (clipTimeRemap(clip) ? [{
        label: 'Hold frame at playhead',
        detail: 'time remap',
        action: () => this.host.timeRemap?.(clip, 'hold'),
      }, {
        label: 'Disable time remapping',
        detail: clipTimeRemap(clip).anim ? `${clipTimeRemap(clip).keys.length} keys` : 'freeze frame',
        action: () => this.host.timeRemap?.(clip, 'off'),
      }] : [{
        label: 'Enable time remapping',
        detail: 'keyframe source time',
        action: () => this.host.timeRemap?.(clip, 'on'),
      }, {
        label: 'Freeze frame at playhead',
        action: () => this.host.timeRemap?.(clip, 'freeze'),
      }]) : []),
      ...(clipRate(clip) !== 1 ? [{
        label: 'Reset speed to 100%',
        action: () => {
          this.host.history.record(comp, () => {
            retimeClip(clip, Math.max(1 / comp.fps, quantize(clipSourceSpan(clip), comp.fps)));
            ensureDur(comp);
          });
          this.host.onModelChange({ structural: true });
          this.host.status(`${clip.name} back to 100% · ${fmtTimecode(clip.dur, comp.fps)}`);
        },
      }] : []),
      // The snap track: one clip's audio becomes a musical grid that every
      // other edit snaps to. Its granularity lives in the inspector.
      ...(hasSource(clip) && (asset?.kind === 'audio' || asset?.kind === 'video') ? [
        comp.grid?.clipId === clip.id
          ? { label: 'Re-analyze snap track', detail: gridSummary(comp.grid), action: () => this.host.setSnapTrack?.(clip) }
          : { label: 'Use as snap track (beat grid)…', action: () => this.host.setSnapTrack?.(clip) },
      ] : []),
      ...(comp.grid?.clipId === clip.id ? [{
        label: 'Remove snap track',
        action: () => this.host.clearSnapTrack?.(),
      }] : []),
      // The loop finder trims the clip to footage that cycles invisibly —
      // the automated version of an editor hunting for two matching frames.
      ...(clip.kind === 'media' && !clipTimeRemap(clip) && (asset?.kind === 'video' || asset?.kind === 'gif') ? [{
        label: 'Loop video…',
        detail: clipPingPong(clip) ? 'forward & backward' : clipLoopSpan(clip) ? `cycling ${clipLoopSpan(clip).toFixed(2)}s` : null,
        action: () => this.host.findLoop?.(clip),
      }] : []),
      // A depth layer: Video Depth Anything over this clip, as a matte
      // layer any effect or mask can use (depth-of-field, fog, slicing).
      ...(clip.kind === 'media' && !clip.depth && ['video', 'image', 'gif'].includes(asset?.kind) ? [{
        label: 'Generate depth map layer',
        detail: 'AI depth · for depth masks',
        action: () => this.host.makeDepthLayer?.(clip),
      }] : []),
      ...(clipLoopSpan(clip) ? [{
        label: 'Clear loop',
        action: () => {
          this.host.history.record(comp, () => { delete clip.loopSpan; delete clip.loopMode; delete clip.loopPhase; });
          this.host.onModelChange({ structural: true });
          this.host.status(`${clip.name} plays straight through again`);
        },
      }] : []),
    ];
    if (clip.kind === 'fx') {
      items.push({
        label: clip.enabled ? 'Disable (bypass)' : 'Enable',
        action: () => {
          this.host.history.record(comp, () => { clip.enabled = !clip.enabled; });
          this.host.onModelChange({ structural: true });
        },
      });
    }
    items.push('-', {
      label: sel.length > 1 ? `Delete ${sel.length} clips` : 'Delete',
      danger: true,
      action: () => {
        if (sel.length < 2) this.selClips = new Set([clip.id]);
        this.deleteSelection();
      },
    });
    showMenu(x, y, items);
  }

  /** Selected clips in visual order: top track first, then left to right.
   * Track index is the primary key, so it is resolved from comp.tracks here
   * rather than trusting the Set's (click-order) iteration. */
  /** The selection the user actually made. The inspector parks a fallback
   * focus on some clip when nothing is picked (so its panel isn't empty);
   * that is NOT a selection to delete, split or duplicate — Delete used to
   * remove a layer the user never chose. */
  _actSel() {
    return this.host.isFallbackSelection?.() ? new Set() : this.selClips;
  }

  _selectionInOrder() {
    const comp = this.host.comp();
    const sel = this._actSel();
    const out = [];
    comp.tracks.forEach((track, trackIdx) => {
      for (const clip of track.clips)
        if (sel.has(clip.id)) out.push({ clip, trackIdx });
    });
    return out.sort((a, b) => a.trackIdx - b.trackIdx || a.clip.start - b.clip.start);
  }

  /** Re-time the selected clips to play back to back in visual order, each
   * starting where the previous one ends. Clips keep their track and their
   * duration — only `start` moves — and the chain is anchored to the
   * earliest start in the selection, so the group's leading edge holds.
   * With a snap track active the chain rides the beat grid: the first clip
   * snaps to the nearest grid line and each next one starts on the first
   * line at or after the previous clip's end (so none overlap). */
  staggerSelection() {
    const comp = this.host.comp();
    const sel = this._selectionInOrder();
    if (sel.length < 2) return;
    const earliest = Math.min(...sel.map(({ clip }) => clip.start));
    const ag = this.snap ? this._activeGrid() : null;
    // Snapshot the grid before anything moves: the snap track may itself be
    // in the selection, and moving it would shift the grid mid-loop. Lines
    // come from the grid functions so drum hits and tracked beats (which
    // are not evenly spaced) stagger onto the real music, not a formula.
    const geo = ag && { grid: ag.grid, clip: { start: ag.clip.start, in: ag.clip.in, rate: ag.clip.rate } };
    const onGrid = (t, ceil) => Math.max(0,
      (ceil ? nextGridLine(geo.grid, geo.clip, t) : nearestGridLine(geo.grid, geo.clip, t)) ?? t);
    const base = geo ? onGrid(earliest, false) : quantize(earliest, comp.fps);
    this.host.history.record(comp, () => {
      let t = base;
      for (const { clip } of sel) {
        clip.start = t;
        const end = t + clip.dur;
        t = geo ? onGrid(end, true) : quantize(end, comp.fps);
      }
      ensureDur(comp);
    });
    this.host.onModelChange({ structural: true });
    this.host.status(`${sel.length} clips staggered from ${fmtTimecode(base, comp.fps)}${geo ? ' on the beat grid' : ''}`);
  }

  _select(clipId, additive) {
    if (!clipId) {
      if (!additive) { this.selClips.clear(); this.selKeys.clear(); }
    } else if (additive) {
      if (this.selClips.has(clipId)) this.selClips.delete(clipId);
      else this.selClips.add(clipId);
    } else {
      this.selClips = new Set([clipId]);
      this.selKeys.clear();
    }
    this._refreshSelectionStyles();
    this.host.onSelect();
  }

  _refreshSelectionStyles() {
    for (const el of this.rowsEl.querySelectorAll('.tl-clip'))
      el.classList.toggle('sel', this.selClips.has(el.dataset.clipId));
    for (const el of this.rowsEl.querySelectorAll('.tl-kf'))
      el.classList.toggle('sel', this.selKeys.has(el._key));
    const tracks = this.host.comp().tracks;
    for (const el of this.headRows.querySelectorAll('.tl-head-row.track'))
      el.classList.toggle('sel', this._trackAllSelected(tracks[+el.dataset.trackIdx]));
  }

  /** A track head shows as selected when every clip on it is. */
  _trackAllSelected(track) {
    return !!track?.clips.length && track.clips.every((c) => this.selClips.has(c.id));
  }

  /* ---- marquee (box) selection ------------------------------------------
   * A drag that starts on empty lane space draws a box; every clip and
   * keyframe it touches is selected, live. Shift / Ctrl / ⌘ add to what was
   * selected before. Near or past an edge of the lanes the timeline scrolls
   * that way (faster the further out), so the box reaches the whole comp.
   * A press that never moves is a click: it clears the selection as before. */

  _isEmptyLaneTarget(t) {
    return t === this.rowsEl || t === this.contentEl || t === this.scrollEl
      || !!t?.classList?.contains('tl-row') || !!t?.classList?.contains('tl-prop-lane')
      || !!t?.classList?.contains('tl-kf-seg');
  }

  _marqueeStart(e) {
    if (e.button !== 0 || this.tool !== 'select' || e.altKey) return;
    if (!this._isEmptyLaneTarget(e.target)) return;
    // A press on the native vertical scrollbar targets the scroller too.
    if (e.target === this.scrollEl && e.clientX - this.scrollEl.getBoundingClientRect().left >= this.scrollEl.clientWidth) return;
    e.preventDefault();
    const additive = e.shiftKey || e.ctrlKey || e.metaKey;
    const pointerId = e.pointerId;
    const baseClips = additive ? new Set(this._actSel()) : new Set();
    const baseKeys = additive ? new Set(this.selKeys) : new Set();
    // The box is kept in CONTENT coordinates, so it stays pinned to the
    // timeline while the view scrolls under the pointer.
    const toContent = (cx, cy) => {
      const r = this.contentEl.getBoundingClientRect();
      return { x: cx - r.left, y: cy - r.top };
    };
    const a = toContent(e.clientX, e.clientY);
    const x0 = e.clientX, y0 = e.clientY;
    let ptr = { x: e.clientX, y: e.clientY };
    let box = null, raf = 0, items = null;

    const update = () => {
      const b = toContent(ptr.x, ptr.y);
      const r = this.contentEl.getBoundingClientRect();
      const bx0 = Math.max(0, Math.min(a.x, b.x)), bx1 = Math.min(r.width, Math.max(a.x, b.x));
      const by0 = Math.max(0, Math.min(a.y, b.y)), by1 = Math.min(r.height, Math.max(a.y, b.y));
      Object.assign(box.style, {
        left: `${bx0}px`, top: `${by0}px`,
        width: `${Math.max(0, bx1 - bx0)}px`, height: `${Math.max(0, by1 - by0)}px`,
      });
      items ??= [
        ...[...this.rowsEl.querySelectorAll('.tl-clip')].map((el) => ({ el, id: el.dataset.clipId })),
        ...[...this.rowsEl.querySelectorAll('.tl-kf')].map((el) => ({ el, key: el._key })),
      ];
      const clips = new Set(baseClips), keys = new Set(baseKeys);
      for (const it of items) {
        const q = it.el.getBoundingClientRect();
        const hit = q.right - r.left >= bx0 && q.left - r.left <= bx1 && q.bottom - r.top >= by0 && q.top - r.top <= by1;
        if (!hit) continue;
        if (it.id) clips.add(it.id);
        else if (it.key) keys.add(it.key);
      }
      this.selClips = clips;
      this.selKeys = keys;
      this._refreshSelectionStyles();
    };

    // Edge auto-scroll: runs every frame while the pointer is in the edge
    // band or past it, even when the pointer itself holds still.
    const EDGE = 28;
    const tick = () => {
      raf = 0;
      if (!box) return;
      const s = this.scrollEl.getBoundingClientRect();
      const over = (v, lo, hi) => (v < lo + EDGE ? v - (lo + EDGE) : v > hi - EDGE ? v - (hi - EDGE) : 0);
      const dx = over(ptr.x, s.left, s.left + this.scrollEl.clientWidth);
      const dy = over(ptr.y, s.top, s.top + this.scrollEl.clientHeight);
      if (!dx && !dy) return;
      const speed = (d) => (d ? Math.sign(d) * Math.min(48, 2 + Math.abs(d) * 0.6) : 0);
      const sx = this.scrollEl.scrollLeft, sy = this.scrollEl.scrollTop;
      this.scrollEl.scrollLeft = clamp(sx + speed(dx), 0, Math.max(0, this.scrollEl.scrollWidth - this.scrollEl.clientWidth));
      this.scrollEl.scrollTop = clamp(sy + speed(dy), 0, Math.max(0, this.scrollEl.scrollHeight - this.scrollEl.clientHeight));
      if (this.scrollEl.scrollLeft === sx && this.scrollEl.scrollTop === sy) return;   // at the end: stop
      update();
      raf = requestAnimationFrame(tick);
    };

    const move = (ev) => {
      if (ev.pointerId !== pointerId) return;
      ptr = { x: ev.clientX, y: ev.clientY };
      if (!box) {
        if (Math.hypot(ev.clientX - x0, ev.clientY - y0) < 4) return;
        box = document.createElement('div');
        box.className = 'tl-marquee';
        this.contentEl.appendChild(box);
        this.root.classList.add('tl-marqueeing');
      }
      update();
      if (!raf) raf = requestAnimationFrame(tick);
    };
    const finish = (commit) => {
      removeEventListener('pointermove', move);
      removeEventListener('pointerup', up);
      removeEventListener('pointercancel', cancel);
      if (raf) cancelAnimationFrame(raf);
      if (!box) {
        if (commit) this._select(null, additive);   // a plain click on empty space
        return;
      }
      box.remove();
      this.root.classList.remove('tl-marqueeing');
      if (!commit) {
        this.selClips = baseClips;
        this.selKeys = baseKeys;
        this._refreshSelectionStyles();
      }
      this.host.onSelect();
      const n = this.selClips.size, k = this.selKeys.size;
      if (commit) this.host.status([n && `${n} clip${n === 1 ? '' : 's'}`, k && `${k} keyframe${k === 1 ? '' : 's'}`].filter(Boolean).join(' · ') + (n || k ? ' selected' : 'nothing selected'));
    };
    const up = (ev) => { if (ev.pointerId === pointerId) finish(true); };
    const cancel = (ev) => { if (ev.pointerId === pointerId) finish(false); };
    addEventListener('pointermove', move);
    addEventListener('pointerup', up);
    addEventListener('pointercancel', cancel);
  }

  get selectedClip() {
    const comp = this.host.comp();
    for (const id of [...this.selClips].reverse()) {
      const hit = findClip(comp, id);
      if (hit) return hit.clip;
    }
    return null;
  }

  /** @param {object} [opts] quiet: update the selection without calling back
   * into the host — for a selection the host is making DURING its own
   * onSelect/render pass, which would otherwise re-enter it. */
  selectClip(clipId, { quiet = false } = {}) {
    this.selClips = clipId ? new Set([clipId]) : new Set();
    this.selKeys.clear();
    this._refreshSelectionStyles();
    if (!quiet) this.host.onSelect();
  }

  /* Clip drag: move (body) or trim (edge handles). Live-updates the model
   * for immediate visual + preview feedback; history captures the state at
   * pointerdown and commits once at pointerup. */
  _clipPointerDown(e, el, track, clip, trackIdx) {
    if (e.button !== 0) return;
    e.preventDefault();
    const comp = this.host.comp();
    const wasSelected = this.selClips.has(clip.id);
    const mode = e.target.classList.contains('tl-handle')
      ? (e.target.classList.contains('l') ? 'trim-l' : 'trim-r')
      : 'move';
    // On an edge handle the modifiers pick the kind of trim, not selection.
    const additive = mode === 'move' && (e.shiftKey || e.ctrlKey || e.metaKey);
    if (!wasSelected) this._select(clip.id, additive);

    const startX = e.clientX;
    const startY = e.clientY;
    const orig = { start: clip.start, dur: clip.dur, in: clip.in ?? 0, loopPhase: clip.loopPhase ?? 0, trackIdx };
    const minDur = MIN_CLIP_FRAMES / comp.fps;
    let moved = false;
    this.host.history.begin(comp);

    // Dragging one of several selected clips moves them all, by the same
    // time delta, so the spacing between them is kept.
    const group = mode === 'move' && this.selClips.size > 1 && this.selClips.has(clip.id)
      ? comp.tracks.flatMap((t) => t.clips.filter((c) => this.selClips.has(c.id)).map((c) => ({ c, t, s: c.start })))
      : null;
    const groupIds = group ? new Set(group.map((g) => g.c.id)) : null;

    /* Three kinds of edge trim, chosen at pointerdown:
     *   roll   — the edge butts against a neighbour: the cut itself moves,
     *            one clip giving up exactly what the other gains, so nothing
     *            else on the track shifts and no gap opens.
     *   ripple — Shift: the clip gets longer or shorter and every later
     *            clip on its track moves with its end, keeping their spacing.
     *   plain  — no neighbour on that edge, or Alt: this clip alone, stopped
     *            by its neighbours. */
    const home = trackOf(comp, clip) ?? track;
    const snapOf = (c) => ({ start: c.start, dur: c.dur, in: c.in ?? 0, loopPhase: c.loopPhase ?? 0 });
    const plain = mode === 'move' || e.altKey;
    const partner = plain || e.shiftKey ? null : home.clips.find((c) => c !== clip
      && Math.abs(mode === 'trim-l' ? clipEnd(c) - clip.start : c.start - clipEnd(clip)) < EDGE_EPS) ?? null;
    const pOrig = partner && snapOf(partner);
    const ripple = !plain && e.shiftKey
      ? home.clips.filter((c) => c !== clip && c.start >= clipEnd(clip) - EDGE_EPS).map((c) => ({ c, s: c.start }))
      : null;
    // How far the rippled clips can be pushed before the last one hits the
    // comp end (a hard wall for every other drag too).
    const rippleRoom = ripple
      ? Math.max(0, comp.dur - Math.max(clipEnd(clip), ...ripple.map((r) => r.s + r.c.dur)))
      : 0;
    const snapOpts = partner ? { excludeIds: new Set([clip.id, partner.id]) } : { excludeClip: clip };

    const onMove = (ev) => {
      const dxT = (ev.clientX - startX) / this.pps;
      if (!moved && Math.abs(ev.clientX - startX) < 3 && Math.abs(ev.clientY - startY) < 6) return;
      moved = true;

      if (group) {
        const raw = orig.start + dxT;
        const mStart = this._edgeTarget(raw, { excludeIds: groupIds });
        const mEnd = this._edgeTarget(raw + orig.dur, { excludeIds: groupIds });
        let cand;
        if (mStart != null || mEnd != null) {
          const dS = mStart != null ? Math.abs(mStart - raw) : Infinity;
          const dE = mEnd != null ? Math.abs(mEnd - orig.dur - raw) : Infinity;
          cand = dS <= dE ? mStart : mEnd - orig.dur;
        } else {
          cand = quantize(raw, comp.fps);
        }
        // The shared delta may not push any member before 0, past the comp
        // end, or onto a clip outside the group on its track.
        let lo = -Math.min(...group.map((g) => g.s));
        let hi = comp.dur - Math.max(...group.map((g) => g.s + g.c.dur));
        for (const g of group) {
          for (const o of g.t.clips) {
            if (groupIds.has(o.id)) continue;
            if (clipEnd(o) <= g.s + 1e-4) lo = Math.max(lo, clipEnd(o) - g.s);
            else if (o.start >= g.s + g.c.dur - 1e-4) hi = Math.min(hi, o.start - (g.s + g.c.dur));
          }
        }
        const d = lo > hi ? 0 : clamp(cand - orig.start, lo, hi);
        for (const g of group) g.c.start = g.s + d;
      } else if (mode === 'move') {
        // Either edge of the dragged clip can catch a magnet; a real magnet
        // hit on one edge must beat the other edge's frame-grid fallback.
        const raw = orig.start + dxT;
        const mStart = this._edgeTarget(raw, { excludeClip: clip });
        const mEnd = this._edgeTarget(raw + orig.dur, { excludeClip: clip });
        let cand;
        if (mStart != null || mEnd != null) {
          const dS = mStart != null ? Math.abs(mStart - raw) : Infinity;
          const dE = mEnd != null ? Math.abs(mEnd - orig.dur - raw) : Infinity;
          cand = dS <= dE ? mStart : mEnd - orig.dur;
        } else {
          cand = quantize(raw, comp.fps);
        }
        // The comp end is a hard wall — clips can't be dragged past it.
        const want = clamp(cand, 0, Math.max(0, comp.dur - clip.dur));
        // Vertical: retarget track — but a clip never lands on top of
        // another, so a target with no room is refused (the clip stays on
        // its current track) and the move stops at neighbours.
        const targetIdx = this._trackIndexAtClientY(ev.clientY);
        const curTrack = trackOf(comp, clip);
        const curIdx = comp.tracks.indexOf(curTrack);
        let dest = curTrack;
        let at = fitStart(curTrack, clip, want);
        if (targetIdx != null && targetIdx !== curIdx) {
          const p = fitStart(comp.tracks[targetIdx], clip, want);
          if (p != null) { dest = comp.tracks[targetIdx]; at = p; }
        }
        clip.start = at ?? want;
        if (dest !== curTrack) {
          curTrack.clips.splice(curTrack.clips.indexOf(clip), 1);
          dest.clips.push(clip);
        }
      } else if (mode === 'trim-l') {
        // A retimed clip eats `rate` seconds of source per second of
        // timeline, so the left edge runs out of source that much sooner.
        // A REVERSED clip's left edge is the far end of its footage:
        // srcTime anchors on the clip end, so `in` stays put and pulling
        // left reaches deeper (looping past the source, like a forward
        // clip's right edge does). A LOOP-CYCLED clip never runs out and
        // its `in` IS the loop point — both edges leave it alone. So does
        // a TIME-REMAPPED clip: its keys stay put in comp time (shifted
        // below with the rest) and hold beyond the first/last, so the
        // edges reveal or hide the curve rather than moving it.
        const end = orig.start + orig.dur;
        let ns = this._snapTime(orig.start + dxT, snapOpts);
        if (partner) {
          // Roll: the neighbour's right edge comes along, and each clip's
          // own limits (a frame of length, the start of its footage) bound
          // the cut.
          ns = clamp(ns, Math.max(pOrig.start + minDur, this._leftLimit(clip, orig)),
            Math.min(end - minDur, this._rightLimit(partner, pOrig)));
          this._setRightEdge(partner, pOrig, ns);
        } else if (ripple) {
          ns = clamp(ns, Math.max(this._leftLimit(clip, orig), orig.start - rippleRoom), end - minDur);
        } else {
          const wallL = trackWalls(home, { ...clip, start: orig.start, dur: orig.dur }).left;
          ns = clamp(ns, Math.max(wallL, this._leftLimit(clip, orig)), end - minDur);
        }
        this._setLeftEdge(clip, orig, ns);
        if (ripple) {
          // A rippled head trim keeps the clip where it starts: the footage
          // is cut from the front and the clip's end — and everything after
          // it — moves by what was cut.
          const d = ns - orig.start;
          clip.start = orig.start;
          for (const r of ripple) r.c.start = r.s - d;
        }
      } else {
        // Right trim stops at the comp end; videos longer than their
        // source loop, so no source-length clamp. On a REVERSED clip the
        // right edge is where the footage runs down to `in`, so this edge
        // slides `in` instead: shortening drops the EARLIEST source, and
        // extending runs out of it once `in` reaches 0 — unless the clip
        // cycles a loop region, which repeats forever and keeps `in`.
        const end = orig.start + orig.dur;
        let ne = this._snapTime(end + dxT, snapOpts);
        if (partner) {
          ne = clamp(ne, Math.max(orig.start + minDur, this._leftLimit(partner, pOrig)),
            Math.min(pOrig.start + pOrig.dur - minDur, this._rightLimit(clip, orig)));
          this._setLeftEdge(partner, pOrig, ne);
        } else if (ripple) {
          ne = clamp(ne, orig.start + minDur, Math.min(this._rightLimit(clip, orig), end + rippleRoom));
          for (const r of ripple) r.c.start = r.s + (ne - end);
        } else {
          const wallR = trackWalls(home, { ...clip, start: orig.start, dur: orig.dur }).right;
          ne = Math.min(ne, this._rightLimit(clip, orig), wallR);
          ne = clamp(ne, orig.start + minDur, Math.max(orig.start + minDur, Math.min(wallR, comp.dur)));
        }
        this._setRightEdge(clip, orig, ne);
      }
      // While trimming, preview the frame at the cut point so you can see
      // exactly where the clip will start / end when released.
      if (mode === 'trim-l') {
        this.host.setTrimPreview?.(clip.start);
      } else if (mode === 'trim-r') {
        this.host.setTrimPreview?.(Math.max(clip.start, clipEnd(clip) - 1 / comp.fps));
      }
      ensureDur(comp);
      this.host.onModelChange({ structural: false, transient: true });
      this._renderSoon();
    };

    // pointercancel (touch, OS gesture, focus loss) ends the drag like a
    // release — it used to leave the listeners attached, the clip following
    // the mouse on hover.
    const onUp = (ev) => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      this.host.setTrimPreview?.(null);
      if (moved) {
        this.host.history.commit(comp);
        this.host.onModelChange({ structural: true });
        this.render();
      } else {
        this.host.history.cancel();
        if (wasSelected && additive) this._select(clip.id, true);   // toggle off
        else if (wasSelected) this._select(clip.id, false);
      }
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  }

  /** Whether a clip plays footage with a beginning and an end. Adjustment
   * layers, titles, shapes and stills have nothing to run out of. An asset
   * the host can't name is assumed timed. */
  _timedSource(clip) {
    if (!hasSource(clip)) return false;
    const kind = this.host.assetOf(clip.assetId)?.kind;
    return !kind || kind === 'video' || kind === 'audio';
  }

  /** The earliest a clip's left edge can go before its footage runs out
   * (`orig` = the clip as the drag found it). Reversed, loop-cycled and
   * time-remapped clips never run out on this side. */
  _leftLimit(clip, orig) {
    if (!this._timedSource(clip) || clipReversed(clip) || clipLoopSpan(clip) > 0 || clipTimeRemap(clip)) return 0;
    return orig.start - orig.in / clipRate(clip);
  }

  /** The latest a clip's right edge can go: only a reversed clip runs out
   * here (forward footage loops past its end). */
  _rightLimit(clip, orig) {
    if (!this._timedSource(clip) || !clipReversed(clip) || clipLoopSpan(clip) > 0 || clipTimeRemap(clip)) return Infinity;
    return orig.start + orig.dur + orig.in / clipRate(clip);
  }

  /** Move a clip's left edge to comp time `ns`, its right edge staying put.
   * The caller has already clamped `ns`. */
  _setLeftEdge(clip, orig, ns) {
    const rate = clipRate(clip);
    const rev = clipReversed(clip);
    const looped = clipLoopSpan(clip) > 0 || !!clipTimeRemap(clip);
    const d = ns - orig.start;
    clip.start = ns;
    clip.dur = orig.dur - d;
    if (hasSource(clip) && !rev && !looped) clip.in = orig.in + d * rate;
    // A forward loop-cycled clip anchors its cycle on the left edge:
    // the phase moves with it so the picture stays put.
    if (clipLoopSpan(clip) && !rev && !clipTimeRemap(clip))
      clip.loopPhase = (orig.loopPhase ?? 0) + d * rate;
    // Keys stay put in comp time: shift clip-relative times by -d —
    // and oscillators, which run on clip time, advance their phase to
    // match (as splitClip does).
    this._shiftKeys(clip, -d, orig);
  }

  /** Move a clip's right edge to comp time `ne`, its left edge staying put. */
  _setRightEdge(clip, orig, ne) {
    const rate = clipRate(clip);
    const rev = clipReversed(clip);
    const looped = clipLoopSpan(clip) > 0 || !!clipTimeRemap(clip);
    clip.dur = ne - orig.start;
    if (hasSource(clip) && rev && !looped) clip.in = orig.in - (clip.dur - orig.dur) * rate;
    // A reversed loop-cycled clip anchors its cycle on the right edge.
    if (clipLoopSpan(clip) && rev && !clipTimeRemap(clip))
      clip.loopPhase = (orig.loopPhase ?? 0) + (orig.dur - clip.dur) * rate;
  }

  /* On left trim the drag applies a running delta from `orig`; recompute key
   * times from their captured originals so repeated moves don't accumulate. */
  _shiftKeys(clip, delta, orig) {
    if (!orig._keySnapshot) {
      orig._keySnapshot = [];
      eachClipProp(clip, (p) =>
        orig._keySnapshot.push({ p, times: p.keys.map((k) => k.t), phase: p.driver?.phase ?? 0 }));
    }
    for (const snap of orig._keySnapshot) {
      snap.p.keys.forEach((k, i) => { k.t = snap.times[i] + delta; });
      // Oscillators run on clip time too (audio drivers sample comp time).
      const drv = snap.p.driver;
      if (drv && drv.source !== 'audio') drv.phase = snap.phase - delta * (drv.freq ?? 0);
    }
  }

  /* ---- property rows ---- */

  _renderPropRow(clip, def) {
    const comp = this.host.comp();
    const head = this._mkHeadRow('prop', PROP_H);
    const prop = this.host.getProp(clip, def.key);
    const anim = !!prop?.anim;

    const stopwatch = document.createElement('button');
    stopwatch.className = 'tl-stopwatch' + (anim ? ' on' : '');
    stopwatch.textContent = '⏱';
    stopwatch.title = anim
      ? 'animation ON — click to freeze at the current value (deletes keyframes)'
      : 'enable animation — sets a keyframe at the playhead';
    stopwatch.addEventListener('click', () => this.host.toggleAnim(clip, def.key));

    const label = document.createElement('span');
    label.className = 'tl-prop-name';
    // Several effects on one clip can expose the same parameter name, so
    // qualify effect params with the effect they belong to.
    if (def.effectName) {
      const owner = document.createElement('span');
      owner.className = 'tl-prop-owner';
      owner.textContent = `${def.effectName} · `;
      label.append(owner, def.label);
    } else {
      label.textContent = def.label;
    }
    label.title = `${clip.name}${def.effectName ? ` › ${def.effectName}` : ''} · ` +
      `${def.label}${def.unit ? ` (${def.unit})` : ''}`;

    const val = document.createElement('input');
    val.className = 'tl-prop-val';
    val.type = 'number';
    if (def.step) val.step = String(def.step);
    val.value = fmtNum(this.host.valueAt(clip, def.key));
    val.title = anim ? 'value at playhead — typing adds/updates a keyframe' : 'value';
    val.addEventListener('keydown', (e) => e.stopPropagation());
    val.addEventListener('change', () => {
      const v = parseFloat(val.value);
      if (!Number.isNaN(v)) this.host.setPropValue(clip, def.key, v);
    });
    if (anim) this.animInputs.push({ clip, key: def.key, input: val });

    const nav = document.createElement('span');
    nav.className = 'tl-kf-nav';
    const tRel = () => this.host.time() - clip.start;
    const prev = this._miniBtn('◀', 'previous keyframe', false, () => {
      const keys = (this.host.getProp(clip, def.key)?.keys ?? []).filter((k) => k.t < tRel() - 1e-4);
      if (keys.length) this.host.setTime(clip.start + keys[keys.length - 1].t);
    });
    const diamond = this._miniBtn('◆', 'add / remove keyframe at playhead', false, () =>
      this.host.toggleKey(clip, def.key));
    diamond.classList.add('tl-kf-toggle');
    const next = this._miniBtn('▶', 'next keyframe', false, () => {
      const keys = (this.host.getProp(clip, def.key)?.keys ?? []).filter((k) => k.t > tRel() + 1e-4);
      if (keys.length) this.host.setTime(clip.start + keys[0].t);
    });
    nav.append(prev, diamond, next);
    head.append(stopwatch, label, val, nav);

    const row = this._mkRow('prop', PROP_H);

    // Lane shading over the clip's active range.
    const lane = document.createElement('div');
    lane.className = 'tl-prop-lane';
    lane.style.left = `${this._timeToX(clip.start)}px`;
    lane.style.width = `${Math.max(this._timeToX(clip.dur), 4)}px`;
    row.appendChild(lane);

    // Alt-click (or double-click) on the row adds a key at that time.
    row.addEventListener('pointerdown', (e) => {
      if (!e.altKey || e.target !== row && e.target !== lane) return;
      const t = this._snapTime(this._timeAtClientX(e.clientX));
      this.host.setTime(t);
      this.host.toggleKey(clip, def.key);
    });
    row.addEventListener('dblclick', (e) => {
      if (e.target !== row && e.target !== lane) return;
      const t = this._snapTime(this._timeAtClientX(e.clientX));
      this.host.setTime(t);
      this.host.toggleKey(clip, def.key);
    });

    // Connecting segments + diamonds.
    if (prop?.anim && prop.keys.length) {
      for (let i = 0; i < prop.keys.length - 1; i++) {
        const a = prop.keys[i], b = prop.keys[i + 1];
        const seg = document.createElement('div');
        seg.className = 'tl-kf-seg' + (a.e === 'hold' ? ' hold' : '');
        seg.style.left = `${this._timeToX(clip.start + a.t)}px`;
        seg.style.width = `${Math.max(this._timeToX(b.t - a.t), 0)}px`;
        row.appendChild(seg);
      }
      for (const key of prop.keys) this._renderKey(row, clip, prop, key, def);
    }
  }

  _renderKey(row, clip, prop, key, def) {
    const el = document.createElement('div');
    el.className = 'tl-kf' + (this.selKeys.has(key) ? ' sel' : '') + (key.e === 'hold' ? ' hold' : '');
    el.style.left = `${this._timeToX(clip.start + key.t)}px`;
    const fps = this.host.comp().fps;
    // A time-remap key's value is a source time — show it as one.
    const shown = def.key === TIME_PROP ? `source ${fmtTimecode(key.v, fps)}` : fmtNum(key.v);
    el.title = `${def.label} = ${shown} @ ${fmtTimecode(clip.start + key.t, fps)} · ${key.e}`;
    el._key = key;
    this.keyOwners.set(key, { clip, prop });

    el.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      e.stopPropagation();
      e.preventDefault();
      if (e.shiftKey) {
        if (this.selKeys.has(key)) this.selKeys.delete(key);
        else this.selKeys.add(key);
      } else if (!this.selKeys.has(key)) {
        this.selKeys = new Set([key]);
      }
      this._refreshSelectionStyles();

      const comp = this.host.comp();
      const startX = e.clientX;
      const origTimes = [...this.selKeys].map((k) => ({ k, t: k.t }));
      let moved = false;
      this.host.history.begin(comp);
      const onMove = (ev) => {
        const dt = (ev.clientX - startX) / this.pps;
        if (!moved && Math.abs(ev.clientX - startX) < 3) return;
        moved = true;
        for (const { k, t } of origTimes) {
          const owner = this.keyOwners.get(k) ?? { clip };
          const abs = this._snapTime(owner.clip.start + t + dt);
          k.t = clamp(abs - owner.clip.start, 0, owner.clip.dur);
        }
        for (const { k } of origTimes) {
          const owner = this.keyOwners.get(k);
          if (owner) sortKeys(owner.prop);
        }
        this.host.onModelChange({ structural: false, transient: true });
        this._renderSoon();
      };
      const onUp = () => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        window.removeEventListener('pointercancel', onUp);
        if (moved) {
          this.host.history.commit(comp);
          this.host.onModelChange({ structural: false });
          this.render();
        } else {
          this.host.history.cancel();
        }
      };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      window.addEventListener('pointercancel', onUp);
    });

    el.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (!this.selKeys.has(key)) { this.selKeys = new Set([key]); this._refreshSelectionStyles(); }
      const comp = this.host.comp();
      // Easing lives on the key that STARTS a segment; applying a choice to
      // both segments touching the selected key matches what people mean by
      // "make this keyframe linear/bouncy" (and makes picking either end of
      // a two-key tween equivalent).
      const segmentsOf = (k) => {
        const owner = this.keyOwners.get(k);
        if (!owner) return [];
        const keys = owner.prop.keys;
        const i = keys.indexOf(k);
        const segs = [];
        if (i >= 0 && i < keys.length - 1) segs.push(k);      // outgoing
        if (i > 0) segs.push(keys[i - 1]);                     // incoming
        return segs;
      };
      const current = new Set(segmentsOf(key).map((s) => s.e));
      const items = EASING_LABELS.map(([id, name]) => ({
        label: name,
        checked: current.size === 1 && current.has(id),
        action: () => {
          this.host.history.record(comp, () => {
            for (const k of this.selKeys) for (const s of segmentsOf(k)) s.e = id;
          });
          this.host.onModelChange({ structural: false });
        },
      }));
      items.push('-', {
        label: 'Delete keyframe' + (this.selKeys.size > 1 ? 's' : ''),
        danger: true,
        action: () => this.deleteSelection(),
      });
      showMenu(e.clientX, e.clientY, items);
    });

    el.addEventListener('dblclick', (e) => {
      e.stopPropagation();
      this.host.setTime(clip.start + key.t);
    });

    row.appendChild(el);
  }

  /* ---- operations -------------------------------------------------------- */

  splitAtPlayhead() {
    const comp = this.host.comp();
    const t = quantize(this.host.time(), comp.fps);
    const sel = this._actSel();
    this._split(t, sel.size
      ? [...sel].map((id) => findClip(comp, id)).filter(Boolean)
      : this._clipsAt(t));
  }

  /** Every clip that comp time `t` falls strictly inside, as {track, clip}. */
  _clipsAt(t) {
    return this.host.comp().tracks.flatMap((track) =>
      track.clips.filter((c) => t > c.start && t < clipEnd(c)).map((clip) => ({ track, clip })));
  }

  /** Cut the given {track, clip} pairs at comp time `t` as one undo step.
   * Returns how many were actually cut. */
  _split(t, targets) {
    const comp = this.host.comp();
    let n = 0;
    const pairs = [];
    this.host.history.record(comp, () => {
      for (const { track, clip } of targets) {
        const right = splitClip(clip, t);
        if (right) { track.clips.push(right); pairs.push([clip.id, right.id]); n++; }
      }
    });
    // State the model doesn't hold (mask stacks) follows the new half.
    for (const [from, to] of pairs) this.host.cloneClipState?.(from, to);
    if (n) {
      this.host.onModelChange({ structural: true });
      this.host.status(`split ${n} clip${n > 1 ? 's' : ''} at ${fmtTimecode(t, comp.fps)}`);
    }
    return n;
  }

  /* ---- split tool ---------------------------------------------------------
   * A mode (toolbar 🔪 / C): the line under the pointer is where a click
   * will cut. Over a clip it cuts that clip; with Shift, every clip the
   * line crosses. */

  setTool(tool) {
    this.tool = tool === 'razor' ? 'razor' : 'select';
    this.root.classList.toggle('tool-razor', this.tool === 'razor');
    this._syncToggles();
    this._updateCutLine();
  }

  /** Cut at comp time `t`: the one clip named, or with no id every clip
   * under `t`. */
  cutAt(t, clipId = null) {
    const comp = this.host.comp();
    return this._split(t, clipId ? [findClip(comp, clipId)].filter(Boolean) : this._clipsAt(t));
  }

  /** Where a press at clientX would cut, and which clip is under it. The
   * time snaps like any edge (frames, the playhead, other clips' edges, the
   * beat grid) — but a snap that lands on the hovered clip's own edge would
   * cut nothing, so it falls back to the frame under the pointer. */
  _cutTarget(clientX, clipEl, all = false) {
    const comp = this.host.comp();
    const raw = this._timeAtClientX(clientX);
    const clip = (clipEl && findClip(comp, clipEl.dataset.clipId)?.clip) || null;
    let t = this._snapTime(raw, { excludeClip: clip });
    if (clip && !all && (t <= clip.start + 1e-6 || t >= clipEnd(clip) - 1e-6)) {
      const frame = 1 / comp.fps;
      t = clamp(quantize(raw, comp.fps), clip.start + frame, clipEnd(clip) - frame);
    }
    return { t, clip };
  }

  /** Place (or hide) the hover line. Called with the pointer event that
   * moved it, or with nothing to re-place it after a scroll, zoom or render
   * under a pointer that stayed still. */
  _updateCutLine(e) {
    if (e) this._cutPtr = { x: e.clientX, y: e.clientY, shift: e.shiftKey };
    const p = this._cutPtr;
    const line = this.cutLine;
    const under = this.tool === 'razor' && p ? document.elementFromPoint?.(p.x, p.y) : null;
    if (!under || !this.scrollEl.contains(under) || under === this.ruler) { line.hidden = true; return; }
    const clipEl = under.closest('.tl-clip');
    const { t, clip } = this._cutTarget(p.x, clipEl, p.shift);
    line.hidden = false;
    line.style.transform = `translateX(${this._timeToX(t)}px)`;
    line.classList.toggle('all', p.shift && this._clipsAt(t).length > 0);
    line.firstElementChild.textContent = fmtTimecode(t, this.host.comp().fps);
    // The solid stretch marks the one clip a plain click will cut.
    const mark = line.lastElementChild;
    const row = !p.shift && clip ? clipEl.closest('.tl-row') : null;
    mark.hidden = !row;
    if (row) {
      mark.style.top = `${this.rowsEl.offsetTop + row.offsetTop}px`;
      mark.style.height = `${row.offsetHeight}px`;
    }
  }

  /** Ctrl+D: copy the selected clips onto NEW tracks at exactly their
   * source timing, and select the copies. */
  duplicateSelection() {
    const comp = this.host.comp();
    const sel = this._selectionInOrder();
    if (!sel.length) return;
    const copies = [];
    const pairs = [];
    this.host.history.record(comp, () => {
      // Copies ALWAYS get their own track(s): one new track directly above
      // each source track, holding that track's copies.
      const lanes = new Map();
      for (const { clip } of sel) {
        // Fresh effect ids: they key compiled runtimes and editor state,
        // so the copy must not share them with the original.
        const copy = reidEffects(structuredClone(clip));
        copy.id = uid('clip');
        pairs.push([clip.id, copy.id]);
        const src = trackOf(comp, clip);
        if (!lanes.has(src)) lanes.set(src, newTrack(src.name));
        lanes.get(src).clips.push(copy);
        copies.push(copy.id);
      }
      [...lanes.entries()]
        .map(([src, lane]) => [comp.tracks.indexOf(src), lane])
        .sort((a, b) => b[0] - a[0])
        .forEach(([i, lane]) => comp.tracks.splice(i, 0, lane));
      ensureDur(comp);
    });
    for (const [from, to] of pairs) this.host.cloneClipState?.(from, to);
    this.selClips = new Set(copies);
    this.host.onModelChange({ structural: true });
    this.host.onSelect?.();
    this.host.status(`duplicated ${copies.length} clip${copies.length > 1 ? 's' : ''}`);
  }

  deleteSelection() {
    const comp = this.host.comp();
    if (this.selKeys.size) {
      this.host.history.record(comp, () => {
        for (const key of this.selKeys) {
          const owner = this.keyOwners.get(key);
          if (!owner) continue;
          const i = owner.prop.keys.indexOf(key);
          if (i >= 0) owner.prop.keys.splice(i, 1);
          if (owner.prop.keys.length === 0) owner.prop.anim = false;
        }
      });
      this.selKeys.clear();
      this.host.onModelChange({ structural: false });
      return;
    }
    const sel = this._actSel();
    if (sel.size) {
      this.host.history.record(comp, () => {
        for (const track of comp.tracks)
          track.clips = track.clips.filter((c) => !sel.has(c.id));
        removeEmptyTracks(comp);
      });
      this.selClips.clear();
      this.host.onModelChange({ structural: true });
      this.host.onSelect();
    }
  }

  /* ---- per-frame ---------------------------------------------------------- */

  updatePlayhead(force = false) {
    const comp = this.host.comp();
    const t = this.host.time();
    const x = this._timeToX(t);
    this.playheadEl.style.transform = `translateX(${x}px)`;

    if (document.activeElement !== this.timeInput)
      this.timeInput.value = fmtTimecode(t, comp.fps);
    this.playBtn.textContent = this.host.playing() ? '⏸' : '▶';

    // Follow the playhead while playing.
    if (this.host.playing() && this.follow) {
      const viewL = this.scrollEl.scrollLeft;
      const viewW = this.scrollEl.clientWidth;
      if (x < viewL || x > viewL + viewW - 40)
        this.scrollEl.scrollLeft = Math.max(0, x - viewW * 0.15);
    }

    this._syncNavPlayhead();

    // Live value readouts for animated properties.
    for (const { clip, key, input } of this.animInputs)
      if (document.activeElement !== input)
        input.value = fmtNum(this.host.valueAt(clip, key));

    if (force) this._drawRuler();
  }
}
