/*
 * slangfx studio — track colour grading: the model and the maths.
 *
 * A grade belongs to a TRACK (`track.grade`) and is applied to every media
 * clip on it, first in the clip's own effect chain (so footage is corrected
 * before any creative effect sees it). The shader is shaders/color/grade/.
 *
 *   track.grade = {
 *     enabled,
 *     exposure, contrast, pivot, highlights, shadows,
 *     temperature, tint, hue, saturation, vibrance,
 *     lift: {x, y, m}, gamma: {x, y, m}, gain: {x, y, m}, offset: {x, y, m},
 *     lut: null | { id, mix, order: 'pre' | 'post' },
 *   }
 *   comp.luts = { [id]: { name, size, dataURL } }   // shared, stored once
 *
 * A colour wheel's (x, y) is a point in the unit disk read as Cb / Cr — the
 * vectorscope's own axes, so pushing the dot toward red on the wheel pushes
 * the picture toward red on a scope — and `m` is the wheel's master level.
 *
 * LUTs: Adobe / Resolve `.cube` (3D, or 1D expanded to 3D, any DOMAIN), sent
 * to the GPU as an 8-bit "strip": N tiles of N×N side by side, red across a
 * tile, green down it, blue picking the tile. The shader interpolates within
 * a tile with the sampler and between tiles itself (trilinear in all).
 *
 * UI-free (no DOM): app.js renders the panel and the strip image.
 */

/** Slider-style primaries, in panel order. */
export const GRADE_PRIMARIES = [
  { key: 'exposure', label: 'Exposure', min: -4, max: 4, step: 0.01, def: 0, unit: 'stops', hint: 'brightness in stops of light, before everything else (linear light)' },
  { key: 'contrast', label: 'Contrast', min: 0, max: 2, step: 0.01, def: 1, unit: '×', hint: 'around the pivot: tones above it brighten, below it darken' },
  { key: 'pivot', label: 'Pivot', min: 0.1, max: 0.9, step: 0.005, def: 0.435, unit: '', hint: 'the tone contrast turns around (0.435 is middle grey)' },
  { key: 'highlights', label: 'Highlights', min: -1, max: 1, step: 0.01, def: 0, unit: '', hint: 'lift or pull back the bright tones only' },
  { key: 'shadows', label: 'Shadows', min: -1, max: 1, step: 0.01, def: 0, unit: '', hint: 'open up or crush the dark tones only' },
  { key: 'temperature', label: 'Temperature', min: -1, max: 1, step: 0.01, def: 0, unit: '', hint: 'white balance: warmer (+, amber) or cooler (−, blue), in linear light' },
  { key: 'tint', label: 'Tint', min: -1, max: 1, step: 0.01, def: 0, unit: '', hint: 'white balance: magenta (+) or green (−)' },
  { key: 'hue', label: 'Hue', min: -180, max: 180, step: 0.5, def: 0, unit: '°', hint: 'rotate every hue around the grey axis' },
  { key: 'saturation', label: 'Saturation', min: 0, max: 2, step: 0.01, def: 1, unit: '×', hint: 'colour intensity of everything' },
  { key: 'vibrance', label: 'Vibrance', min: -1, max: 1, step: 0.01, def: 0, unit: '', hint: 'saturation that spares what is already saturated (and skin)' },
];

/** The four colour wheels. `chroma` and `master` scale the wheel's dot and
 * level into the shader's per-channel values. */
export const GRADE_WHEELS = [
  { key: 'lift', label: 'Lift', hint: 'shadows: tint and raise or lower the blacks, whites stay put', chroma: 0.25, master: 0.25, base: 0 },
  { key: 'gamma', label: 'Gamma', hint: 'midtones: tint and brighten or darken the mids, ends stay put', chroma: 0.35, master: 0.5, base: 1 },
  { key: 'gain', label: 'Gain', hint: 'highlights: tint and scale the whites, black stays put', chroma: 0.5, master: 1, base: 1 },
  { key: 'offset', label: 'Offset', hint: 'everything: shift all tones together', chroma: 0.15, master: 0.2, base: 0 },
];

/** A neutral grade (every control at its default, no LUT). */
export function newGrade() {
  const g = { enabled: true, lut: null };
  for (const p of GRADE_PRIMARIES) g[p.key] = p.def;
  for (const w of GRADE_WHEELS) g[w.key] = { x: 0, y: 0, m: 0 };
  return g;
}

/** True when the grade would leave the picture exactly as it is. */
export function isNeutralGrade(g) {
  if (!g) return true;
  if (g.lut?.id && (g.lut.mix ?? 1) > 0) return false;
  for (const p of GRADE_PRIMARIES) if (Math.abs((g[p.key] ?? p.def) - p.def) > 1e-6) return false;
  for (const w of GRADE_WHEELS) {
    const v = g[w.key];
    if (v && (Math.abs(v.x) > 1e-6 || Math.abs(v.y) > 1e-6 || Math.abs(v.m) > 1e-6)) return false;
  }
  return true;
}

/** Reset one part of a grade: a primary key, a wheel key, 'lut', or 'all'. */
export function resetGradePart(g, part) {
  const n = newGrade();
  if (part === 'all') { for (const k of Object.keys(n)) if (k !== 'enabled') g[k] = structuredClone(n[k]); return; }
  if (part in n) g[part] = structuredClone(n[part]);
}

/**
 * A wheel point (Cb, Cr) in the unit disk → a luminance-neutral RGB push,
 * via YCbCr with Y = 0 (Rec.601 weights, as a vectorscope draws). Scaled so
 * the rim reaches 1 on the strongest channel.
 * @returns {[number, number, number]}
 */
export function wheelToRgb(x, y) {
  const r2 = x * x + y * y;
  if (r2 > 1) { const k = 1 / Math.sqrt(r2); x *= k; y *= k; }
  const cb = x, cr = y;
  const r = 1.402 * cr, g = -0.344136 * cb - 0.714136 * cr, b = 1.772 * cb;
  return [r / 1.772, g / 1.772, b / 1.772];
}

/** The display colour for a direction on the wheel (for drawing its ring). */
export function wheelHueColor(angle, strength = 0.5) {
  const [r, g, b] = wheelToRgb(Math.cos(angle), Math.sin(angle));
  const c = (v) => Math.round(255 * Math.min(1, Math.max(0, 0.5 + strength * v * 1.4)));
  return `rgb(${c(r)}, ${c(g)}, ${c(b)})`;
}

/**
 * The shader's parameter values for a grade.
 * @param {object} g          the track's grade
 * @param {boolean} lutReady  whether the LUT's texture is bound (else its mix is 0)
 * @returns {Record<string, number>}
 */
export function gradeUniforms(g, lutReady = false) {
  const u = {};
  for (const p of GRADE_PRIMARIES) u[p.key] = Number.isFinite(g?.[p.key]) ? g[p.key] : p.def;
  for (const w of GRADE_WHEELS) {
    const v = g?.[w.key] ?? { x: 0, y: 0, m: 0 };
    const [r, gg, b] = wheelToRgb(v.x ?? 0, v.y ?? 0);
    const m = (v.m ?? 0) * w.master;
    const ch = [r, gg, b].map((c) => w.base + m + c * w.chroma);
    // gamma is an exponent: keep it positive
    const fix = w.key === 'gamma' ? (c) => Math.max(0.05, c) : (c) => c;
    u[`${w.key}_r`] = fix(ch[0]);
    u[`${w.key}_g`] = fix(ch[1]);
    u[`${w.key}_b`] = fix(ch[2]);
  }
  u.lut_mix = lutReady && g?.lut?.id ? Math.min(1, Math.max(0, g.lut.mix ?? 1)) : 0;
  u.lut_pre = g?.lut?.order === 'pre' ? 1 : 0;
  return u;
}

/* ---- LUTs ---------------------------------------------------------------- */

/**
 * Parse an Adobe / Resolve `.cube` file.
 * @returns {{title:string, kind:'3d'|'1d', size:number, data:Float32Array,
 *            domainMin:number[], domainMax:number[]}}
 *   `data` is RGB triples, red fastest (then green, then blue for 3D).
 */
export function parseCube(text) {
  let title = '', size3 = 0, size1 = 0;
  let dmin = [0, 0, 0], dmax = [1, 1, 1];
  const vals = [];
  for (const raw of String(text).split(/\r?\n/)) {
    const line = raw.replace(/#.*/, '').trim();
    if (!line) continue;
    const parts = line.split(/\s+/);
    const key = parts[0].toUpperCase();
    if (key === 'TITLE') { title = line.slice(5).trim().replace(/^"|"$/g, ''); continue; }
    if (key === 'LUT_3D_SIZE') { size3 = parseInt(parts[1], 10); continue; }
    if (key === 'LUT_1D_SIZE') { size1 = parseInt(parts[1], 10); continue; }
    if (key === 'DOMAIN_MIN') { dmin = parts.slice(1, 4).map(Number); continue; }
    if (key === 'DOMAIN_MAX') { dmax = parts.slice(1, 4).map(Number); continue; }
    if (key === 'LUT_3D_INPUT_RANGE' || key === 'LUT_1D_INPUT_RANGE') {
      const [lo, hi] = parts.slice(1, 3).map(Number);
      dmin = [lo, lo, lo]; dmax = [hi, hi, hi];
      continue;
    }
    if (/^[A-Z_]+$/.test(key)) continue;            // other keywords we don't need
    if (parts.length < 3) throw new Error(`not a .cube line: "${raw.trim().slice(0, 40)}"`);
    for (let i = 0; i < 3; i++) {
      const v = Number(parts[i]);
      if (!Number.isFinite(v)) throw new Error(`bad number in .cube: "${raw.trim().slice(0, 40)}"`);
      vals.push(v);
    }
  }
  if (!size3 && !size1) throw new Error('no LUT_3D_SIZE or LUT_1D_SIZE — is this a .cube LUT?');
  const kind = size3 ? '3d' : '1d';
  const size = size3 || size1;
  if (!(size >= 2 && size <= 256)) throw new Error(`unsupported LUT size ${size}`);
  const want = (kind === '3d' ? size ** 3 : size) * 3;
  if (vals.length !== want) throw new Error(`expected ${want / 3} entries for a ${size}${kind === '3d' ? '³' : ''} LUT, found ${vals.length / 3}`);
  if ([0, 1, 2].some((i) => !(dmax[i] > dmin[i]))) throw new Error('DOMAIN_MAX must be above DOMAIN_MIN');
  return { title, kind, size, data: Float32Array.from(vals), domainMin: dmin, domainMax: dmax };
}

/** A parsed LUT applied to one colour (input 0…1), trilinear (3D) or
 * per-channel linear (1D), honouring its domain. */
export function sampleLut(lut, r, g, b) {
  const { size: n, data, domainMin: lo, domainMax: hi } = lut;
  const pos = [r, g, b].map((v, i) => Math.min(1, Math.max(0, (v - lo[i]) / (hi[i] - lo[i]))) * (n - 1));
  if (lut.kind === '1d') {
    return pos.map((p, c) => {
      const i = Math.min(n - 2, Math.floor(p)), f = p - i;
      return data[i * 3 + c] * (1 - f) + data[(i + 1) * 3 + c] * f;
    });
  }
  const i0 = pos.map((p) => Math.min(n - 2, Math.floor(p)));
  const f = pos.map((p, k) => p - i0[k]);
  const at = (ri, gi, bi, c) => data[((bi * n + gi) * n + ri) * 3 + c];
  const out = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    let acc = 0;
    for (let dz = 0; dz < 2; dz++)
      for (let dy = 0; dy < 2; dy++)
        for (let dx = 0; dx < 2; dx++) {
          const w = (dx ? f[0] : 1 - f[0]) * (dy ? f[1] : 1 - f[1]) * (dz ? f[2] : 1 - f[2]);
          if (w) acc += w * at(i0[0] + dx, i0[1] + dy, i0[2] + dz, c);
        }
    out[c] = acc;
  }
  return out;
}

/**
 * The LUT as an 8-bit RGBA strip for the GPU: width N², height N, pixel
 * (b·N + r, g) = output for input (r, g, b)/(N−1). A 3D LUT on the default
 * domain is copied straight across (sizes up to 65); anything else — 1D,
 * an unusual domain, a bigger cube — is resampled onto a 33³ (or 65³) grid.
 * @returns {{size:number, width:number, height:number, rgba:Uint8ClampedArray}}
 */
export function lutToStrip(lut) {
  const direct = lut.kind === '3d' && lut.size <= 65
    && lut.domainMin.every((v) => v === 0) && lut.domainMax.every((v) => v === 1);
  const n = direct ? lut.size : lut.size > 65 ? 65 : 33;
  const w = n * n;
  const rgba = new Uint8ClampedArray(w * n * 4);
  const q = (v) => Math.round(Math.min(1, Math.max(0, v)) * 255);
  for (let bi = 0; bi < n; bi++)
    for (let gi = 0; gi < n; gi++)
      for (let ri = 0; ri < n; ri++) {
        let rgb;
        if (direct) {
          const k = ((bi * n + gi) * n + ri) * 3;
          rgb = [lut.data[k], lut.data[k + 1], lut.data[k + 2]];
        } else {
          // The strip's grid is the IMAGE's input (0…1); sampleLut maps
          // that into the LUT's own domain.
          rgb = sampleLut(lut, ri / (n - 1), gi / (n - 1), bi / (n - 1));
        }
        const o = ((gi * w) + bi * n + ri) * 4;
        rgba[o] = q(rgb[0]); rgba[o + 1] = q(rgb[1]); rgba[o + 2] = q(rgb[2]); rgba[o + 3] = 255;
      }
  return { size: n, width: w, height: n, rgba };
}

/** The same lookup the shader does on a strip (for tests): trilinear,
 * interpolating r and g inside a tile and b between tiles. */
export function sampleStrip(strip, r, g, b) {
  const { size: n, width: w, rgba } = strip;
  const px = (x, y, c) => rgba[(y * w + x) * 4 + c] / 255;
  const lerp = (a, b2, t) => a + (b2 - a) * t;
  const at = (bi, rr, gg) => {
    const x = rr * (n - 1), y = gg * (n - 1);
    const x0 = Math.min(n - 2, Math.floor(x)), y0 = Math.min(n - 2, Math.floor(y));
    const fx = x - x0, fy = y - y0;
    return [0, 1, 2].map((c) => lerp(
      lerp(px(bi * n + x0, y0, c), px(bi * n + x0 + 1, y0, c), fx),
      lerp(px(bi * n + x0, y0 + 1, c), px(bi * n + x0 + 1, y0 + 1, c), fx), fy));
  };
  const bp = Math.min(1, Math.max(0, b)) * (n - 1);
  const b0 = Math.min(n - 2, Math.floor(bp)), fb = bp - b0;
  const s0 = at(b0, r, g), s1 = at(b0 + 1, r, g);
  return s0.map((v, c) => lerp(v, s1[c], fb));
}
