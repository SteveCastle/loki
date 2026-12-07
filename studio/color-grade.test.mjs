import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const src = readFileSync(new URL('./color-grade.js', import.meta.url));
const {
  newGrade, isNeutralGrade, resetGradePart, wheelToRgb, gradeUniforms,
  parseCube, sampleLut, lutToStrip, sampleStrip, GRADE_PRIMARIES,
} = await import(`data:text/javascript;base64,${src.toString('base64')}`);

const near = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;

/** A .cube text for a function, red fastest. */
function cube(n, fn, extra = '') {
  const lines = [`TITLE "test"`, `LUT_3D_SIZE ${n}`, extra];
  for (let b = 0; b < n; b++)
    for (let g = 0; g < n; g++)
      for (let r = 0; r < n; r++)
        lines.push(fn(r / (n - 1), g / (n - 1), b / (n - 1)).map((v) => v.toFixed(6)).join(' '));
  return lines.join('\n');
}

test('a new grade is neutral and its uniforms are the identity', () => {
  const g = newGrade();
  assert.ok(isNeutralGrade(g));
  const u = gradeUniforms(g);
  for (const p of GRADE_PRIMARIES) assert.equal(u[p.key], p.def);
  for (const c of ['r', 'g', 'b']) {
    assert.equal(u[`lift_${c}`], 0);
    assert.equal(u[`gamma_${c}`], 1);
    assert.equal(u[`gain_${c}`], 1);
    assert.equal(u[`offset_${c}`], 0);
  }
  assert.equal(u.lut_mix, 0);
  g.contrast = 1.2;
  assert.ok(!isNeutralGrade(g));
  resetGradePart(g, 'contrast');
  assert.ok(isNeutralGrade(g));
});

test('wheels: luminance-neutral pushes, on the vectorscope axes', () => {
  // any direction: the push adds no Rec.601 luma
  for (let a = 0; a < 6.28; a += 0.3) {
    const [r, g, b] = wheelToRgb(Math.cos(a), Math.sin(a));
    assert.ok(Math.abs(0.299 * r + 0.587 * g + 0.114 * b) < 1e-3, `luma at ${a}`);
  }
  // red sits up-left on a scope (≈ 103°–109°): the wheel pushes red there
  const red = wheelToRgb(Math.cos(1.9), Math.sin(1.9));
  assert.ok(red[0] > 0.3 && red[0] > red[1] && red[0] > red[2], `${red}`);
  // +x is Cb: toward blue
  const blue = wheelToRgb(1, 0);
  assert.ok(blue[2] > 0.9 && blue[0] < 0.05);
  // outside the disk is clamped to the rim
  assert.deepEqual(wheelToRgb(3, 0), wheelToRgb(1, 0));
});

test('wheel masters: lift raises, gain scales, gamma stays positive', () => {
  const g = newGrade();
  g.lift.m = 1; g.gain.m = -0.5; g.gamma.m = -5;
  const u = gradeUniforms(g);
  assert.ok(near(u.lift_r, 0.25) && near(u.lift_b, 0.25));
  assert.ok(near(u.gain_g, 0.5));
  assert.ok(u.gamma_r >= 0.05);
});

test('.cube: parses 3D, 1D, domains and comments; rejects broken files', () => {
  const l = parseCube(cube(2, (r, g, b) => [r, g, b], '# comment\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1'));
  assert.equal(l.kind, '3d');
  assert.equal(l.size, 2);
  assert.equal(l.title, 'test');
  assert.equal(l.data.length, 24);
  const one = parseCube('LUT_1D_SIZE 3\n0 0 0\n0.25 0.5 0.75\n1 1 1');
  assert.equal(one.kind, '1d');
  assert.deepEqual(sampleLut(one, 0.25, 0.25, 0.25).map((v) => +v.toFixed(4)), [0.125, 0.25, 0.375]);
  assert.throws(() => parseCube('hello'), /LUT_3D_SIZE/);
  assert.throws(() => parseCube('LUT_3D_SIZE 2\n0 0 0'), /expected 8 entries/);
  assert.throws(() => parseCube('LUT_3D_SIZE 2\n0 0 zero\n'), /bad number/);
});

test('strip: a LUT copied to the GPU strip reads back the same colours', () => {
  const fn = (r, g, b) => [Math.sqrt(r), g * g, 1 - b];          // a non-trivial, smooth LUT
  const lut = parseCube(cube(17, fn));
  const strip = lutToStrip(lut);
  assert.equal(strip.size, 17);
  assert.equal(strip.width, 17 * 17);
  for (const [r, g, b] of [[0, 0, 0], [1, 1, 1], [0.3, 0.6, 0.9], [0.51, 0.02, 0.77]]) {
    const want = sampleLut(lut, r, g, b);
    const got = sampleStrip(strip, r, g, b);
    for (let c = 0; c < 3; c++) assert.ok(Math.abs(got[c] - want[c]) < 2.5 / 255, `${[r, g, b]} ch${c}: ${got[c]} vs ${want[c]}`);
  }
});

test('strip: 1D LUTs and odd domains are resampled onto a 3D grid', () => {
  const one = parseCube('LUT_1D_SIZE 2\n0 0 0\n0.5 1 1');           // halves red
  const s = lutToStrip(one);
  assert.equal(s.size, 33);
  const got = sampleStrip(s, 0.8, 0.8, 0.8);
  assert.ok(Math.abs(got[0] - 0.4) < 0.01 && Math.abs(got[1] - 0.8) < 0.01, `${got}`);
  // a cube over a 0…2 domain: input 0.5 is grid point 0.25 of the way
  const wide = parseCube(cube(3, (r, g, b) => [r, g, b], 'DOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2'));
  const ws = lutToStrip(wide);
  const v = sampleStrip(ws, 0.5, 0.5, 0.5);
  assert.ok(Math.abs(v[0] - 0.25) < 0.01, `${v}`);
});
