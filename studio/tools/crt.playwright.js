// Run with Playwright on an open Studio page. Exercise a separate WebGPU
// chain with known video levels, including frames redrawn while paused.
async (page) => page.evaluate(async () => {
  const { SlangFx, loadToolchain } = await import('./engine/index.js');
  const { effects } = await (await fetch('effects.json')).json();
  const fx = await SlangFx.create({
    toolchain: await loadToolchain(),
    readFile: async (path) => (await fetch(path)).text(),
  });
  const check = (ok, message) => { if (!ok) throw new Error(message); };
  const same = (a, b) => a.every((v, i) => v === b[i]);
  const w = 321, h = 241;
  const field = new Uint8Array(w * h * 4);
  const setLevel = (v) => {
    field.fill(v);
    for (let i = 3; i < field.length; i += 4) field[i] = 255;
    fx.device.queue.writeTexture({ texture: fx.inputTexture }, field, { bytesPerRow: w * 4 }, [w, h]);
  };
  const render = async (frame, params = {}) => {
    fx.resetParams(0);
    for (const [key, value] of Object.entries(params))
      check(fx.setParam(0, key, value), `Missing control ${key}`);
    fx.render(null, frame / 30, frame);
    return (await fx.readPixels()).pixels;
  };
  const brightness = (px) => px.reduce((sum, v, i) => sum + (i % 4 === 3 ? 0 : v), 0);

  try {
    await fx.setSourceSize(w, h);
    const surfaces = [];
    for (const name of ['crt-arcade', 'crt-delta', 'crt-aperture']) {
      await fx.clearLayers();
      const preset = effects.find(e => e.category === 'crt' && e.name === name);
      check(preset, `Missing preset ${name}`);
      await fx.addLayer(preset.path);
      const layer = fx.getLayerInfo()[0];
      check(!layer.error, layer.error);
      setLevel(140);
      const lit = await render(0);
      check(!same(lit, field), `${name} inactive`);
      check(same(lit, await render(0)), `${name} paused frame changed`);
      check(brightness(await render(0, { drive: 0.25 })) < brightness(lit), `${name} paused edit`);
      check(same(await render(0, { amount: 0 }), field), `${name} bypass`);
      const mask = await render(0, { pitch: 6, mask_strength: 1 });
      check(!same(mask, await render(0, { mask_strength: 0 })), `${name} mask`);
      check(surfaces.every(other => !same(other, mask)), `${name} duplicate face`);
      surfaces.push(mask);

      // Blank the input after one lit field. The held field and a decaying
      // progressive phosphor should each survive, then clear on seek.
      setLevel(0);
      const off = { interlace: 0, persistence: 0, ambient: 0 };
      check(same(await render(1, off), field), `${name} black level`);
      check(brightness(await render(1, { ...off, interlace: 1 })) > 0, `${name} field hold`);
      setLevel(140);
      await render(10, off);
      setLevel(0);
      const trail = { ...off, persistence: 2 };
      const glow = await render(11, trail);
      check(same(glow, await render(11, trail)), `${name} paused decay`);
      const next = brightness(await render(12, trail));
      check(next > 0 && next < brightness(glow), `${name} persistence`);
      check(same(await render(18, trail), field), `${name} stale feedback after seek`);
    }
    for (const name of ['crt-wizard', 'crt-honeycomb', 'crt-chevron']) {
      await fx.clearLayers();
      const preset = effects.find(e => e.category === 'crt' && e.name === name);
      check(preset, `Missing preset ${name}`);
      await fx.addLayer(preset.path);
      const layer = fx.getLayerInfo()[0];
      check(!layer.error, layer.error);
      setLevel(0);
      check(same(await render(0), field), `${name} black level`);
      setLevel(128);
      const lit = await render(0);
      check(!same(lit, field), `${name} inactive`);
      check(same(lit, await render(1)), `${name} unstable grain`);
      check(same(await render(1, { amount: 0 }), field), `${name} bypass`);
      check(brightness(await render(1, { glow: 0 })) < brightness(lit), `${name} glow`);
      const flat = { pitch: 10, row_height: 2, curvature: 0, grain: 0, vignette: 0, convergence: 0 };
      const mask = await render(1, flat);
      check(surfaces.every(other => !same(other, mask)), `${name} duplicate face`);
      surfaces.push(mask);
      if (name === 'crt-wizard') {
        // Odd dimensions put a pixel exactly at the centre of the mark.
        const at = (x, y) => mask[4 * ((120 + y) * w + 160 + x)];
        check(at(0, 0) > at(5, 0) && at(10, 0) > at(5, 0), 'Wizard column spacing');
        check(at(0, 5) > at(5, 0) && at(0, 10) < at(0, 20) / 4, 'Wizard tall marks and scanline gaps');
        check(brightness(await render(1, { ...flat, height: 0.8 })) > brightness(mask), 'Wizard mark height');
      }
    }
    return 'CRT presets passed';
  } finally {
    fx.destroy();
  }
})
