// Run on an open Studio page. Exercise the published presets with a
// high-contrast gradient, without touching the user's composition.
async (page) => page.evaluate(async () => {
  const { SlangFx, loadToolchain } = await import('./engine/index.js');
  const { effects } = await (await fetch('effects.json')).json();
  const fx = await SlangFx.create({
    toolchain: await loadToolchain(),
    readFile: async (path) => (await fetch(path)).text(),
  });
  const check = (ok, message) => { if (!ok) throw new Error(message); };
  const same = (a, b) => a.every((v, i) => v === b[i]);
  const w = 512, h = 384;
  const input = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = 4 * (y * w + x);
      const stripe = Math.abs(x - y) < 19;
      input[i] = stripe ? 255 : x >> 1;
      input[i + 1] = stripe ? 255 : Math.floor(255 * y / h);
      input[i + 2] = (x ^ y) & 32 ? 225 : 25;
      input[i + 3] = 255;
    }
  }
  const render = async (time, settings = {}) => {
    fx.resetParams(0);
    for (const [name, value] of Object.entries(settings))
      check(fx.setParam(0, name, value), 'Missing control ' + name);
    fx.render(null, time, Math.round(time * 30));
    return (await fx.readPixels()).pixels;
  };
  try {
    await fx.setSourceSize(w, h);
    const results = [];
    for (const [name, control, motion] of [
      ['vdp2-affine', 'warp', null],
      ['vdp2-chrome', 'metal', 'spin'],
      ['vdp2-gouraud', 'shadow', 'spin'],
      ['vdp2-water', 'caustics', 'speed'],
    ]) {
      const preset = effects.find(e => e.name === name && e.category === 'retro-cg');
      check(preset, 'Missing preset ' + name);
      await fx.clearLayers();
      await fx.addLayer(preset.path);
      const layer = fx.getLayerInfo()[0];
      check(!layer.error, layer.error);
      fx.device.queue.writeTexture({ texture: fx.inputTexture }, input, { bytesPerRow: w * 4 }, [w, h]);
      const first = await render(0);
      check(!same(first, input), name + ' inactive');
      check(results.every(prev => !same(first, prev)), name + ' duplicate');
      results.push(first);
      check(same(input, await render(0, { amount: 0 })), name + ' bypass');
      check(!same(first, await render(0, { [control]: 0 })), name + ' control ' + control);
      check(same(first, await render(1)) === !motion, name + ' animation');
      if (motion) check(same(first, await render(1, { [motion]: 0 })), name + ' freeze');
      check(same(first, await render(0)), name + ' seek');

      // Integer upscale of a small active raster. Catch filtered sampling,
      // mismatched grid sizes and accidental reads from the unused border.
      const low = await render(0, { columns: 128, rows: 96, levels: 4 });
      let last = 0;
      for (let i = 0; i < low.length; i++) {
        const x = (i >> 2) % w, y = Math.floor(i / (w * 4));
        const corner = i - 4 * (x % 4 + w * (y % 4));
        check(low[i] === low[corner] && low[i] % 85 === 0, name + ' raster or palette');
        if (x >= w - 4 && y >= h - 4 && i % 4 !== 3) last += low[i];
      }
      check(last > 0, name + ' missing bottom right');
    }
    return 'Retro CG presets passed';
  } finally {
    fx.destroy();
  }
})
