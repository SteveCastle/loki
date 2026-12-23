// Run with Playwright on an open Studio page. Use a separate, offscreen
// chain so the current project and its effect stack are left untouched.
async (page) => page.evaluate(async () => {
  const { SlangFx, loadToolchain } = await import('./engine/index.js');
  const { effects } = await (await fetch('effects.json')).json();
  const fx = await SlangFx.create({
    toolchain: await loadToolchain(),
    readFile: async (path) => (await fetch(path)).text(),
  });
  const check = (ok, message) => { if (!ok) throw new Error(message); };
  const same = (a, b) => a.every((v, i) => v === b[i]);
  const draw = async (params = {}, time = 0) => {
    fx.resetParams(0);
    for (const [name, value] of Object.entries(params))
      check(fx.setParam(0, name, value), `Missing parameter ${name}`);
    fx.render(null, time, Math.round(time * 30));
    return (await fx.readPixels()).pixels;
  };

  try {
    // Deliberately leave partial JPEG blocks on both edges.
    const w = 97, h = 59;
    await fx.setSourceSize(w, h);
    const input = new Uint8Array(w * h * 4);
    for (let i = 0; i < input.length; i++)
      input[i] = i % 4 === 3 ? 255 : (i * 71 + Math.floor(i / w)) % 256;
    fx.device.queue.writeTexture({ texture: fx.inputTexture }, input, { bytesPerRow: w * 4 }, [w, h]);

    for (const name of ['bit-slip', 'block-shift', 'composite-crawl', 'jpeg-crush']) {
      await fx.clearLayers();
      const entry = effects.find((e) => e.name === name && e.category === 'glitch');
      check(entry, `Missing preset ${name}`);
      await fx.addLayer(entry.path);
      const layer = fx.getLayerInfo()[0];
      check(!layer.error, layer.error);
      check(same(await draw({ amount: 0 }), input), `${name} bypass`);
      const first = await draw();
      check(!same(first, input), `${name} has no effect`);
      check(same(first, await draw({ rate: 0 }, 2)), `${name} zero rate`);

      if (name === 'bit-slip') {
        const out = await draw({ density: 1, duration: 1, drift: 0, lane_fault: 0, slip_bits: 8 });
        for (let i = 0; i < input.length; i += 4) {
          const next = (i / 4) % w === w - 1 ? i : i + 4;
          check(out[i] === input[i + 1] && out[i + 1] === input[i + 2] && out[i + 2] === input[next],
            `Incorrect RGB byte alignment at pixel ${i / 4}`);
        }
      } else if (name === 'jpeg-crush') {
        const out = await draw({ quality: 100, pixel_size: 1, subsample: 0 });
        check(out.every((v, i) => Math.abs(v - input[i]) <= 5), 'DCT round trip');
        check(!same(first, await draw({ damage: 1, restart: 1 })), 'DC corruption');
      } else if (name === 'block-shift') {
        check(same(await draw({ density: 0 }), input), 'Empty block mask');
        check(!same(first, await draw({ columns: 8, shift_y: 5 })), 'Tile displacement');
      } else {
        check(!same(first, await draw({ comb: 1, dot_leak: 0 })), 'Composite separation');
      }
    }
    return 'Glitch presets passed';
  } finally {
    fx.destroy();
  }
})
