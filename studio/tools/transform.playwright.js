// Run on a fresh Studio demo in an isolated browser context. These edits
// exercise real preview clicks, pointer capture and timeline undo.
async (page) => {
  const check = (ok, message) => { if (!ok) throw new Error(message); };
  const near = (a, b) => check(Math.abs(a - b) < 2, `Expected ${b}px, got ${a}px`);
  const settle = () => page.evaluate(() => new Promise(resolve =>
    requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
  const box = async () => {
    await settle();
    const r = await page.locator('#gizmo').boundingBox();
    check(r, 'No transform handles');
    return { ...r, cx: r.x + r.width / 2, cy: r.y + r.height / 2 };
  };
  const drag = async (x, y, dx, dy) => {
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x + dx, y + dy, { steps: 6 });
    await page.mouse.up();
  };
  const add = async (label) => {
    await page.locator('.tl-add-layer').click();
    await page.locator('.ctx-item').filter({ hasText: label }).click();
  };
  check(await page.evaluate(() => window.comp()._demo), 'Use an isolated demo project');
  const welcome = page.locator('#demo-keep');
  if (await welcome.isVisible()) await welcome.click();
  const background = await page.evaluate(() => {
    const id = window.comp().tracks.at(-1).clips[0].id;
    window.studio.timeline.snap = false;
    window.studio.timeline.selectClip(id);
    return id;
  });
  const frame = await box();
  await add('Shape layer');
  await page.locator('.shape-item').filter({ hasText: /^Rectangle$/ }).click();
  await drag(frame.x + frame.width * 0.08, frame.y + frame.height * 0.12, 105, 66);
  near((await box()).width, 105);
  for (const kind of ['shape', 'title']) {
    if (kind === 'title') {
      await add('Text / title layer');
      await page.locator('.overlay-text').waitFor();
      await page.waitForFunction(() => window.fx.layers.some(l => l.label === 'title' && l.runtime));
    }
    const id = await page.evaluate(() => window.studio.timeline.selectedClip.id);
    const start = await box();
    // The full-frame background's handle box must not steal this drag.
    await page.evaluate(id => window.studio.timeline.selectClip(id), background);
    await settle();
    await drag(start.cx, start.cy, 37, 21);
    check(await page.evaluate(id => window.studio.timeline.selectedClip.id === id, id), kind);
    const moved = await box();
    near(moved.x, start.x + 37);
    near(moved.y, start.y + 21);
    await drag(moved.x + moved.width - 1, moved.y + moved.height - 1, 31, 18);
    const resized = await box();
    near(resized.x, moved.x);
    near(resized.y, moved.y);
    near(resized.width, moved.width + 31);
    near(resized.height, moved.height + 18);
    await page.keyboard.press('ControlOrMeta+z');
    near((await box()).width, moved.width);
    await page.keyboard.press('ControlOrMeta+Shift+z');
    near((await box()).width, resized.width);
    await drag(resized.x + resized.width - 1, resized.cy, 19, 0);
    const wider = await box();
    near(wider.width, resized.width + 19);
    near(wider.height, resized.height);
  }
  return 'Shape and title transforms passed';
}
