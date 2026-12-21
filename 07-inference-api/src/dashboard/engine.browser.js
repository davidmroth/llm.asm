// Playwright: run on /dashboard with --mock. The two GPU models deliberately match.
async (page) => {
  const snapshot = await page.evaluate(async () => (await fetch('/dashboard/data')).json());
  if (snapshot.model !== 'mock') throw new Error('Requires --mock');
  const timeout = 3000;
  const header = page.getByRole('banner').or(page.locator('main > header'));
  const visible = locator => locator.waitFor({state: 'visible', timeout});
  const endpoint = '**/dashboard/data?*';
  const respond = route => route.fulfill({json: snapshot});
  const viewport = page.viewportSize();
  const revealEngine = async () => {
    const menu = header.getByRole('button', {name: 'Menu'});
    if (await menu.isVisible()) await menu.click({timeout});
  };
  const sha256 = 'b'.repeat(64);
  const commit = 'a'.repeat(40);
  const gpu = (index, load) => ({
    ...snapshot.view.gpu, title: 'NVIDIA GeForce RTX 3090', badge: `GPU ${index}`,
    primary_display: `${load}%`, primary_pct: load, empty_note: null,
    metrics: [{icon: 'memory', label: 'VRAM used', display: '97.5%', pct: 97.5, tone: 'critical'}]
  });

  await page.route(endpoint, respond);
  try {
    snapshot.model = 'qwen3.8-flash-next';
    snapshot.view.context_label = '512k ctx';
    snapshot.engine = {sha256, release: {commit, deployed_at_s: Date.UTC(2026, 11, 21) / 1000}};
    snapshot.view.gpus = [gpu(0, 21), gpu(1, 29)];
    await page.reload();
    await revealEngine();
    await visible(header.getByText(commit.slice(0, 12), {exact: true}));
    await visible(header.getByText('· 2026-12-21 UTC', {exact: true}));
    for (const [index, percentage] of [[0, '21%'], [1, '29%']]) {
      const card = page.getByRole('article').filter({has: page.getByText(`GPU ${index}`, {exact: true})});
      await visible(card.getByText(percentage, {exact: true}));
    }
    for (const width of [1440, 1024, 390, 320]) {
      await page.setViewportSize({width, height: 900});
      if (width <= 390) {
        const menu = header.getByRole('button', {name: 'Menu'});
        const box = await menu.boundingBox();
        const brand = await header.getByText('llm.asm').boundingBox();
        if (box.y > brand.y || box.x + box.width < width - 40) {
          throw new Error(`Menu must stay on the top right at ${width}px`);
        }
        if (await header.locator('time').isVisible()) throw new Error('Release date crowds the phone header');
      }
      if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)) {
        throw new Error(`Dashboard overflows at ${width}px`);
      }
    }

    snapshot.engine = {sha256, release: null};
    snapshot.view.gpus = [];
    await page.reload();
    await revealEngine();
    await visible(header.getByText(sha256.slice(0, 12), {exact: true}));
    await visible(page.getByText('Offline', {exact: true}));
    if (await header.locator('time').count()) throw new Error('Unexpected deployment date');
    if (await page.getByText('GPU 1', {exact: true}).count()) throw new Error('Stale GPU data');
    return 'Commit, UTC date, per-device utilization, fallback and responsive layout passed';
  } finally {
    await page.unroute(endpoint, respond);
    if (viewport) await page.setViewportSize(viewport);
    await page.reload();
  }
}
