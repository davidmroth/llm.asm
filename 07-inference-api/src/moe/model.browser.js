// Run with Playwright on the --mock dashboard. No production data is needed.
async page => {
  const endpoint = '**/dashboard/model/data';
  const timeout = 3000;
  const visible = locator => locator.waitFor({state: 'visible', timeout});
  const text = (root, name) => root.getByText(name, {exact: true});
  const requireState = (condition, message) => { if (!condition) throw new Error(message); };
  const card = (...ms) => ({
    stages: ms.map(value => value * 1000000),
    picks: 1000, cached_picks: 800, uploads: 20, bytes: 81920, faults: 2
  });
  const report = {
    request: 42, total_ns: 100000000, largest: 2,
    combined: card(7, 10, 45, 22, 16),
    reading: [card(4, 4, 20, 3, 2), card(3, 4, 22, 3, 2)],
    writing: [card(0, 1, 2, 8, 8), card(0, 1, 1, 8, 4)],
    heat: {
      conversation: true, replies: 3, catalog: 24576, distinct: 7910, picks: 12000,
      groups: [
        {percent: 10, specialists: 2458, picks: 6000},
        {percent: 25, specialists: 6144, picks: 9600},
        {percent: 50, specialists: 12288, picks: 12000}
      ]
    }
  };
  const initial = page.viewportSize();
  const origin = await page.evaluate(() => location.origin);
  const model = await page.evaluate(async () => (await (await fetch('/dashboard/data')).json()).model);
  requireState(model === 'mock', 'Requires --mock');
  let failure = false;
  const respond = route => route.fulfill(failure ? {status: 503} : {json: report});
  try {
    await page.goto(`${origin}/dashboard`);
    const modelLink = page.getByRole('link', {name: 'Inside the model'});
    if (!(await modelLink.isVisible())) {
      await page.getByRole('button', {name: 'Menu'}).click({timeout});
    }
    await modelLink.click({timeout});
    await page.waitForURL(`${origin}/dashboard/model`, {timeout});
    await visible(page.getByRole('heading', {name: 'Waiting for a measured reply'}));
    requireState(await page.getByRole('article').count() === 0, 'Empty view shows GPU values');
    await page.route(endpoint, respond);
    const refresh = page.getByRole('button', {name: 'Refresh'});
    await refresh.click({timeout});
    const overview = page.getByRole('region', {name: 'Latest reply'});
    await visible(overview.getByRole('heading', {name: 'Copy to GPU'}));
    requireState(await overview.locator('strong').innerText() === '45.0%', 'Wrong largest share');
    const cards = [0, 1].map(index => page.getByRole('article', {name: `GPU ${index}`}));
    for (const column of cards) {
      await visible(column.getByRole('heading', {name: 'Prompt reading'}));
      await visible(column.getByRole('heading', {name: 'Reply writing'}));
    }
    await page.getByRole('checkbox', {name: 'Show milliseconds'}).check({timeout});
    await visible(text(cards[0], '20 ms'));
    await visible(text(cards[1], '22 ms'));
    await text(page, 'View counts').click({timeout});
    await visible(text(page, '6,144 specialists handled 9,600 picks'));
    for (const width of [1280, 390, 320]) {
      await page.setViewportSize({width, height: 900});
      const [left, right] = await Promise.all(cards.map(column => column.boundingBox()));
      requireState(width > 800 ? right.x >= left.x + left.width : right.y >= left.y + left.height,
        `Incorrect card layout at ${width}px`);
      requireState(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        `Overflow at ${width}px`);
    }
    failure = true;
    await refresh.click({timeout});
    await visible(text(page, 'Update failed · showing reply #42'));
    await visible(text(cards[1], '22 ms'));
    return 'Navigation, empty state, largest share, two phases per GPU, units, counts, three viewports and refresh failure passed';
  } finally {
    await page.unroute(endpoint, respond);
    if (initial) await page.setViewportSize(initial);
  }
}
