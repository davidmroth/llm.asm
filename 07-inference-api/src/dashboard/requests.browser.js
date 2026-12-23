// Playwright: run on the mock server's /dashboard.
async (page) => {
  const timeout = 3000;
  const visible = locator => locator.waitFor({state: 'visible', timeout});
  const requireState = (condition, message) => { if (!condition) throw new Error(message); };
  const origin = await page.evaluate(() => location.origin);
  const fits = async width => {
    await page.setViewportSize({width, height: 900});
    requireState(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
      `Page overflows at ${width}px`
    );
  };
  const snapshot = await page.evaluate(async () => (await fetch('/dashboard/data')).json());
  requireState(snapshot.model === 'mock', 'Requires --mock');
  const follow = async name => {
    const link = page.getByRole('link', {name});
    if (!(await link.isVisible())) {
      await page.getByRole('button', {name: 'Menu'}).click({timeout});
      await visible(link);
    }
    await link.click({timeout});
  };
  const initial = page.viewportSize();
  try {
    await page.goto(`${origin}/dashboard`);
    await visible(page.getByRole('heading', {name: 'Inference health'}));
    requireState(await page.getByRole('table').count() === 0, 'Health page still shows the request table');
    await follow('Recent requests');
    await page.waitForURL(`${origin}/dashboard/requests`, {timeout});
    await visible(page.getByRole('heading', {name: 'Recent requests', level: 1}));
    await visible(page.getByRole('table'));
    requireState(
      await page.getByRole('heading', {name: 'Inference health'}).count() === 0,
      'Health heading is still on the request page'
    );
    requireState(
      await page.getByRole('region', {name: 'Key performance trends'}).count() === 0,
      'Health cards are still on the request page'
    );
    for (const width of [1280, 390, 320]) await fits(width);
    await visible(page.getByRole('combobox', {name: 'Filter requests'}));
    await visible(page.getByRole('button', {name: 'Next', exact: true}));
    await follow('Inference health');
    await page.waitForURL(`${origin}/dashboard`, {timeout});
    requireState(await page.getByRole('table').count() === 0, 'The table came back with the health page');
    for (const width of [1280, 390]) await fits(width);
    return 'Health page links to the request list, the list has the table, and both fit';
  } finally {
    if (initial) await page.setViewportSize(initial);
  }
}
