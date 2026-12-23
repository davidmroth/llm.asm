// Run with Playwright on the mock server. Keep the filter result deterministic even with prior history.
async page => {
  const timeout = 3000;
  const initial = page.viewportSize();
  const {origin, snapshot} = await page.evaluate(async () => {
    const read = async () => (await fetch('/dashboard/data')).json();
    if ((await read()).model !== 'mock') throw new Error('Requires --mock');
    const response = await fetch('/v1/completions', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model: 'mock', prompt: 'Test', max_tokens: 2, conversation_id: 'phone-check'})
    });
    if (!response.ok) throw new Error(`Mock request failed: ${response.status}`);
    await response.json();
    return {origin: location.origin, snapshot: await read()};
  });
  const endpoint = '**/dashboard/data?*';
  const respond = async route => {
    const filter = await page.evaluate(url => new URL(url).searchParams.get('filter'), route.request().url());
    const view = {...snapshot.view, filter, page: 1, pages: 1,
      filter_counts: {...snapshot.view.filter_counts, all: 1, issues: 0},
      requests: filter === 'issues' ? [] : snapshot.view.requests.slice(0, 1)};
    await route.fulfill({json: {...snapshot, view}});
  };
  await page.route(endpoint, respond);
  try {
    await page.setViewportSize({width: 320, height: 720});
    await page.goto(`${origin}/dashboard/requests`);
    const row = page.getByRole('row').filter({hasText: 'phone-check'});
    const link = page.getByRole('link', {name: 'Open conversation'});
    await row.click({timeout});
    await link.waitFor({timeout});
    if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)) {
      throw new Error('Expanded request overflows the phone');
    }
    await row.press('Enter', {timeout});
    await link.waitFor({state: 'detached', timeout});
    await page.getByRole('combobox', {name: 'Filter requests'}).selectOption('issues', {timeout});
    await page.getByText('No requests match "Issues"').waitFor({timeout});
    await page.getByRole('button', {name: 'Show all'}).click({timeout});
    await row.waitFor({timeout});
    return 'Phone request expansion, keyboard collapse, empty filter and reset passed';
  } finally {
    await page.unroute(endpoint, respond);
    if (initial) await page.setViewportSize(initial);
  }
}
