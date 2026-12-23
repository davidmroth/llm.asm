// Playwright: run with a page on the mock server. Request rows live on /dashboard/requests.
async (page) => {
  const snapshot = await page.evaluate(async () => {
    const getSnapshot = async () => (await fetch('/dashboard/data')).json();
    if ((await getSnapshot()).model !== 'mock') throw new Error('Requires --mock');
    const response = await fetch('/v1/completions', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model: 'mock', prompt: 'test', max_tokens: 2})
    });
    if (!response.ok) throw new Error(`Mock request failed: ${response.status}`);
    const completion = await response.json();
    const snapshot = await getSnapshot();
    if (snapshot.history.at(-1)?.queued_at_s !== completion.created) {
      throw new Error('Dashboard and completion must share the same queue time');
    }
    return snapshot;
  });

  const request = snapshot.view.requests[0];
  const queuedAt = '2026-12-21T02:03:04.000Z';
  snapshot.view.requests = [{...request, id: 2}, {...request, id: 1}];
  snapshot.history = [{id: 1}, {id: 2, queued_at_s: Date.parse(queuedAt) / 1000}];
  const endpoint = '**/dashboard/data?*';
  const respond = route => route.fulfill({json: snapshot});
  await page.route(endpoint, respond);
  try {
    await page.goto(new URL('/dashboard/requests', page.url()).href);
    const latest = page.getByRole('row').filter({hasText: '#2'});
    const legacy = page.getByRole('row').filter({hasText: '#1'});
    await latest.waitFor({timeout: 3000});
    const time = page.locator('time');
    if (await time.count()) throw new Error('Collapsed rows must hide timestamps');
    await latest.click();
    await time.waitFor({timeout: 3000});
    const expected = await page.evaluate(iso => new Date(iso).toLocaleString(undefined, {
      dateStyle: 'medium', timeStyle: 'long'
    }), queuedAt);
    if (await time.getAttribute('datetime') !== queuedAt || await time.innerText() !== expected) {
      throw new Error(`Expected local queue time: ${expected}`);
    }
    await latest.press('Enter');
    await time.waitFor({state: 'detached', timeout: 3000});
    await legacy.click();
    await page.getByText('Not recorded', {exact: false}).waitFor({timeout: 3000});
    if (await time.count()) throw new Error('Old records must not invent a timestamp');
    return {localTime: expected, legacy: 'Not recorded'};
  } finally {
    await page.unroute(endpoint, respond);
    await page.reload();
  }
}
