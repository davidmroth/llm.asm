// Playwright: run with a page on the mock server. Request rows live on /dashboard/requests.
async (page) => {
  const timeout = 3000;
  const snapshot = await page.evaluate(async () => {
    const read = async () => (await fetch('/dashboard/data')).json();
    if ((await read()).model !== 'mock') throw new Error('Requires --mock');
    for (const conversation_id of ['group-check', 'group-check', 'solo-check']) {
      const response = await fetch('/v1/completions', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({model: 'mock', prompt: 'test', max_tokens: 2, conversation_id})
      });
      if (!response.ok) throw new Error(`Mock request failed: ${response.status}`);
      await response.json();
    }
    return read();
  });
  if (snapshot.view.group_count < 2) throw new Error('Expected grouped dashboard data');

  await page.goto(new URL('/dashboard/requests', page.url()).href);
  await page.getByRole('button', {name: 'Pause'}).click({timeout});
  const group = page.getByRole('row').filter({hasText: 'group-check'}).filter({hasText: 'requests'});
  await group.waitFor({timeout});
  if (await group.getAttribute('aria-expanded') !== 'false') {
    throw new Error('A shared request id must start collapsed');
  }
  if (await page.locator('tr.group-member').count()) {
    throw new Error('Collapsed groups must hide the individual request rows');
  }
  const solo = page.getByRole('row').filter({hasText: 'solo-check'});
  await solo.waitFor({timeout});
  if (await solo.getAttribute('aria-expanded') !== 'false') {
    throw new Error('A single request keeps the existing collapsed row');
  }

  await group.click({timeout});
  if (await group.getAttribute('aria-expanded') !== 'true') {
    throw new Error('Expanding a group must announce the open state');
  }
  const summary = await group.textContent();
  if (!summary.includes('Avg prefill') || !summary.includes('Avg decode')) {
    throw new Error('Expanded group must show average prefill and decode');
  }
  const members = page.locator('tr.group-member');
  if (await members.count() < 2) throw new Error('Expanded group must list its requests');
  const glance = await members.first().locator('.member-glance').textContent();
  if (!glance.includes('prefill') || !glance.includes('decode') || !glance.includes('reuse')) {
    throw new Error('Each grouped request must show glanceable performance stats');
  }
  await members.first().click({timeout});
  await page.getByRole('link', {name: 'Open conversation'}).waitFor({timeout});
  await group.press('Enter', {timeout});
  if (await page.locator('tr.group-member').count()) {
    throw new Error('Collapsing a group must hide its requests');
  }
  return 'Shared request ids start collapsed and expand to the member requests';
}
