// Playwright: run with a page on the mock server. Request rows live on /dashboard/requests.
async (page) => {
  const context = await page.context().browser().newContext({
    viewport: {width: 375, height: 812}, hasTouch: true, isMobile: true
  });
  try {
    const mobile = await context.newPage();
    mobile.setDefaultTimeout(3000);
    const requestsUrl = new URL('/dashboard/requests', page.url()).href;
    await mobile.goto(requestsUrl);
    const id = '12345678-1234-4321-8123-00000000abcd';
    await mobile.evaluate(async conversation_id => {
      const snapshot = await (await fetch('/dashboard/data')).json();
      if (snapshot.model !== 'mock') throw new Error('Requires --mock');
      const response = await fetch('/v1/completions', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({model: 'mock', prompt: 'test', max_tokens: 2, conversation_id})
      });
      if (!response.ok) throw new Error(`Mock request failed: ${response.status}`);
      await response.json();
    }, id);
    await mobile.reload();
    const row = mobile.getByRole('row').filter({hasText: '12345678…abcd'}).first();
    await row.waitFor();
    await mobile.getByRole('button', {name: 'Pause'}).click();
    const link = mobile.getByRole('link', {name: 'Open conversation'});
    if (await row.getByRole('link').count() || await link.count()) {
      throw new Error('Collapsed UUID must not be a link');
    }

    await row.getByText('12345678…abcd', {exact: true}).tap();
    await link.waitFor();
    if (context.pages().length !== 1 || mobile.url() !== requestsUrl) {
      throw new Error('Tapping the UUID must only expand the request');
    }
    if (await link.getAttribute('href') !== `https://mobilecode.efficientitpros.com/?c=${id}`
        || await link.getAttribute('target') !== '_blank') {
      throw new Error('Expanded link must open the full conversation ID in a new tab');
    }
    const box = await link.boundingBox();
    if (box.x < 0 || box.x + box.width > 375 || box.height < 44) {
      throw new Error('The conversation link must fit on mobile with a 44px touch target');
    }
    await row.press('Enter');
    await link.waitFor({state: 'detached'});

    await context.grantPermissions(['clipboard-read', 'clipboard-write']);
    await row.getByRole('button', {name: 'Copy'}).tap();
    if (await mobile.evaluate(() => navigator.clipboard.readText()) !== id
        || await row.getAttribute('aria-expanded') !== 'false') {
      throw new Error('Copy must copy the full ID without expanding the row');
    }
    return 'UUID tap, expanded link, keyboard collapse and copy passed';
  } finally {
    await context.close();
  }
}
