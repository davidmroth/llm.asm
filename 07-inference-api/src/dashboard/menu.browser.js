// Playwright: run on the mock server's /dashboard.
async (page) => {
  const timeout = 3000;
  const visible = locator => locator.waitFor({state: 'visible', timeout});
  const hidden = locator => locator.waitFor({state: 'hidden', timeout});
  const requireState = (condition, message) => { if (!condition) throw new Error(message); };
  const origin = await page.evaluate(() => location.origin);
  const fits = async () => requireState(
    await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
    `Page overflows at ${page.viewportSize().width}px`
  );
  const snapshot = await page.evaluate(async () => (await fetch('/dashboard/data')).json());
  requireState(snapshot.model === 'mock', 'Requires --mock');
  const initial = page.viewportSize();
  try {
    await page.setViewportSize({width: 390, height: 844});
    await page.goto(`${origin}/dashboard`);
    const menu = page.getByRole('button', {name: 'Menu'});
    const pages = page.getByRole('navigation', {name: 'Pages'});
    const health = pages.getByRole('link', {name: 'Inference health'});
    const requests = pages.getByRole('link', {name: 'Recent requests'});
    const model = pages.getByRole('link', {name: 'Inside the model'});
    const metrics = pages.getByRole('link', {name: 'Raw metrics'});
    await visible(menu);
    requireState(await menu.getAttribute('aria-expanded') === 'false', 'Menu should start collapsed');
    requireState(!(await model.isVisible()), 'Page links show before the menu opens');
    await menu.click({timeout});
    requireState(await menu.getAttribute('aria-expanded') === 'true', 'Menu should announce its open state');
    for (const link of [health, requests, model, metrics]) {
      await visible(link);
      const box = await link.boundingBox();
      requireState(box.height >= 44 && box.x >= 0 && box.x + box.width <= 390, 'Menu row is clipped or too short');
    }
    requireState(await health.getAttribute('aria-current') === 'page', 'Health is not the current page');
    await page.keyboard.press('Tab');
    requireState(await health.evaluate(link => link === document.activeElement), 'First link is not reachable by Tab');
    await page.keyboard.press('Escape');
    await hidden(health);
    requireState(await menu.evaluate(button => button === document.activeElement), 'Escape lost menu focus');
    await menu.click({timeout});
    await page.getByText('llm.asm', {exact: true}).click({timeout});
    await hidden(model);
    await menu.click({timeout});
    await requests.click({timeout});
    await page.waitForURL(`${origin}/dashboard/requests`, {timeout});
    await menu.click({timeout});
    requireState(await requests.getAttribute('aria-current') === 'page', 'Requests is not the current page');
    await model.click({timeout});
    await page.waitForURL(`${origin}/dashboard/model`, {timeout});
    await menu.click({timeout});
    requireState(await model.getAttribute('aria-current') === 'page', 'Model is not the current page');
    await fits();

    await page.setViewportSize({width: 1280, height: 900});
    await hidden(menu);
    await visible(model);
    await visible(requests);
    await fits();
    await page.setViewportSize({width: 320, height: 640});
    await visible(menu);
    await hidden(pages);
    await fits();
    return 'Phone menu opens, marks the current page, closes, and becomes links on a wide screen';
  } finally {
    if (initial) await page.setViewportSize(initial);
  }
}
