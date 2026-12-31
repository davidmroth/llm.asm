const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const {chromium} = require('playwright');

const PUBLIC = path.join(__dirname, '..', 'public');
const TYPES = {'.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.svg': 'image/svg+xml'};
const OK = {code: 'ok', icon: 'ok', tone: 'healthy', label: 'OK'};

function row(id) {
  return {
    id, conversation_id: 'alpha', outcome: OK, is_cache_hit: true, has_tools: false, is_issue: false,
    reuse_pct: 99.4, reuse_display: '99.4%', reuse_tone: 'healthy', context_pct: 11.6, context_display: '11.6%',
    context_kind: 'of ctx', first_token_display: '1.55 s', first_token_ms: 1550, prefill_tps: 224, decode_tps: 44,
    generated: 266, first_token_delta: null, queue_pct: 0, prefill_pct: 20, decode_pct: 80, has_timing: true,
    split_label: '20% prefill · 80% gen', gen_display: '61%', gen_sub: '44 tok/s', gen_delta: null, calls: 0,
    output_tokens_display: '266 tok', raw: {tokens: 't', timings: 't', throughput: 't'},
    reasoning: null, queued_at_s: 1700000000
  };
}

function snapshot(params) {
  const expand = params.getAll('expand').includes('alpha');
  return {
    model: 'fixture', engine: null, anchors: null,
    view: {
      banner: {icon: 'ok', tone: 'healthy', label: 'Ready'}, context_label: '512k ctx',
      filter_counts: {all: 439, hits: 400, cold: 39, tools: 400, issues: 67},
      filter: 'all', page: 1, pages: 1, page_size: 12, group_count: 1, pending_id: null,
      groups: [{
        kind: 'group', conversation_id: 'alpha', latest_id: 5686, count: 439, issues: 67,
        outcome: {code: 'issue', icon: 'warning', tone: 'warning', label: 'Issues'},
        summary: {
          reuse_pct: 95.7, context_pct: 15.9, context_kind: 'of ctx', first_token_ms: 16690,
          prefill_tps: 215, decode_tps: 37, queue_pct: 0, prefill_pct: 40, decode_pct: 60,
          generated: 1226000, has_timing: true
        },
        members: expand ? [row(5686), row(5685), row(5684)] : []
      }]
    }
  };
}

function startServer() {
  const server = http.createServer((req, res) => {
    const {pathname} = new URL(req.url, 'http://x');
    const file = ['/dashboard', '/dashboard/requests'].includes(pathname)
      ? 'dashboard.html' : pathname.replace(/^\/(dashboard\/)?/, '');
    fs.readFile(path.join(PUBLIC, file), (err, body) => {
      if (err) { res.writeHead(404).end(); return; }
      res.writeHead(200, {'content-type': TYPES[path.extname(file)]}).end(body);
    });
  });
  return new Promise(resolve => server.listen(0, '127.0.0.1', () => resolve(server)));
}

function boxesOverlap(a, b) {
  const width = Math.min(a.right, b.right) - Math.max(a.left, b.left);
  const height = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
  return width > 1 && height > 1;
}

(async () => {
  const server = await startServer();
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  const page = await browser.newPage({viewport: {width: 390, height: 844}});
  await page.route('**/dashboard/data?*', route => {
    const params = new URL(route.request().url()).searchParams;
    return route.fulfill({json: snapshot(params)});
  });
  await page.goto(`${origin}/dashboard/requests`);
  const group = page.getByRole('row', {name: /alpha, 439 requests/});
  await group.waitFor();
  await group.click();
  await page.getByText('#5686').waitFor();

  const idBox = await page.locator('.group-row .id-label').boundingBox();
  assert.ok(idBox && idBox.width >= 40, `conversation id collapsed to ${idBox && idBox.width}px`);

  const metrics = page.locator('.group-row[aria-expanded="true"] td[data-label]');
  assert.equal(await metrics.count(), 6);
  const first = await metrics.nth(0).boundingBox();
  const second = await metrics.nth(1).boundingBox();
  assert.ok(Math.abs(first.y - second.y) < 4, 'expanded metrics should sit on the same row');
  assert.ok(first.height < 48, `metric cell is still ${first.height}px tall`);

  const count = await page.locator('.group-row .group-count').boundingBox();
  const pill = await page.locator('.group-row .pill').boundingBox();
  assert.equal(boxesOverlap(count, pill), false, 'request count overlaps the status pill');
  const glance = await page.locator('.group-member .member-glance').first().boundingBox();
  const memberPill = await page.locator('.group-member .pill').first().boundingBox();
  assert.equal(boxesOverlap(glance, memberPill), false, 'member stats overlap the status pill');

  await page.setViewportSize({width: 1280, height: 900});
  await page.goto(`${origin}/dashboard/requests`);
  await page.getByRole('row', {name: /alpha, 439 requests/}).waitFor();
  const table = await page.locator('#requests-panel table').boundingBox();
  const scroll = await page.locator('#requests-panel .scroll').boundingBox();
  assert.ok(table.width <= scroll.width + 2, `table ${table.width}px wider than ${scroll.width}px`);
  const split = await page.locator('.group-row .split-wrap').boundingBox();
  const gen = await page.locator('.group-row td').nth(6).boundingBox();
  assert.equal(boxesOverlap(split, gen), false, 'time split overlaps generation pace');

  await browser.close();
  server.close();
  console.log('REQUESTS LAYOUT OK');
})().catch(error => {
  console.error(error);
  process.exit(1);
});
