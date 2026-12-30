// Browser checks for dashboard loading. Self-contained: serves ../public with fixture data.
// Run with: node tests/browser_loading.js
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const {chromium} = require('playwright');

const PUBLIC = path.join(__dirname, '..', 'public');
const TYPES = {'.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.svg': 'image/svg+xml'};
const OK = {code: 'ok', icon: 'ok', tone: 'healthy', label: 'OK'};

function row(id, conversation) {
  return {
    id, conversation_id: conversation, outcome: OK, is_cache_hit: true, has_tools: false, is_issue: false,
    reuse_pct: 50, reuse_display: '50.0%', reuse_tone: 'active', context_pct: 10, context_display: '10.0%',
    context_kind: 'of ctx', first_token_display: '1.00 s', first_token_ms: 1000, prefill_tps: 100, decode_tps: 30,
    generated: 100, first_token_delta: null, queue_pct: 0, prefill_pct: 40, decode_pct: 60, has_timing: true,
    split_label: '40% prefill · 60% gen', gen_display: '80%', gen_sub: '30 tok/s', gen_delta: null, calls: 0,
    output_tokens_display: '100 tok', raw: {tokens: 't', timings: 't', throughput: 't'},
    reasoning: null, queued_at_s: 1700000000
  };
}

function group(params) {
  const count = 30;
  const limit = params.getAll('expand').includes('alpha') ? Number(params.get('members') || 25) : 0;
  return {
    kind: 'group', conversation_id: 'alpha', latest_id: 30, count, issues: 0, outcome: OK,
    summary: {reuse_pct: 50, context_pct: 10, context_kind: 'of ctx', first_token_ms: 1000, prefill_tps: 100,
      decode_tps: 30, queue_pct: 0, prefill_pct: 40, decode_pct: 60, generated: 3000, has_timing: true},
    members: Array.from({length: Math.min(limit, count)}, (_, i) => row(30 - i, 'alpha'))
  };
}

const CARD = {icon: 'cpu', title: 'Card', badge: null, tone: 'healthy', primary_pct: 50, primary_display: '50%',
  primary_label: 'label', primary_raw: 'raw', segments: null, metrics: [], empty_note: null};

function snapshot(params) {
  const view = {banner: {icon: 'ok', tone: 'healthy', label: 'Ready'}, context_label: '512k ctx',
    filter_counts: {all: 31, hits: 31, cold: 0, tools: 0, issues: 0}};
  if (params.get('scope') === 'health') {
    Object.assign(view, {trends: [], gpu: CARD, gpus: [], queue: CARD, cache: CARD, service: CARD});
  } else {
    const filter = params.get('filter');
    const page = Number(params.get('page'));
    const groups = filter !== 'all' ? [] : page === 1 ? [group(params)] : [{kind: 'single', request: row(99, null)}];
    Object.assign(view, {filter, page, pages: 2, page_size: 12, group_count: 13, pending_id: null, groups});
  }
  return {model: 'fixture', engine: null, anchors: null, view};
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

/** Controls how the page's data requests are answered. */
async function controlData(page) {
  const control = {fail: false, held: null, queries: []};
  control.hold = () => { control.held = []; };
  control.release = () => { const held = control.held; control.held = null; held.forEach(go => go()); };
  await page.route('**/dashboard/data?*', async route => {
    const params = new URL(route.request().url()).searchParams;
    control.queries.push(params);
    if (control.held) await new Promise(go => control.held.push(go));
    if (control.fail) return route.fulfill({status: 502, body: 'down'});
    return route.fulfill({json: snapshot(params)});
  });
  return control;
}

const loader = page => page.locator('#page-loader');
const groupRow = page => page.getByRole('row', {name: /alpha, 30 requests/});

const cases = {
  async 'covers the whole screen with a spinner until data arrives'({page, data, origin}) {
    data.hold();
    await page.goto(`${origin}/dashboard/requests`);
    await loader(page).getByText('Loading requests…').waitFor();
    const box = await loader(page).boundingBox();
    assert.deepEqual(box, {x: 0, y: 0, ...page.viewportSize()});
    const animation = await loader(page).locator('.spinner').evaluate(n => getComputedStyle(n).animationName);
    assert.equal(animation, 'spin');
    data.release();
    await groupRow(page).waitFor();
    assert.equal(await loader(page).isHidden(), true);
  },

  async 'explains a failed first load and recovers on retry'({page, data, origin}) {
    data.fail = true;
    await page.goto(`${origin}/dashboard/requests`);
    await page.getByText('Could not load requests').waitFor();
    await page.getByText(/inference service is not responding/).waitFor();
    data.fail = false;
    await loader(page).getByRole('button', {name: 'Try again'}).click();
    await groupRow(page).waitFor();
    assert.equal(await loader(page).isHidden(), true);
  },

  async 'refreshes in the background without the spinner'({page, data, origin}) {
    await page.goto(`${origin}/dashboard/requests`);
    await groupRow(page).waitFor();
    data.hold();
    await page.waitForRequest('**/dashboard/data?*', {timeout: 5000});
    assert.equal(await loader(page).isHidden(), true);
    data.fail = true;
    data.release();
    await page.getByRole('alert').filter({hasText: 'Showing data from'}).waitFor();
    assert.equal(await groupRow(page).isVisible(), true);
    data.fail = false;
    await page.getByRole('alert').waitFor({state: 'hidden', timeout: 6000});
  },

  async 'shows the spinner while changing pages'({page, data, origin}) {
    await page.goto(`${origin}/dashboard/requests`);
    await groupRow(page).waitFor();
    data.hold();
    await page.getByRole('button', {name: 'Next'}).click();
    await loader(page).waitFor();
    data.release();
    await page.getByText('#99').waitFor();
    assert.equal(await loader(page).isHidden(), true);
  },

  async 'keeps the current page when a page change fails'({page, data, origin}) {
    await page.goto(`${origin}/dashboard/requests`);
    await groupRow(page).waitFor();
    data.fail = true;
    await page.getByRole('button', {name: 'Next'}).click();
    const notice = page.getByRole('alert');
    await notice.getByText(/Could not load requests/).waitFor();
    assert.equal(await groupRow(page).isVisible(), true);
    data.fail = false;
    await notice.getByRole('button', {name: 'Try again'}).click();
    await page.getByText('#99').waitFor();
  },

  async 'shows the empty state for a filter with no matches'({page, origin}) {
    await page.goto(`${origin}/dashboard/requests`);
    await page.getByRole('combobox', {name: 'Filter requests'}).selectOption('cold');
    await page.getByText('No requests match "Cold"').waitFor();
    await page.getByRole('button', {name: 'Show all'}).click();
    await groupRow(page).waitFor();
  },

  async 'loads group members only when the group is opened'({page, data, origin}) {
    await page.goto(`${origin}/dashboard/requests`);
    await groupRow(page).waitFor();
    assert.equal(data.queries[0].has('expand'), false);
    data.hold();
    await groupRow(page).click();
    await page.locator('#rows').getByRole('status').waitFor();
    data.release();
    await page.getByText('25 of 30 shown').waitFor();
    await page.getByRole('button', {name: 'Show 5 more'}).click();
    await page.getByText('#1', {exact: true}).waitFor();
    assert.equal(await page.locator('.group-member').count(), 30);
    await groupRow(page).click();
    assert.equal(await page.locator('.group-member').count(), 0);
  },

  async 'stops refreshing while paused'({page, data, origin}) {
    await page.goto(`${origin}/dashboard/requests`);
    await groupRow(page).waitFor();
    await page.getByRole('button', {name: 'Pause'}).click();
    const before = data.queries.length;
    await page.waitForTimeout(2500);
    assert.equal(data.queries.length, before);
    await page.getByRole('button', {name: 'Resume'}).click();
    await page.locator('#status').getByText('Ready').waitFor();
  },

  async 'loads the health page with its own data'({page, data, origin}) {
    data.hold();
    await page.goto(`${origin}/dashboard`);
    await loader(page).getByText('Loading dashboard…').waitFor();
    data.release();
    await page.locator('#summaries article').first().waitFor();
    assert.equal(data.queries[0].get('scope'), 'health');
    assert.equal(await loader(page).isHidden(), true);
  }
};

(async () => {
  const server = await startServer();
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  let failed = 0;
  for (const [name, run] of Object.entries(cases)) {
    const page = await browser.newPage({viewport: {width: 412, height: 860}});
    page.setDefaultTimeout(5000);
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    try {
      await run({page, data: await controlData(page), origin});
      assert.deepEqual(errors, []);
      console.log(`PASS ${name}`);
    } catch (error) {
      failed += 1;
      console.log(`FAIL ${name}\n${error.message}`);
    }
    await page.close();
  }
  await browser.close();
  server.close();
  process.exit(failed ? 1 : 0);
})();
