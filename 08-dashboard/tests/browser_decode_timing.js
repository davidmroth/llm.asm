// Browser checks for the writing-time section. Self-contained: serves ../public with fixture data.
// Run with: node tests/browser_decode_timing.js
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const {chromium} = require('playwright');

const PUBLIC = path.join(__dirname, '..', 'public');
const TYPES = {'.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.svg': 'image/svg+xml'};

function slices(tokens, entries) {
  const total = entries.reduce((sum, [, , ms]) => sum + ms, 0);
  return entries.map(([id, label, ms]) => ({id, label, ms, share: ms / total, ms_per_token: ms / tokens}));
}

function breakdown(tokens) {
  const groups = slices(tokens, [['gpu_wait', 'Waiting for the GPU', 6000],
    ['experts', 'Managing experts', 3000], ['api', 'Talking to the API', 1000], ['other', 'Other', 0]]);
  const parts = slices(10, [['linear_attention', 'Running-summary attention', 60],
    ['full_attention', 'KV-cache attention', 40]]);
  const cache = {picks: 1000, cached_picks: 800, hit_rate: 0.8, uploads: 200, uploaded_bytes: 2 ** 30,
    faults: 3, disk_wait_ms: 50, staging_ms: 1500, upload_ms: 900, math_ms: 700};
  return {
    summary: {replies: 4, tokens, total_ms: 10000, tokens_per_second: tokens / 10,
      ms_per_token: 10000 / tokens, largest_group: groups[0]},
    groups,
    per_gpu: [0, 1].map(gpu => ({gpu, ms: 5000, share: 0.5, groups})),
    gpu_work: {sampled_tokens: 10, ms_per_token: 10, parts, per_gpu: [0, 1].map(gpu => ({gpu, parts}))},
    experts: {disk_read_bytes: 2 ** 21, disk_read_bytes_per_token: 2048,
      per_gpu: [{gpu: 0, capacity: 3000, cache}, {gpu: 1, capacity: 5000, cache: null}]}
  };
}

function report() {
  const base = breakdown(400);
  const point = (start_s, rate) => ({start_s, end_s: start_s, replies: 2, tokens: 200,
    tokens_per_second: rate, groups: base.groups.slice(0, 3)});
  return {...base, filter: {},
    breakdowns: {
      reply_length: [{label: '100–499 tokens', min_tokens: 100, max_tokens: 500, ...breakdown(400)}],
      chat_length: [{label: '64k+ tokens', min_tokens: 64000, max_tokens: null, ...breakdown(250)}]
    },
    trend: [point(100, 30), point(200, 50)]};
}

const EMPTY = {filter: {}, summary: {replies: 0, tokens: 0, total_ms: 0, tokens_per_second: null,
  ms_per_token: null, largest_group: null}, groups: [], per_gpu: [], gpu_work: null,
  experts: {disk_read_bytes: null, disk_read_bytes_per_token: null, per_gpu: []},
  breakdowns: {reply_length: [], chat_length: []}, trend: []};

function legacyReport() {
  const card = {stages: [1, 1, 1, 1, 16], picks: 10, cached_picks: 5, uploads: 5, bytes: 10, faults: 0};
  return {request: 7, total_ns: 80, largest: 4, combined: {...card, stages: [4, 4, 4, 4, 64]},
    reading: [card, card], writing: [card, card],
    heat: {conversation: false, replies: 1, catalog: 100, distinct: 10, picks: 40, groups: []}};
}

function startServer() {
  const server = http.createServer((req, res) => {
    const {pathname} = new URL(req.url, 'http://x');
    const file = pathname === '/dashboard/model' ? 'model.html' : pathname.replace(/^\/(dashboard\/)?/, '');
    fs.readFile(path.join(PUBLIC, file), (err, body) => {
      if (err) { res.writeHead(404).end(); return; }
      res.writeHead(200, {'content-type': TYPES[path.extname(file)]}).end(body);
    });
  });
  return new Promise(resolve => server.listen(0, '127.0.0.1', () => resolve(server)));
}

async function controlData(page) {
  const control = {fail: false, report: report()};
  await page.route('**/dashboard/model/data', route => route.fulfill({json: legacyReport()}));
  await page.route('**/dashboard/expert-cache/data', route => route.fulfill({json: {persisted: {status: 'missing'}}}));
  await page.route('**/dashboard/decode-timing/data', route =>
    route.fulfill(control.fail ? {status: 502, body: 'down'} : {json: control.report}));
  return control;
}

const section = page => page.getByRole('region', {name: 'Where writing time goes'});
const groups = page => section(page).getByRole('list', {name: 'Share of writing time'});
const refresh = page => page.getByRole('button', {name: 'Refresh'}).click();
const open = (page, name) => section(page).getByText(name).click();

const cases = {
  async 'leads with the largest group and writing speed'({page, origin}) {
    await page.goto(`${origin}/dashboard/model`);
    await section(page).getByRole('heading', {name: 'GPU doing math'}).waitFor();
    await section(page).getByText('40.0 tokens/s', {exact: true}).waitFor();
    await section(page).getByText('25.0 ms per token · 4 replies').waitFor();
    assert.equal(await groups(page).getByRole('listitem').count(), 3);
    await groups(page).getByText('30.0%').waitFor();
    const [fill, track] = await groups(page).locator('.fill').first()
      .evaluate(node => [node.offsetWidth, node.parentElement.offsetWidth]);
    assert.ok(Math.abs(fill / track - 0.6) < 0.01, `bar is ${fill / track}`);
  },

  async 'uses current wording everywhere, even with an older API'({page, data, origin}) {
    const work = slices(10, [['experts', 'Expert math', 60], ['routing', 'Expert selection', 40]]);
    data.report.gpu_work.parts = work;
    data.report.gpu_work.per_gpu.forEach(card => { card.parts = work; });
    await page.goto(`${origin}/dashboard/model`);
    await groups(page).getByText('CPU loading experts').waitFor();
    await section(page).locator('details').evaluateAll(nodes => nodes.forEach(node => { node.open = true; }));
    await section(page).getByText('Largest share: GPU doing math (60.0%).').first().waitFor();
    await section(page).locator('.timing-trend').getByText('GPU doing math').waitFor();
    for (const name of ['GPU 0 groups', 'GPU 1 groups', '100–499 tokens groups', '64k+ tokens groups']) {
      await section(page).getByRole('list', {name}).getByText('CPU loading experts').waitFor();
    }
    for (const name of ['GPU work', 'GPU 0 work']) {
      const list = section(page).getByRole('list', {name, exact: true});
      await list.getByText('Expert math').waitFor();
      await list.getByText('Choosing experts').waitFor();
    }
    assert.equal(await section(page).getByText(/Waiting for the GPU|Managing experts/).count(), 0);
  },

  async 'falls back to the API label for an unknown group'({page, data, origin}) {
    data.report.groups[1] = {...data.report.groups[1], id: 'future', label: 'Future work'};
    await page.goto(`${origin}/dashboard/model`);
    await groups(page).getByText('Future work').waitFor();
  },

  async 'sits above the older summary, which no longer blames card waiting'({page, origin}) {
    await page.goto(`${origin}/dashboard/model`);
    const older = page.getByRole('region', {name: 'Latest reply'});
    await older.getByRole('heading', {name: "Other card's turn"}).waitFor();
    await older.getByText(/Expected: the cards take turns/).waitFor();
    assert.equal(await page.getByText('Card wait').count(), 0);
    const [above, below] = [await section(page).boundingBox(), await older.boundingBox()];
    assert.ok(above.y + above.height <= below.y);
  },

  async 'shows exact times on request'({page, origin}) {
    await page.goto(`${origin}/dashboard/model`);
    await page.getByRole('checkbox', {name: 'Show exact times'}).check();
    await groups(page).getByText('6.0 s · 15.0 ms/token').waitFor();
    await page.getByRole('checkbox', {name: 'Show exact times'}).uncheck();
    await groups(page).getByText('60.0%').waitFor();
  },

  async 'draws the speed trend'({page, origin}) {
    await page.goto(`${origin}/dashboard/model`);
    await section(page).getByText('From 30.0 tokens/s to 50.0 tokens/s').waitFor();
    const points = (await section(page).locator('polyline').getAttribute('points')).split(' ');
    assert.equal(points.length, 2);
    assert.ok(Number(points[1].split(',')[1]) < Number(points[0].split(',')[1]), 'faster speed is drawn higher');
  },

  async 'opens per-GPU figures on request'({page, origin}) {
    await page.goto(`${origin}/dashboard/model`);
    await groups(page).waitFor();
    const gpu = section(page).getByRole('group', {name: 'GPU 0', exact: true});
    assert.equal(await gpu.isVisible(), false);
    await open(page, 'Per GPU and experts');
    await gpu.getByText('3,000').waitFor();
    await gpu.getByText('80.0%').waitFor();
    await gpu.getByText('200 (1.0 GiB)').waitFor();
    await section(page).getByText(/Read 2.0 MiB from disk/).waitFor();
  },

  async 'opens sampled GPU work on request'({page, origin}) {
    await page.goto(`${origin}/dashboard/model`);
    await open(page, 'Closer look at GPU work');
    await section(page).getByText('Sampled 10 tokens, averaging 10.0 ms of GPU work each.').waitFor();
    await section(page).getByRole('list', {name: 'GPU work', exact: true}).getByText('KV-cache attention').waitFor();
  },

  async 'explains missing GPU samples'({page, data, origin}) {
    data.report.gpu_work = null;
    await page.goto(`${origin}/dashboard/model`);
    await open(page, 'Closer look at GPU work');
    await section(page).getByText('No GPU samples were recorded for these replies.').waitFor();
  },

  async 'keeps length breakdowns open across a refresh'({page, data, origin}) {
    await page.goto(`${origin}/dashboard/model`);
    await open(page, 'By reply and chat length');
    await open(page, '64k+ tokens · 25.0 tokens/s · 4 replies');
    const detail = section(page).getByRole('list', {name: '64k+ tokens groups'});
    await detail.waitFor();
    data.report.summary.tokens_per_second = 41;
    await refresh(page);
    await section(page).getByText('41.0 tokens/s', {exact: true}).waitFor();
    assert.equal(await detail.isVisible(), true);
  },

  async 'explains that there is no data yet'({page, data, origin}) {
    data.report = EMPTY;
    await page.goto(`${origin}/dashboard/model`);
    await section(page).getByText(/No writing timings yet/).waitFor();
    assert.equal(await page.getByRole('checkbox', {name: 'Show exact times'}).isVisible(), false);
  },

  async 'reports an unreachable API and recovers'({page, data, origin}) {
    data.fail = true;
    await page.goto(`${origin}/dashboard/model`);
    await section(page).getByRole('alert').getByText(/Could not reach the inference API/).waitFor();
    data.fail = false;
    await refresh(page);
    await groups(page).waitFor();
    assert.equal(await section(page).getByRole('alert').isVisible(), false);
  },

  async 'keeps earlier timings when a refresh fails'({page, data, origin}) {
    await page.goto(`${origin}/dashboard/model`);
    await groups(page).waitFor();
    data.fail = true;
    await refresh(page);
    await section(page).getByRole('alert').getByText(/Showing the last timings/).waitFor();
    assert.equal(await groups(page).isVisible(), true);
  },

  async 'fits narrow screens with every detail open'({page, origin}) {
    await page.goto(`${origin}/dashboard/model`);
    await page.getByRole('checkbox', {name: 'Show exact times'}).check();
    await section(page).locator('details').evaluateAll(nodes => nodes.forEach(node => { node.open = true; }));
    for (const width of [1280, 390, 320]) {
      await page.setViewportSize({width, height: 900});
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      assert.ok(overflow <= 0, `overflows by ${overflow}px at ${width}px`);
    }
  }
};

(async () => {
  const server = await startServer();
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  let failed = 0;
  for (const [name, run] of Object.entries(cases)) {
    const page = await browser.newPage({viewport: {width: 1280, height: 900}});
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
