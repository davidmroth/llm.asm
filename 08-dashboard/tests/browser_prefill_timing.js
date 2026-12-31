// Browser checks for the tabs and the reading-time section of "Inside the model".
// Run with: node tests/browser_prefill_timing.js
const assert = require('node:assert/strict');
const {slices, serveOverview, runCases} = require('./model_page');

function breakdown(tokens, replies = 4) {
  const groups = slices(tokens, [['gpu_math', 'GPU doing math', 7000],
    ['move_experts', 'Moving experts', 2500], ['disk', 'Waiting on disk', 500], ['other', 'Other', 0]]);
  const parts = slices(tokens, [['projections', 'Projections', 4000], ['mixing', 'Mixing between layers', 2000]]);
  const cache = {picks: 1000, cached_picks: 800, hit_rate: 0.8, uploaded_bytes: 2 ** 30};
  return {
    summary: {replies, tokens, total_ms: 10000, tokens_per_second: tokens / 10,
      ms_per_token: 10000 / tokens, largest_group: groups[0]},
    groups,
    per_gpu: [{gpu: 0, ms: 6000, share: 0.6, groups}, {gpu: 1, ms: 4000, share: 0.4, groups}],
    gpu_work: {layers: 192, sampled_layers: 64, sample_every: 3, ms: 6000, ms_per_token: 6000 / tokens,
      parts, per_gpu: [0, 1].map(gpu => ({gpu, parts}))},
    experts: {disk_read_bytes: 2 ** 21, disk_read_bytes_per_token: 2048,
      total: {picks: 2000, cached_picks: 1600, hit_rate: 0.8, uploaded_bytes: 2 ** 31},
      per_gpu: [0, 1].map(gpu => ({gpu, cache}))}
  };
}

function report() {
  const base = breakdown(20000);
  const point = (start_s, rate) => ({start_s, end_s: start_s, replies: 2, tokens: 10000,
    tokens_per_second: rate, groups: base.groups.slice(0, 3)});
  return {...base, filter: {},
    breakdowns: {new_tokens: [
      {label: '500–1,999 tokens', min_tokens: 500, max_tokens: 2000, ...breakdown(4000, 3)},
      {label: '8k–32k tokens', min_tokens: 8000, max_tokens: 32000, ...breakdown(16000, 1)}]},
    trend: [point(100, 1500), point(200, 2500)]};
}

const EMPTY = {filter: {}, summary: {replies: 0, tokens: 0, total_ms: 0, tokens_per_second: null,
  ms_per_token: null, largest_group: null}, groups: [], per_gpu: [], gpu_work: null,
  experts: {disk_read_bytes: null, disk_read_bytes_per_token: null, total: null, per_gpu: []},
  breakdowns: {new_tokens: []}, trend: []};

async function controlData(page) {
  const control = {fail: false, report: report()};
  await serveOverview(page);
  await page.route('**/dashboard/decode-timing/data', route =>
    route.fulfill({json: {...EMPTY, breakdowns: {reply_length: [], chat_length: []}}}));
  await page.route('**/dashboard/prefill-timing/data', route =>
    route.fulfill(control.fail ? {status: 502, body: 'down'} : {json: control.report}));
  await page.route('**/dashboard/vision-timing/data', route =>
    route.fulfill({json: {latest: null, summary: {requests: 0, successes: 0, failures: 0, median_encode_ms: null, last_failure: null}}}));
  return control;
}

const tab = (page, name) => page.getByRole('tab', {name});
const section = page => page.getByRole('region', {name: 'Where reading time goes'});
const list = (page, name) => section(page).getByRole('list', {name, exact: true});
const refresh = page => page.getByRole('button', {name: 'Refresh'}).click();
const visit = (page, origin) => page.goto(`${origin}/dashboard/model#prefill`);

const cases = {
  async 'opens on Overview and switches tabs'({page, origin}) {
    await page.goto(`${origin}/dashboard/model`);
    assert.deepEqual(await page.getByRole('tab').allTextContents(), ['Overview', 'Prefill', 'Decode', 'Vision']);
    await page.getByRole('region', {name: 'Latest reply'}).waitFor();
    await page.getByRole('region', {name: 'Expert cache'}).waitFor();
    assert.equal(await section(page).isVisible(), false);
    await tab(page, 'Prefill').click();
    await section(page).waitFor();
    assert.equal(await page.getByRole('region', {name: 'Expert cache'}).isVisible(), false);
    await tab(page, 'Decode').click();
    await page.getByRole('region', {name: 'Where writing time goes'}).waitFor();
    assert.equal(await section(page).isVisible(), false);
  },

  async 'remembers the tab and supports arrow keys'({page, origin}) {
    await page.goto(`${origin}/dashboard/model`);
    await tab(page, 'Overview').focus();
    await page.keyboard.press('ArrowLeft');
    assert.equal(await tab(page, 'Vision').getAttribute('aria-selected'), 'true');
    await page.keyboard.press('ArrowLeft');
    await page.reload();
    await page.getByRole('region', {name: 'Where writing time goes'}).waitFor();
    assert.equal(await tab(page, 'Decode').getAttribute('aria-selected'), 'true');
  },

  async 'leads with reading speed and the largest share'({page, origin}) {
    await visit(page, origin);
    await section(page).getByText('Largest share of reading time').waitFor();
    await section(page).getByRole('heading', {name: 'GPU doing math'}).waitFor();
    await section(page).getByText('2,000 tokens/s', {exact: true}).waitFor();
    await section(page).getByText('0.50 ms per token · 4 requests').waitFor();
    assert.equal(await list(page, 'Share of reading time').getByRole('listitem').count(), 3);
  },

  async 'shows expert traffic overall and per GPU'({page, origin}) {
    await visit(page, origin);
    const totals = section(page).getByLabel('Reading totals');
    for (const text of ['20,000', '10.0 s', '80.0% (1,600 of 2,000)', '2.0 GiB', '2.0 MiB']) {
      await totals.getByText(text, {exact: true}).waitFor();
    }
    const gpu = section(page).getByRole('group', {name: 'GPU 1', exact: true});
    await gpu.getByText('40.0% of reading time').waitFor();
    await gpu.getByText('80.0% (800 of 1,000)').waitFor();
    await gpu.getByText('1.0 GiB').waitFor();
  },

  async 'shows sampled GPU work'({page, origin}) {
    await visit(page, origin);
    await section(page).getByText('Sampled 64 of 192 layer passes (1 in 3), scaled up to about 6.0 s of GPU work, or 0.30 ms per token.').waitFor();
    await list(page, 'GPU work').getByText('Projections').waitFor();
    await list(page, 'GPU 1 work').getByText('Mixing between layers').waitFor();
  },

  async 'breaks readings down by new tokens'({page, origin}) {
    await visit(page, origin);
    await section(page).getByText('1,600 tokens/s · 1 request').waitFor();
    await section(page).getByText('500–1,999 tokens · 400.0 tokens/s · 3 requests').click();
    await list(page, '500–1,999 tokens groups').getByText('Moving experts').waitFor();
    await list(page, '500–1,999 tokens GPU work').waitFor();
  },

  async 'keeps a closed section closed across a refresh'({page, data, origin}) {
    await visit(page, origin);
    await section(page).getByText('Per GPU and experts').click();
    data.report.summary.tokens_per_second = 2100;
    await refresh(page);
    await section(page).getByText('2,100 tokens/s', {exact: true}).waitFor();
    assert.equal(await list(page, 'GPU 0 groups').isVisible(), false);
    assert.equal(await list(page, 'GPU work').isVisible(), true);
  },

  async 'draws the reading speed trend'({page, origin}) {
    await visit(page, origin);
    await section(page).getByText('Reading speed over time').waitFor();
    await section(page).getByText('From 1,500 tokens/s to 2,500 tokens/s').waitFor();
  },

  async 'explains that there is no data yet'({page, data, origin}) {
    data.report = EMPTY;
    await visit(page, origin);
    await section(page).getByText(/No reading timings yet/).waitFor();
    assert.equal(await page.getByRole('checkbox', {name: 'Show exact times'}).isVisible(), false);
  },

  async 'reports an unreachable API and recovers'({page, data, origin}) {
    data.fail = true;
    await visit(page, origin);
    await section(page).getByRole('alert').getByText(/for reading timings/).waitFor();
    data.fail = false;
    await refresh(page);
    await list(page, 'Share of reading time').waitFor();
  },

  async 'fits narrow screens with every detail open'({page, origin}) {
    await visit(page, origin);
    await page.getByRole('checkbox', {name: 'Show exact times'}).check();
    await section(page).locator('details').evaluateAll(nodes => nodes.forEach(node => { node.open = true; }));
    for (const width of [1280, 390, 320]) {
      await page.setViewportSize({width, height: 900});
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      assert.ok(overflow <= 0, `overflows by ${overflow}px at ${width}px`);
    }
  }
};

runCases(cases, controlData);
