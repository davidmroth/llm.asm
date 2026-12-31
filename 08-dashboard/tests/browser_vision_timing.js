// Browser checks for the Vision tab of "Inside the model".
// Run with: node tests/browser_vision_timing.js
const assert = require('node:assert/strict');
const {serveOverview, runCases} = require('./model_page');

const EMPTY = {latest: null, summary: {requests: 0, successes: 0, failures: 0, median_encode_ms: null, last_failure: null}};

function report() {
  return {
    latest: {
      request_id: 9,
      conversation_id: 'chat',
      queued_at_s: 10,
      image_count: 1,
      images: [{width: 1440, height: 1440, pixels: 2073600}],
      encode_ms: 42.5,
      gpu1_free_mib: 1600,
      ok: false,
      error: 'CUDA out of memory'
    },
    summary: {
      requests: 3,
      successes: 2,
      failures: 1,
      median_encode_ms: 20,
      last_failure: 'CUDA out of memory'
    }
  };
}

async function controlData(page) {
  const control = {fail: false, report: report()};
  await serveOverview(page);
  await page.route('**/dashboard/decode-timing/data', route =>
    route.fulfill({json: {filter: {}, summary: {replies: 0, tokens: 0, total_ms: 0, tokens_per_second: null, ms_per_token: null, largest_group: null}, groups: [], per_gpu: [], gpu_work: null, experts: {disk_read_bytes: null, disk_read_bytes_per_token: null, per_gpu: []}, breakdowns: {reply_length: [], chat_length: []}, trend: []}}));
  await page.route('**/dashboard/prefill-timing/data', route =>
    route.fulfill({json: {filter: {}, summary: {replies: 0, tokens: 0, total_ms: 0, tokens_per_second: null, ms_per_token: null, largest_group: null}, groups: [], per_gpu: [], gpu_work: null, experts: {disk_read_bytes: null, disk_read_bytes_per_token: null, total: null, per_gpu: []}, breakdowns: {new_tokens: []}, trend: []}}));
  await page.route('**/dashboard/vision-timing/data', route =>
    route.fulfill(control.fail ? {status: 502, body: 'down'} : {json: control.report}));
  return control;
}

const tab = (page, name) => page.getByRole('tab', {name});
const section = page => page.getByRole('region', {name: 'Vision requests'});
const visit = (page, origin) => page.goto(`${origin}/dashboard/model#vision`);

const cases = {
  async 'opens the Vision tab and shows the latest image request'({page, origin}) {
    await visit(page, origin);
    await section(page).waitFor();
    assert.equal(await tab(page, 'Vision').getAttribute('aria-selected'), 'true');
    const totals = section(page).getByLabel('Vision totals');
    await totals.getByText('3', {exact: true}).waitFor();
    await totals.getByText('66.7% (2 of 3)').waitFor();
    await totals.getByText('20.0 ms').waitFor();
    await totals.getByText('CUDA out of memory').waitFor();
    const latest = section(page).getByRole('group', {name: 'Latest image request'});
    await latest.getByText('#9').waitFor();
    await latest.getByText('1,440×1,440 (2,073,600 pixels)').waitFor();
    await latest.getByText('42.5 ms').waitFor();
    await latest.getByText('1,600 MiB').waitFor();
    await latest.getByText('Failed').waitFor();
  },

  async 'explains that there is no image data yet'({page, data, origin}) {
    data.report = EMPTY;
    await visit(page, origin);
    await section(page).getByText(/No image requests yet/).waitFor();
  },

  async 'reports an unreachable API and recovers'({page, data, origin}) {
    data.fail = true;
    await visit(page, origin);
    await section(page).getByRole('alert').getByText(/for vision stats/).waitFor();
    data.fail = false;
    await page.getByRole('button', {name: 'Refresh'}).click();
    await section(page).getByLabel('Vision totals').waitFor();
  }
};

runCases(cases, controlData);
