// Shared harness for browser checks of "Inside the model". Serves ../public with fixture data.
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

async function serveOverview(page) {
  await page.route('**/dashboard/model/data', route => route.fulfill({json: legacyReport()}));
  await page.route('**/dashboard/expert-cache/data', route => route.fulfill({json: {persisted: {status: 'missing'}}}));
}

async function runCases(cases, controlData) {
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
}

module.exports = {slices, serveOverview, runCases};
