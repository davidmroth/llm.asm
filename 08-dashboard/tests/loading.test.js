// Run with: node --test tests/loading.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const {LoadError, createSnapshotClient, retryDelay, SnapshotPoller} = require('../public/loading.js');

function clientReturning(response) {
  const calls = [];
  const fetchSnapshot = createSnapshotClient({
    endpoint: '/data',
    fetchImpl: async (url, options) => {
      calls.push({url, options});
      return response;
    }
  });
  return {fetchSnapshot, calls};
}

function hangingFetch(url, {signal}) {
  return new Promise((resolve, reject) => {
    signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
  });
}

function createPoller(overrides = {}) {
  const events = [];
  const pending = [];
  const poller = new SnapshotPoller({
    fetchSnapshot: (query, {etag, signal}) => new Promise((resolve, reject) => {
      pending.push({query, etag, signal, resolve, reject});
    }),
    listeners: {
      onStart: mode => events.push(['start', mode]),
      onSuccess: (result, mode) => events.push(['success', mode, result.snapshot]),
      onFailure: (error, mode) => events.push(['failure', mode, error.kind])
    },
    ...overrides
  });
  return {poller, events, pending};
}

const fresh = (snapshot, etag = 'tag-1') => ({unchanged: false, etag, snapshot});

test('it returns the snapshot and its tag', async () => {
  const {fetchSnapshot, calls} = clientReturning(Response.json({a: 1}, {headers: {ETag: 'W/"1"'}}));
  assert.deepEqual(await fetchSnapshot('scope=health'), {unchanged: false, etag: 'W/"1"', snapshot: {a: 1}});
  assert.equal(calls[0].url, '/data?scope=health');
});

test('it reports an unchanged snapshot on 304', async () => {
  const {fetchSnapshot, calls} = clientReturning(new Response(null, {status: 304}));
  assert.deepEqual(await fetchSnapshot('q', {etag: 'W/"1"'}), {unchanged: true, etag: 'W/"1"'});
  assert.equal(calls[0].options.headers['If-None-Match'], 'W/"1"');
});

test('it classifies a bad gateway as an unavailable service', async () => {
  const {fetchSnapshot} = clientReturning(new Response('down', {status: 502}));
  await assert.rejects(fetchSnapshot('q'), {name: 'LoadError', kind: 'unavailable'});
});

test('it names the status of other server errors', async () => {
  const {fetchSnapshot} = clientReturning(new Response('no', {status: 400}));
  await assert.rejects(fetchSnapshot('q'), {kind: 'server', message: /HTTP 400/});
});

test('it classifies unreadable bodies as invalid', async () => {
  const {fetchSnapshot} = clientReturning(new Response('<html>'));
  await assert.rejects(fetchSnapshot('q'), {kind: 'invalid'});
});

test('it classifies a dropped connection as a network failure', async () => {
  const fetchSnapshot = createSnapshotClient({endpoint: '/d', fetchImpl: async () => { throw new TypeError('Failed to fetch'); }});
  await assert.rejects(fetchSnapshot('q'), {kind: 'network'});
});

test('it gives up after the timeout', async () => {
  const fetchSnapshot = createSnapshotClient({endpoint: '/d', fetchImpl: hangingFetch, timeoutMs: 10});
  await assert.rejects(fetchSnapshot('q'), {kind: 'timeout'});
});

test('it doubles the retry delay up to a ceiling', () => {
  const timing = {refreshMs: 2000, maxBackoffMs: 15000};
  assert.deepEqual([0, 1, 2, 3, 9].map(n => retryDelay(n, timing)), [2000, 2000, 4000, 8000, 15000]);
});

test('it cancels and ignores a superseded load', async t => {
  const {poller, events, pending} = createPoller();
  t.after(() => poller.pause());
  const first = poller.load('one');
  const second = poller.load('two');
  assert.equal(pending[0].signal.aborted, true);
  pending[1].resolve(fresh('two'));
  pending[0].resolve(fresh('one'));
  await Promise.all([first, second]);
  assert.deepEqual(events.filter(e => e[0] === 'success'), [['success', 'foreground', 'two']]);
});

test('it reuses the tag only for the same query', async t => {
  const {poller, pending} = createPoller();
  t.after(() => poller.pause());
  const first = poller.load('one');
  pending[0].resolve(fresh('one'));
  await first;
  poller.refresh();
  assert.equal(pending[1].etag, 'tag-1');
  poller.load('two');
  assert.equal(pending[2].etag, null);
});

test('it keeps refreshing the shown page after a failed page change', async t => {
  const {poller, events, pending} = createPoller();
  t.after(() => poller.pause());
  const first = poller.load('one');
  pending[0].resolve(fresh('one'));
  await first;
  const second = poller.load('two');
  pending[1].reject(new LoadError('timeout', 'slow'));
  await second;
  assert.deepEqual(events.at(-1), ['failure', 'foreground', 'timeout']);
  poller.refresh();
  assert.equal(pending[2].query, 'one');
});

test('it reports a drawing failure and drops the tag', async t => {
  const failures = [];
  t.mock.method(console, 'error', () => {});
  const {poller, pending} = createPoller({
    listeners: {onStart() {}, onSuccess() { throw new Error('bad'); }, onFailure: e => failures.push(e.kind)}
  });
  t.after(() => poller.pause());
  const load = poller.load('one');
  pending[0].resolve(fresh('one'));
  await load;
  assert.deepEqual(failures, ['render']);
  assert.equal(poller.hasData, false);
});

test('it refreshes in the background after the interval', async t => {
  t.mock.timers.enable({apis: ['setTimeout']});
  const {poller, events, pending} = createPoller();
  const load = poller.load('one');
  pending[0].resolve(fresh('one'));
  await load;
  t.mock.timers.tick(2000);
  assert.deepEqual(events.at(-1), ['start', 'background']);
});

test('it does not refresh while paused or hidden', async () => {
  let hidden = true;
  const {poller, pending} = createPoller({isHidden: () => hidden});
  const load = poller.load('one');
  pending[0].resolve(fresh('one'));
  await load;
  poller.refresh();
  hidden = false;
  poller.pause();
  poller.refresh();
  assert.equal(pending.length, 1);
  poller.resume();
  assert.equal(pending.length, 2);
  poller.pause();
});
