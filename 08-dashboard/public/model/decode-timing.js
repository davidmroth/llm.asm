// The writing-time breakdown from GET /decode-timing.
(() => {
  'use strict';
  const {number, count, hitRate, duration, bytes} = window.timingViews.format;

  // Display wording is keyed by stable id so it can ship without restarting
  // the engine. Unknown ids keep the API's label.
  const GROUP_LABELS = new Map([
    ['input', 'Preparing the input'],
    ['launch', 'CPU sending work to GPU'],
    ['gpu_wait', 'GPU doing math'],
    ['experts', 'CPU loading experts'],
    ['readahead', 'CPU preparing disk reads'],
    ['switch', 'Switching GPUs'],
    ['select', 'Choosing the next token'],
    ['api', 'Handing tokens to the API'],
    ['other', 'Other']
  ]);
  const WORK_LABELS = new Map([
    ['linear_attention', 'Running-summary attention'],
    ['full_attention', 'KV-cache attention'],
    ['routing', 'Choosing experts'],
    ['experts', 'Expert math'],
    ['shared_expert', 'Shared expert math']
  ]);

  function expertFacts({capacity, cache}) {
    const pairs = [['Expert capacity', capacity == null ? 'Unknown' : number(capacity)]];
    if (!cache) return pairs;
    return [...pairs,
      ['Cache hits', hitRate(cache)],
      ['Experts loaded', `${number(cache.uploads)} (${bytes(cache.uploaded_bytes)})`],
      ['Copying to buffer', duration(cache.staging_ms)],
      ['Sending to GPU', duration(cache.upload_ms)],
      ['Waiting on disk (est.)', duration(cache.disk_wait_ms)]];
  }

  window.timingViews.mount({
    id: 'decode-timing',
    phase: 'writing',
    plural: 'replies',
    requests: value => count(value, 'reply', 'replies'),
    groupLabels: GROUP_LABELS,
    workLabels: WORK_LABELS,
    trendTitle: 'Writing speed over time',
    empty: 'No writing timings yet. They appear here after the next reply finishes.',
    openAtStart: [],
    expertFacts,
    describeSamples: work => `Sampled ${count(work.sampled_tokens, 'token', 'tokens')}, averaging ${duration(work.ms_per_token)} of GPU work each.`,
    lengthsTitle: 'By reply and chat length',
    lengths: [{kind: 'reply_length', title: 'Reply length'}, {kind: 'chat_length', title: 'Chat length'}]
  });
})();
