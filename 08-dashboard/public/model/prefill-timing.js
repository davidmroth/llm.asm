// The reading-time breakdown from GET /prefill-timing.
(() => {
  'use strict';
  const {number, count, hitRate, duration, bytes} = window.timingViews.format;
  const {facts} = window.timingViews.dom;

  // Display wording is keyed by stable id. Unknown ids keep the API's label.
  const GROUP_LABELS = new Map([
    ['gpu_math', 'GPU doing math'],
    ['move_experts', 'Moving experts'],
    ['disk', 'Waiting on disk'],
    ['input', 'Preparing the input'],
    ['bookkeeping', 'CPU bookkeeping'],
    ['other', 'Other']
  ]);
  const WORK_LABELS = new Map([
    ['projections', 'Projections'],
    ['experts', 'Expert math'],
    ['mixing', 'Mixing between layers'],
    ['routing', 'Choosing experts'],
    ['linear_attention', 'Running-summary attention'],
    ['full_attention', 'KV-cache attention'],
    ['shared_expert', 'Shared expert and input setup']
  ]);

  const expertFacts = ({cache}) => [
    ['Cache hits', `${hitRate(cache)} (${number(cache.cached_picks)} of ${number(cache.picks)})`],
    ['Expert data copied', bytes(cache.uploaded_bytes)]
  ];

  function highlights({summary, experts}) {
    const list = facts([
      ['New tokens read', number(summary.tokens)],
      ['Time spent reading', duration(summary.total_ms)],
      ...expertFacts({cache: experts.total}),
      ['Read from disk', bytes(experts.disk_read_bytes)]
    ]);
    list.classList.add('timing-highlights');
    list.setAttribute('aria-label', 'Reading totals');
    return list;
  }

  window.timingViews.mount({
    id: 'prefill-timing',
    phase: 'reading',
    plural: 'requests',
    requests: value => count(value, 'request', 'requests'),
    groupLabels: GROUP_LABELS,
    workLabels: WORK_LABELS,
    trendTitle: 'Reading speed over time',
    empty: 'No reading timings yet. They appear here after the next request that reads new tokens finishes. Requests from before these measurements were added are left out.',
    openAtStart: ['gpu', 'work', 'length'],
    highlights,
    expertFacts,
    describeSamples: work => `Sampled ${number(work.sampled_layers)} of ${number(work.layers)} layer passes (1 in ${number(work.sample_every)}), scaled up to about ${duration(work.ms)} of GPU work, or ${duration(work.ms_per_token)} per token.`,
    lengthsTitle: 'By number of new tokens',
    lengths: [{kind: 'new_tokens', title: 'New tokens'}],
    bucketFacts: entry => expertFacts({cache: entry.experts.total})
  });
})();
