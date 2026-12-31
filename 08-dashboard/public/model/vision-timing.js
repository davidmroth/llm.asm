// Image-encode stats from GET /vision-timing.
(() => {
  'use strict';
  const body = document.getElementById('vision-timing-body');
  const status = document.getElementById('vision-timing-status');
  let shown = null;
  let pending = null;

  const number = value => value.toLocaleString('en-US');
  const duration = ms => {
    if (ms == null) return '—';
    if (ms >= 1000) return `${(ms / 1000).toFixed(1)} s`;
    return `${ms.toFixed(ms >= 100 ? 0 : ms >= 1 ? 1 : 2)} ms`;
  };
  const memory = mib => mib == null ? 'Unknown' : `${number(mib)} MiB`;

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function facts(pairs) {
    const list = element('dl', null, 'timing-facts');
    for (const [term, value] of pairs) {
      list.append(element('dt', term), element('dd', value));
    }
    return list;
  }

  function imageLabel(image) {
    return `${number(image.width)}×${number(image.height)} (${number(image.pixels)} pixels)`;
  }

  function render(report) {
    const summary = report.summary || {};
    if (!summary.requests) {
      body.replaceChildren(element('p', 'No image requests yet. Stats appear here after the next image is encoded.'));
      return;
    }
    const latest = report.latest;
    const successShare = summary.requests ? summary.successes / summary.requests : 0;
    const highlights = facts([
      ['Image requests', number(summary.requests)],
      ['Succeeded', `${(successShare * 100).toFixed(1)}% (${number(summary.successes)} of ${number(summary.requests)})`],
      ['Failed', number(summary.failures)],
      ['Median encode time', duration(summary.median_encode_ms)],
      ['Last failure', summary.last_failure || 'None']
    ]);
    highlights.classList.add('timing-highlights');
    highlights.setAttribute('aria-label', 'Vision totals');

    const latestFacts = latest ? facts([
      ['Request', `#${latest.request_id}`],
      ['Conversation', latest.conversation_id || 'None'],
      ['Images', number(latest.image_count)],
      ['Size after resize', (latest.images || []).map(imageLabel).join(', ') || 'Unknown'],
      ['Encode time', duration(latest.encode_ms)],
      ['GPU 1 free before encode', memory(latest.gpu1_free_mib)],
      ['Result', latest.ok ? 'Succeeded' : 'Failed'],
      ['Failure reason', latest.error || 'None']
    ]) : element('p', 'No latest image request.');
    const latestPanel = element('div', null, 'timing-panel');
    latestPanel.setAttribute('role', 'group');
    latestPanel.setAttribute('aria-label', 'Latest image request');
    latestPanel.append(element('h4', 'Latest image request'), latestFacts);
    body.replaceChildren(highlights, latestPanel);
  }

  async function load() {
    try {
      const response = await fetch('/dashboard/vision-timing/data', {
        cache: 'no-store',
        signal: AbortSignal.timeout(8000)
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const report = await response.json();
      if (JSON.stringify(report) !== JSON.stringify(shown)) render(report);
      shown = report;
      status.textContent = '';
      status.hidden = true;
    } catch {
      status.hidden = false;
      status.textContent = shown
        ? 'Could not reach the inference API. Showing the last vision stats received.'
        : 'Could not reach the inference API for vision stats. Try Refresh.';
    }
  }

  function refresh() {
    pending ??= load().finally(() => { pending = null; });
    return pending;
  }

  if (window.timingViews) {
    const original = window.timingViews.refresh;
    window.timingViews.refresh = () => Promise.all([original(), refresh()]);
  }
  document.getElementById('refresh')?.addEventListener('click', refresh);
  refresh();
})();
