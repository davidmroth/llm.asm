// Renders the writing-time breakdown computed by GET /decode-timing.
(() => {
  'use strict';
  const ENDPOINT = '/dashboard/decode-timing/data';
  const SVG = 'http://www.w3.org/2000/svg';
  const byId = id => document.getElementById(id);
  const body = byId('decode-timing-body');
  const status = byId('decode-timing-status');
  const exact = byId('decode-timing-exact');
  let shown = null;
  let pending = null;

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

  const relabel = labels => slice => ({...slice, label: labels.get(slice.id) ?? slice.label});
  const relabelGroup = relabel(GROUP_LABELS);
  const relabelWork = relabel(WORK_LABELS);

  function relabelGpuWork(work) {
    if (!work) return work;
    return {...work, parts: work.parts.map(relabelWork),
      per_gpu: work.per_gpu.map(card => ({...card, parts: card.parts.map(relabelWork)}))};
  }

  function relabelBreakdown(breakdown) {
    const {summary} = breakdown;
    const top = summary.largest_group;
    return {...breakdown,
      summary: {...summary, largest_group: top && relabelGroup(top)},
      groups: breakdown.groups.map(relabelGroup),
      per_gpu: breakdown.per_gpu.map(card => ({...card, groups: card.groups.map(relabelGroup)})),
      gpu_work: relabelGpuWork(breakdown.gpu_work)};
  }

  function relabelReport(report) {
    const {reply_length: reply, chat_length: chat} = report.breakdowns;
    return {...relabelBreakdown(report),
      breakdowns: {reply_length: reply.map(relabelBreakdown), chat_length: chat.map(relabelBreakdown)},
      trend: report.trend.map(point => ({...point, groups: point.groups.map(relabelGroup)}))};
  }

  const number = value => value.toLocaleString('en-US');
  const share = value => `${(value * 100).toFixed(1)}%`;
  const speed = value => `${value.toFixed(1)} tokens/s`;
  const replies = count => `${number(count)} ${count === 1 ? 'reply' : 'replies'}`;

  function duration(ms) {
    if (ms >= 60000) return `${(ms / 60000).toFixed(1)} min`;
    if (ms >= 1000) return `${(ms / 1000).toFixed(1)} s`;
    return `${ms.toFixed(ms >= 100 ? 0 : ms >= 1 ? 1 : 2)} ms`;
  }

  function bytes(value) {
    if (value == null) return 'Unknown';
    const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    let unit = 0;
    while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit++; }
    return `${value.toFixed(unit ? 1 : 0)} ${units[unit]}`;
  }

  const exactTime = slice => `${duration(slice.ms)} · ${duration(slice.ms_per_token)}/token`;
  const amount = slice => exact.checked ? exactTime(slice) : share(slice.share);

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function group(tag, className, ...children) {
    const node = element(tag, null, className);
    node.append(...children);
    return node;
  }

  function bar(slice) {
    const fill = element('div', null, 'fill');
    fill.style.width = `${slice.share * 100}%`;
    const row = group('li', 'metric timing-row',
      element('span', slice.label), group('div', 'track', fill), element('b', amount(slice)));
    row.title = `${slice.label} · ${share(slice.share)} · ${exactTime(slice)}`;
    return row;
  }

  function bars(label, slices) {
    const list = group('ul', 'timing-list', ...slices.filter(slice => slice.ms > 0).map(bar));
    list.setAttribute('aria-label', label);
    return list;
  }

  function disclosure(key, title, ...children) {
    const details = group('details', null, element('summary', title), ...children);
    details.dataset.disclosure = key;
    return details;
  }

  function panel(title, ...children) {
    const node = group('div', 'timing-panel', element('h4', title), ...children);
    node.setAttribute('role', 'group');
    node.setAttribute('aria-label', title);
    return node;
  }

  function facts(pairs) {
    return group('dl', 'timing-facts',
      ...pairs.flatMap(([term, value]) => [element('dt', term), element('dd', value)]));
  }

  function headline(summary) {
    const top = summary.largest_group;
    return group('div', 'timing-headline',
      group('div', 'timing-lead',
        element('strong', share(top.share)),
        group('div', null, element('span', 'Largest share of writing time'), element('h3', top.label))),
      group('div', 'timing-speed',
        element('strong', speed(summary.tokens_per_second)),
        element('span', `${duration(summary.ms_per_token)} per token · ${replies(summary.replies)}`)));
  }

  function expertFacts(card) {
    const pairs = [['Expert capacity', card.capacity == null ? 'Unknown' : number(card.capacity)]];
    const cache = card.cache;
    if (!cache) return facts(pairs);
    return facts([...pairs,
      ['Cache hits', cache.hit_rate == null ? '—' : share(cache.hit_rate)],
      ['Experts loaded', `${number(cache.uploads)} (${bytes(cache.uploaded_bytes)})`],
      ['Copying to buffer', duration(cache.staging_ms)],
      ['Sending to GPU', duration(cache.upload_ms)],
      ['Waiting on disk (est.)', duration(cache.disk_wait_ms)]]);
  }

  function perGpu({per_gpu: cards, experts}) {
    const disk = experts.disk_read_bytes == null
      ? 'Disk reads were not recorded.'
      : `Read ${bytes(experts.disk_read_bytes)} from disk while writing (${bytes(experts.disk_read_bytes_per_token)} per token, whole engine).`;
    return disclosure('gpu', 'Per GPU and experts', element('p', disk),
      group('div', 'cache-grid', ...cards.map(card => panel(`GPU ${card.gpu}`,
        element('p', `${share(card.share)} of writing time${exact.checked ? ` · ${duration(card.ms)}` : ''}`),
        bars(`GPU ${card.gpu} groups`, card.groups),
        expertFacts(experts.per_gpu.find(entry => entry.gpu === card.gpu) || {})))));
  }

  function gpuWork(work) {
    const title = 'Closer look at GPU work';
    if (!work) return disclosure('work', title, element('p', 'No GPU samples were recorded for these replies.'));
    return disclosure('work', title,
      element('p', `Sampled ${number(work.sampled_tokens)} ${work.sampled_tokens === 1 ? 'token' : 'tokens'}, averaging ${duration(work.ms_per_token)} of GPU work each.`),
      bars('GPU work', work.parts),
      group('div', 'cache-grid', ...work.per_gpu.map(card =>
        panel(`GPU ${card.gpu} work`, bars(`GPU ${card.gpu} work`, card.parts)))));
  }

  function bucket(kind, entry) {
    const {summary} = entry;
    const top = summary.largest_group;
    const node = disclosure(`${kind}-${entry.min_tokens}`,
      `${entry.label} · ${speed(summary.tokens_per_second)} · ${replies(summary.replies)}`,
      element('p', `Largest share: ${top.label} (${share(top.share)}).`),
      bars(`${entry.label} groups`, entry.groups));
    if (entry.gpu_work) node.append(element('h4', 'GPU work'), bars(`${entry.label} GPU work`, entry.gpu_work.parts));
    return node;
  }

  function byLength({reply_length: reply, chat_length: chat}) {
    return disclosure('length', 'By reply and chat length',
      group('div', 'cache-grid',
        panel('Reply length', ...reply.map(entry => bucket('reply', entry))),
        panel('Chat length', ...chat.map(entry => bucket('chat', entry)))));
  }

  function sparkline(values) {
    const width = 600, height = 80, pad = 6;
    const low = Math.min(...values), range = Math.max(...values) - low;
    const y = value => range ? height - pad - (value - low) / range * (height - 2 * pad) : height / 2;
    const svg = document.createElementNS(SVG, 'svg');
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('preserveAspectRatio', 'none');
    svg.setAttribute('aria-hidden', 'true');
    const line = document.createElementNS(SVG, 'polyline');
    line.setAttribute('points', values.map((value, i) =>
      `${(i / (values.length - 1) * width).toFixed(1)},${y(value).toFixed(1)}`).join(' '));
    svg.append(line);
    return svg;
  }

  function trend(points) {
    const figure = group('figure', 'timing-trend', element('h4', 'Writing speed over time'));
    const usable = points.filter(point => point.tokens_per_second != null);
    if (usable.length < 2) {
      figure.append(element('p', 'The trend appears after two measured replies.'));
      return figure;
    }
    const first = usable[0], last = usable[usable.length - 1];
    figure.append(sparkline(usable.map(point => point.tokens_per_second)),
      element('figcaption', `From ${speed(first.tokens_per_second)} to ${speed(last.tokens_per_second)}, oldest to newest.`),
      facts(last.groups.map((now, i) =>
        [now.label, `${duration(first.groups[i].ms_per_token)} → ${duration(now.ms_per_token)} per token`])));
    return figure;
  }

  function render(report) {
    const open = new Set(Array.from(body.querySelectorAll('details[open]'), node => node.dataset.disclosure));
    const measured = Boolean(report.summary.largest_group);
    exact.closest('label').hidden = !measured;
    if (!measured) {
      body.replaceChildren(element('p', 'No writing timings yet. They appear here after the next reply finishes.'));
      return;
    }
    body.replaceChildren(headline(report.summary), bars('Share of writing time', report.groups),
      trend(report.trend), perGpu(report), gpuWork(report.gpu_work), byLength(report.breakdowns));
    for (const node of body.querySelectorAll('details')) node.open = open.has(node.dataset.disclosure);
  }

  async function load() {
    try {
      const response = await fetch(ENDPOINT, {cache: 'no-store', signal: AbortSignal.timeout(8000)});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const report = relabelReport(await response.json());
      if (JSON.stringify(report) !== JSON.stringify(shown)) render(report);
      shown = report;
      status.textContent = '';
      status.hidden = true;
    } catch {
      status.hidden = false;
      status.textContent = shown
        ? 'Could not reach the inference API. Showing the last timings received.'
        : 'Could not reach the inference API for writing timings. Try Refresh.';
    }
  }

  function refresh() {
    pending ??= load().finally(() => { pending = null; });
    return pending;
  }

  exact.addEventListener('change', () => { if (shown) render(shown); });
  window.decodeTiming = {refresh};
})();
