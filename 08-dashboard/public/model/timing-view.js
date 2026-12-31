// Renders a timing breakdown computed by the API. Each phase supplies its
// wording and the few figures that differ.
(() => {
  'use strict';
  const SVG = 'http://www.w3.org/2000/svg';
  const views = [];

  const number = value => value.toLocaleString('en-US');
  const share = value => `${(value * 100).toFixed(1)}%`;
  const speed = value => `${value >= 1000 ? number(Math.round(value)) : value.toFixed(1)} tokens/s`;
  const count = (value, one, many) => `${number(value)} ${value === 1 ? one : many}`;
  const hitRate = cache => cache.hit_rate == null ? '—' : share(cache.hit_rate);

  function duration(ms) {
    if (ms >= 60000) return `${(ms / 60000).toFixed(1)} min`;
    if (ms >= 1000) return `${(ms / 1000).toFixed(1)} s`;
    return `${ms.toFixed(ms >= 100 ? 0 : ms >= 1 ? 1 : ms >= 0.1 || ms === 0 ? 2 : 3)} ms`;
  }

  function bytes(value) {
    if (value == null) return 'Unknown';
    const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    let unit = 0;
    while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit++; }
    return `${value.toFixed(unit ? 1 : 0)} ${units[unit]}`;
  }

  const exactTime = slice => `${duration(slice.ms)} · ${duration(slice.ms_per_token)}/token`;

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

  function mount(config) {
    const byId = id => document.getElementById(`${config.id}-${id}`);
    const body = byId('body');
    const status = byId('status');
    const exact = byId('exact');
    let shown = null;
    let pending = null;

    const relabel = labels => slice => ({...slice, label: labels.get(slice.id) ?? slice.label});
    const relabelGroup = relabel(config.groupLabels);
    const relabelWork = relabel(config.workLabels);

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
      return {...relabelBreakdown(report),
        breakdowns: Object.fromEntries(Object.entries(report.breakdowns)
          .map(([kind, entries]) => [kind, entries.map(relabelBreakdown)])),
        trend: report.trend.map(point => ({...point, groups: point.groups.map(relabelGroup)}))};
    }

    const amount = slice => exact.checked ? exactTime(slice) : share(slice.share);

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

    function headline(summary) {
      const top = summary.largest_group;
      return group('div', 'timing-headline',
        group('div', 'timing-lead',
          element('strong', share(top.share)),
          group('div', null, element('span', `Largest share of ${config.phase} time`), element('h3', top.label))),
        group('div', 'timing-speed',
          element('strong', speed(summary.tokens_per_second)),
          element('span', `${duration(summary.ms_per_token)} per token · ${config.requests(summary.replies)}`)));
    }


    function perGpu({per_gpu: cards, experts}) {
      const disk = experts.disk_read_bytes == null
        ? 'Disk reads were not recorded.'
        : `Read ${bytes(experts.disk_read_bytes)} from disk while ${config.phase} (${bytes(experts.disk_read_bytes_per_token)} per token, whole engine).`;
      return disclosure('gpu', 'Per GPU and experts', element('p', disk),
        group('div', 'cache-grid', ...cards.map(card => panel(`GPU ${card.gpu}`,
          element('p', `${share(card.share)} of ${config.phase} time${exact.checked ? ` · ${duration(card.ms)}` : ''}`),
          bars(`GPU ${card.gpu} groups`, card.groups),
          facts(config.expertFacts(experts.per_gpu.find(entry => entry.gpu === card.gpu) || {}))))));
    }

    function gpuWork(work) {
      const title = 'Closer look at GPU work';
      if (!work) return disclosure('work', title, element('p', `No GPU samples were recorded for these ${config.plural}.`));
      return disclosure('work', title,
        element('p', config.describeSamples(work)),
        bars('GPU work', work.parts),
        group('div', 'cache-grid', ...work.per_gpu.map(card =>
          panel(`GPU ${card.gpu} work`, bars(`GPU ${card.gpu} work`, card.parts)))));
    }

    function bucket(kind, entry) {
      const {summary} = entry;
      const top = summary.largest_group;
      const node = disclosure(`${kind}-${entry.min_tokens}`,
        `${entry.label} · ${speed(summary.tokens_per_second)} · ${config.requests(summary.replies)}`,
        element('p', `Largest share: ${top.label} (${share(top.share)}).`),
        bars(`${entry.label} groups`, entry.groups));
      if (entry.gpu_work) node.append(element('h4', 'GPU work'), bars(`${entry.label} GPU work`, entry.gpu_work.parts));
      if (config.bucketFacts) node.append(facts(config.bucketFacts(entry)));
      return node;
    }

    function byLength(breakdowns) {
      const lists = config.lengths.map(({kind, title}) =>
        ({title, nodes: breakdowns[kind].map(entry => bucket(kind, entry))}));
      const content = lists.length === 1 ? lists[0].nodes
        : [group('div', 'cache-grid', ...lists.map(({title, nodes}) => panel(title, ...nodes)))];
      return disclosure('length', config.lengthsTitle, ...content);
    }

    function trend(points) {
      const figure = group('figure', 'timing-trend', element('h4', config.trendTitle));
      const usable = points.filter(point => point.tokens_per_second != null);
      if (usable.length < 2) {
        figure.append(element('p', `The trend appears after two measured ${config.plural}.`));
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
        body.replaceChildren(element('p', config.empty));
        return;
      }
      body.replaceChildren(headline(report.summary), bars(`Share of ${config.phase} time`, report.groups),
        ...(config.highlights ? [config.highlights(report)] : []), trend(report.trend), perGpu(report), gpuWork(report.gpu_work), byLength(report.breakdowns));
      for (const node of body.querySelectorAll('details')) {
        const key = node.dataset.disclosure;
        node.open = shown ? open.has(key) : config.openAtStart.includes(key);
      }
    }

    async function load() {
      try {
        const response = await fetch(`/dashboard/${config.id}/data`, {cache: 'no-store', signal: AbortSignal.timeout(8000)});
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
          : `Could not reach the inference API for ${config.phase} timings. Try Refresh.`;
      }
    }

    function refresh() {
      pending ??= load().finally(() => { pending = null; });
      return pending;
    }

    exact.addEventListener('change', () => { if (shown) render(shown); });
    views.push(refresh);
  }

  window.timingViews = {
    mount,
    refresh: () => Promise.all(views.map(refresh => refresh())),
    format: {number, share, count, hitRate, duration, bytes},
    dom: {facts, group}
  };
})();
