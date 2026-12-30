(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const labels = ['Drive wait (est.)', 'Memory copy', 'Copy to GPU', 'Specialist math', "Other card's turn"];
  const number = value => value.toLocaleString('en-US');
  const percent = (part, total) => total ? `${(Math.round(1000 * part / total) / 10).toFixed(1)}%` : '—';
  const duration = ns => ns && ns < 10000 ? '<0.01 ms' : `${number(Math.round(ns / 10000) / 100)} ms`;
  const display = (ns, total) => byId('absolute').checked ? duration(ns) : percent(ns, total);
  let latest;

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function fill(part, total, tone) {
    const bar = element('div', null, `fill ${tone}`);
    bar.style.width = `${total ? part / total * 100 : 0}%`;
    return bar;
  }

  function metric(label, value, total, text, tone = '') {
    const row = element('div', null, 'metric');
    const track = element('div', null, 'track');
    track.append(fill(value, total, tone));
    row.append(element('span', label), track, element('b', text));
    return row;
  }

  function overview({combined, total_ns: total, largest}) {
    byId('largest').textContent = percent(combined.stages[largest], total);
    byId('largest').className = `s${largest}`;
    byId('stage').textContent = labels[largest];
    const takeaway = byId('takeaway');
    if (takeaway) {
      takeaway.textContent = largest === 4
        ? 'Expected: the cards take turns, so one is idle while the other works'
        : largest === 0
          ? 'Drive wait dominates — staging copies are the largest share'
          : `${labels[largest]} is the largest measured share`;
    }
    const stack = element('div', null, 'stack');
    const legend = element('div', null, 'legend');
    combined.stages.forEach((ns, index) => {
      const tag = element('span', labels[index], `s${index}`);
      tag.append(element('b', display(ns, total)));
      tag.title = `${labels[index]} · ${duration(ns)} · ${percent(ns, total)}`;
      legend.append(tag);
      const segment = fill(ns, total, `s${index}`);
      segment.title = tag.title;
      stack.append(segment);
    });
    byId('distribution').replaceChildren(stack, legend);
  }

  function phase(name, card) {
    const group = element('div', null, 'phase');
    group.append(element('h3', name));
    const total = card.stages.reduce((sum, ns) => sum + ns, 0);
    if (!total) {
      group.append(element('p', 'No measured time for this phase.'));
      return group;
    }
    card.stages.forEach((ns, index) => {
      const row = metric(labels[index], ns, total, display(ns, total), `s${index}`);
      row.title = `${labels[index]} · ${duration(ns)} · ${percent(ns, total)}`;
      group.append(row);
    });
    if (card.picks) {
      group.append(element('p', `${percent(card.cached_picks, card.picks)} of picks already on card`));
    }
    return group;
  }

  function cardColumn(index, report) {
    const title = `GPU ${index}`;
    const column = element('article');
    column.setAttribute('aria-label', title);
    column.append(element('h2', title));
    const details = element('details');
    details.open = byId('cards').children[index]?.querySelector('details').open ?? false;
    details.append(element('summary', 'Transfer details'));
    for (const [name, card] of [['Prompt reading', report.reading[index]], ['Reply writing', report.writing[index]]]) {
      column.append(phase(name, card));
      details.append(element('p', `${name}: ${number(card.picks)} picks · ${number(card.cached_picks)} cached · ${number(card.uploads)} transfers · ${number(card.bytes)} bytes · ${number(card.faults)} major faults`));
    }
    column.append(details);
    return column;
  }

  function coverage(heat) {
    byId('scope').textContent = heat.conversation
      ? `Session · ${number(heat.replies)} measured ${heat.replies === 1 ? 'reply' : 'replies'}`
      : 'This reply only · no session ID';
    byId('coverage').replaceChildren(...heat.groups.map(group =>
      metric(`Busiest ${group.percent}%`, group.picks, heat.picks, percent(group.picks, heat.picks))));
    for (const row of byId('coverage').children) {
      row.title = `${row.firstChild.textContent}: ${row.lastChild.textContent} of picks`;
    }
    byId('distinct').textContent = `${number(heat.distinct)} of ${number(heat.catalog)} specialists picked · ${number(heat.picks)} total picks`;
    byId('counts').replaceChildren(...heat.groups.map(group =>
      element('li', `${number(group.specialists)} specialists handled ${number(group.picks)} picks`)));
  }

  function evictionChurn(churn) {
    const section = byId('eviction-section');
    if (!section) return;
    if (!churn) {
      section.hidden = true;
      return;
    }
    section.hidden = false;
    byId('eviction-summary').textContent =
      `${number(churn.total)} evictions · ${number(churn.distinct)} specialists · peak ${number(churn.max_per_expert)}`;
    const top = churn.top_experts || [];
    if (!top.length) {
      byId('eviction-top').replaceChildren(element('p', 'No VRAM evictions recorded for this reply.'));
      return;
    }
    const max = churn.max_per_expert || top[0].evictions;
    byId('eviction-top').replaceChildren(...top.map(entry =>
      metric(`L${entry.layer} · E${entry.expert}`, entry.evictions, max, `${number(entry.evictions)}`)));
  }

  function expertCachePill(persisted) {
    const map = {
      ok: ['healthy', 'Snapshot active'],
      missing: ['warning', 'Not saved yet'],
      unconfigured: ['neutral', 'Not configured'],
      invalid: ['critical', 'Invalid snapshot']
    };
    return map[persisted?.status] || ['neutral', 'Unavailable'];
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return '—';
    if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
    if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
    if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
    return `${number(bytes)} B`;
  }

  function formatTimestamp(seconds) {
    if (!Number.isFinite(seconds) || seconds <= 0) return 'Unknown time';
    const date = new Date(seconds * 1000);
    return Number.isFinite(date.getTime()) ? date.toLocaleString() : 'Unknown time';
  }

  function rankedDetails(title, entries, valueLabel, key) {
    const details = element('details');
    details.dataset.disclosure = key;
    details.append(element('summary', title));
    if (!entries?.length) {
      details.append(element('p', 'No non-zero entries recorded yet.'));
      return details;
    }
    const max = entries[0].value || 1;
    for (const entry of entries) {
      const row = metric(`L${entry.layer} · E${entry.expert}`, entry.value, max, number(entry.value));
      row.title = `Layer ${entry.layer}, expert ${entry.expert}: ${number(entry.value)} ${valueLabel}`;
      details.append(row);
    }
    return details;
  }

  function liveCacheCard(live) {
    const card = element('article', null, 'cache-card');
    card.append(element('h3', `Live GPU cache · reply #${live.request}`));
    const combined = live.combined || {};
    const hero = element('div', null, 'cache-hero');
    hero.append(element('strong', percent(combined.cached_picks, combined.picks)), element('span', 'picks already on card'));
    card.append(hero, metric('Combined hits', combined.cached_picks || 0, combined.picks || 0, percent(combined.cached_picks, combined.picks)));
    const details = element('details');
    details.dataset.disclosure = 'live-transfers';
    details.append(element('summary', 'Transfer details'));
    for (let gpu = 0; gpu < 2; gpu++) {
      for (const [label, bucket] of [['read', live.reading?.[gpu]], ['write', live.writing?.[gpu]]]) {
        if (!bucket?.picks) continue;
        card.append(metric(`GPU ${gpu} ${label}`, bucket.cached_picks, bucket.picks, percent(bucket.cached_picks, bucket.picks)));
        details.append(element('p', `GPU ${gpu} ${label}: ${number(bucket.cached_picks)} / ${number(bucket.picks)} cached · ${number(bucket.uploads)} uploads · ${formatBytes(bucket.bytes)} · ${number(bucket.faults)} major faults`));
      }
    }
    if (live.eviction_churn) {
      const churn = live.eviction_churn;
      details.append(element('p', `VRAM evictions: ${number(churn.total)} total · ${number(churn.distinct)} specialists · peak ${number(churn.max_per_expert)}`));
    }
    card.append(details);
    return card;
  }

  function heatCacheCard(heat) {
    const card = element('article', null, 'cache-card');
    card.append(element('h3', 'RAM heat table'));
    const hero = element('div', null, 'cache-hero');
    hero.append(element('strong', percent(heat.tracked, heat.catalog)), element('span', 'of catalog ranked'));
    card.append(hero, metric('Tracked experts', heat.tracked, heat.catalog, `${number(heat.tracked)} / ${number(heat.catalog)}`));
    for (const group of heat.groups || []) {
      const row = metric(`Busiest ${group.percent}%`, group.weight, heat.total, percent(group.weight, heat.total));
      row.title = `${number(group.specialists)} specialists hold ${percent(group.weight, heat.total)} of total heat`;
      card.append(row);
    }
    card.append(rankedDetails('Top hottest experts', heat.top_experts, 'heat', 'ram-heat-top'));
    return card;
  }

  function gpuFreqCard(gpuSummary) {
    const card = element('article', null, 'cache-card');
    card.append(element('h3', `GPU ${gpuSummary.gpu} frequency table`));
    const hero = element('div', null, 'cache-hero');
    hero.append(element('strong', percent(gpuSummary.tracked, gpuSummary.catalog)), element('span', `of catalog scored · peak ${number(gpuSummary.max)}`));
    card.append(hero, metric('Scored experts', gpuSummary.tracked, gpuSummary.catalog, `${number(gpuSummary.tracked)} / ${number(gpuSummary.catalog)}`));
    card.append(rankedDetails('Top frequent experts', gpuSummary.top_experts, 'hits', `gpu-freq-${gpuSummary.gpu}`));
    return card;
  }

  function snapshotDetails(persisted) {
    const details = element('details');
    details.dataset.disclosure = 'snapshot-meta';
    details.append(element('summary', 'Snapshot details'));
    details.append(element('p', `File: ${persisted.path}`));
    details.append(element('p', `Size: ${formatBytes(persisted.file_bytes)} · Model: ${formatBytes(persisted.model_size)}`));
    details.append(element('p', `Dimensions: ${number(persisted.nlayers)} layers × ${number(persisted.nexp)} experts · ${number(persisted.gpu_count)} GPU table${persisted.gpu_count === 1 ? '' : 's'} · v${persisted.version}`));
    if (persisted.updated_at_s) {
      details.append(element('p', `Saved: ${formatTimestamp(persisted.updated_at_s)}`));
    }
    return details;
  }

  function renderExpertCache(data) {
    const status = byId('expert-cache-status');
    const updated = byId('expert-cache-updated');
    const body = byId('expert-cache-body');
    if (!status || !body) return;
    const openDisclosures = new Set(
      Array.from(body.querySelectorAll('details[open][data-disclosure]'), node => node.dataset.disclosure)
    );
    const persisted = data?.persisted;
    const [tone, label] = expertCachePill(persisted);
    status.dataset.tone = tone;
    status.textContent = label;
    updated.textContent = persisted?.updated_at_s ? `Saved ${formatTimestamp(persisted.updated_at_s)}` : '';

    const nodes = [];
    const grid = element('div', null, 'cache-grid');
    if (data?.live) grid.append(liveCacheCard(data.live));
    if (persisted?.status === 'ok') {
      grid.append(heatCacheCard(persisted.heat));
      for (const gpuSummary of persisted.gpus || []) {
        grid.append(gpuFreqCard(gpuSummary));
      }
      nodes.push(grid, snapshotDetails(persisted));
    } else {
      if (grid.childNodes.length) nodes.push(grid);
      const note = element('p', persisted?.reason || 'No saved expert cache snapshot is available yet.');
      nodes.push(note);
      if (persisted?.path) {
        const details = element('details');
        details.dataset.disclosure = 'snapshot-path';
        details.append(element('summary', 'Snapshot path'), element('p', persisted.path));
        nodes.push(details);
      }
    }
    body.replaceChildren(...nodes);
    for (const details of body.querySelectorAll('details[data-disclosure]')) {
      if (openDisclosures.has(details.dataset.disclosure)) details.open = true;
    }
  }

  async function refreshExpertCache() {
    const status = byId('expert-cache-status');
    const body = byId('expert-cache-body');
    if (!status || !body) return;
    try {
      const response = await fetch('/dashboard/expert-cache/data', {cache: 'no-store', signal: AbortSignal.timeout(8000)});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      renderExpertCache(await response.json());
      delete status.dataset.error;
    } catch {
      status.dataset.tone = 'warning';
      status.dataset.error = '';
      status.textContent = 'Unavailable';
      if (!body.childNodes.length) {
        body.replaceChildren(element('p', 'Expert cache stats unavailable. Try refreshing.'));
      }
    }
  }

  function render(report) {
    const hasTime = Boolean(report?.total_ns);
    byId('empty').hidden = hasTime;
    byId('report').hidden = !hasTime;
    if (!hasTime) return;
    overview(report);
    byId('cards').replaceChildren(...[0, 1].map(index => cardColumn(index, report)));
    coverage(report.heat);
    evictionChurn(report.eviction_churn);
  }

  async function refresh() {
    const button = byId('refresh');
    const status = byId('status');
    if (button.disabled) return;
    button.disabled = true;
    try {
      const [modelResult] = await Promise.allSettled([
        fetch('/dashboard/model/data', {cache: 'no-store', signal: AbortSignal.timeout(8000)}),
        refreshExpertCache(),
        window.decodeTiming?.refresh()
      ]);
      if (modelResult.status !== 'fulfilled') throw modelResult.reason;
      const response = modelResult.value;
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const report = await response.json();
      if (latest?.request !== report?.request || latest === undefined) render(report);
      latest = report;
      status.textContent = report?.total_ns ? `Latest reply #${report.request}` : 'No measurement yet';
      const link = byId('reply-link');
      if (link) link.href = report?.request ? `/dashboard/requests` : '/dashboard/requests';
      delete status.dataset.error;
    } catch {
      status.dataset.error = '';
      status.textContent = latest ? `Update failed · showing reply #${latest.request}` : 'Measurements unavailable. Try refreshing.';
    } finally {
      button.disabled = false;
    }
  }

  byId('absolute').addEventListener('change', () => render(latest));
  byId('refresh').addEventListener('click', refresh);
  refresh();
  setInterval(() => { if (!document.hidden) refresh(); }, 5000);
})();
