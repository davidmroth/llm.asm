(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const labels = ['Drive wait (est.)', 'Memory copy', 'Copy to GPU', 'Specialist math', 'Card wait'];
  const number = value => value.toLocaleString('en-US');
  const percent = (part, total) => total ? `${Math.round(1000 * part / total) / 10}%` : '—';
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
    const stack = element('div', null, 'stack');
    const legend = element('div', null, 'legend');
    combined.stages.forEach((ns, index) => {
      const tag = element('span', labels[index], `s${index}`);
      tag.append(element('b', display(ns, total)));
      tag.title = duration(ns);
      legend.append(tag);
      stack.append(fill(ns, total, `s${index}`));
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
      row.title = duration(ns);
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
    byId('distinct').textContent = `${number(heat.distinct)} of ${number(heat.catalog)} specialists picked · ${number(heat.picks)} total picks`;
    byId('counts').replaceChildren(...heat.groups.map(group =>
      element('li', `${number(group.specialists)} specialists handled ${number(group.picks)} picks`)));
  }

  function render(report) {
    const hasTime = Boolean(report?.total_ns);
    byId('empty').hidden = hasTime;
    byId('report').hidden = !hasTime;
    if (!hasTime) return;
    overview(report);
    byId('cards').replaceChildren(...[0, 1].map(index => cardColumn(index, report)));
    coverage(report.heat);
  }

  async function refresh() {
    const button = byId('refresh');
    const status = byId('status');
    if (button.disabled) return;
    button.disabled = true;
    try {
      const response = await fetch('/dashboard/model/data', {cache: 'no-store', signal: AbortSignal.timeout(8000)});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const report = await response.json();
      if (latest?.request !== report?.request || latest === undefined) render(report);
      latest = report;
      status.textContent = report?.total_ns ? `Latest reply #${report.request}` : 'No measurement yet';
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
