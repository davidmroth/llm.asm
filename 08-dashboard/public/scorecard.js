(() => {
  const ICONS = {
    passed: 'M5 12l5 5L20 7',
    failed: 'M6 6l12 12 M18 6L6 18',
    known_miss: 'M12 9v4 M12 17h.01 M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z',
    running: 'M12 3a9 9 0 1 0 9 9',
    skipped: 'M5 12h14',
    chevron: 'M9 6l6 6-6 6',
  };

  const TONES = {
    passed: 'healthy',
    failed: 'critical',
    known_miss: 'warning',
    running: 'active',
    skipped: 'neutral',
    not_run: 'neutral',
  };

  const LABELS = {
    passed: 'Passed',
    failed: 'Regression',
    known_miss: 'Known miss',
    running: 'Running',
    skipped: 'Skipped',
    not_run: 'Not run',
  };

  const state = {
    liveBoard: null,
    runs: [],
    selectedRunId: new URLSearchParams(location.search).get('run'),
    viewRun: null,
    viewPrevious: null,
    suiteFilter: 'all',
    suiteSearch: '',
    filter: 'all',
    search: '',
    expanded: new Set(),
    expandedGroups: new Set(),
    autoExpandedRunId: null,
    connState: 'connecting',
    connLabel: 'Connecting…',
    launchSuites: [],
    launching: false,
    catalogTests: [],
    selectedTestId: new URLSearchParams(location.search).get('test'),
    testStatus: '',
    followLive: !new URLSearchParams(location.search).get('run'),
    launchStartedAt: null,
    launchName: '',
  };

  const $ = id => document.getElementById(id);

  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (value == null || value === false) continue;
      if (key === 'className') node.className = value;
      else if (key === 'textContent') node.textContent = value;
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, String(value));
    }
    for (const child of children) {
      if (child != null && child !== false) node.append(child);
    }
    return node;
  }

  function svgIcon(name) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    const path = document.createElementNS(svg.namespaceURI, 'path');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    path.setAttribute('d', ICONS[name] || ICONS.skipped);
    svg.append(path);
    return svg;
  }

  function formatDuration(ms) {
    if (ms == null || Number.isNaN(ms)) return '—';
    if (ms < 1000) return `${Math.round(ms)} ms`;
    const secs = ms / 1000;
    if (secs < 60) return `${secs.toFixed(1)} s`;
    const mins = Math.floor(secs / 60);
    const rem = Math.round(secs % 60);
    return `${mins}m ${String(rem).padStart(2, '0')}s`;
  }

  function formatDateTime(ms) {
    if (!ms) return '—';
    const d = new Date(ms);
    const date = d.toLocaleDateString([], { month: 'short', day: 'numeric', year: 'numeric' });
    const time = d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    return `${date} · ${time}`;
  }

  function suiteDisplayName(item) {
    if (item.suite_name) return item.suite_name;
    if (item.name) return item.name;
    return item.suite_id || 'Test suite';
  }

  function truncateRunId(runId) {
    const id = String(runId || '');
    if (id.length <= 28) return id;
    return `${id.slice(0, 18)}…${id.slice(-6)}`;
  }

  function testDisplayName(test) {
    return test.name || test.test_id || 'Test';
  }

  function testDescription(test) {
    return (test.description || (test.details && test.details.description) || '').trim();
  }

  function triggerGroupName(suiteName, startedAtMs) {
    return `${suiteName} · ${formatDateTime(startedAtMs)}`;
  }

  function triggerGroup(test, board) {
    if (state.selectedRunId) {
      return {
        key: board.trigger_id || board.run_id || state.selectedRunId,
        name: triggerGroupName(suiteDisplayName(board), board.trigger_started_at_ms || board.started_at_ms),
        started: board.trigger_started_at_ms || board.started_at_ms || 0,
      };
    }
    if (!test.run_id || test.status === 'not_run') {
      return { key: 'not-run', name: 'Not run', started: 0 };
    }
    const suiteName = test.trigger_suite_name || test.suite_name || 'Test suite';
    return {
      key: test.trigger_id || test.run_id,
      name: triggerGroupName(suiteName, test.started_at_ms),
      started: test.started_at_ms || 0,
    };
  }

  function groupIsOpen(groupKey, items) {
    if (state.expandedGroups.has(groupKey)) return true;
    if (state.search.trim() || state.filter !== 'all') return true;
    if (items.some(test => test.test_id === state.selectedTestId)) return true;
    if (items.some(test => test.status === 'running')) return true;
    if (state.selectedRunId && liveRunActive()) return true;
    if (!liveRunActive()) return false;
    const liveId = state.liveBoard?.run_id;
    return Boolean(liveId && items.some(test => test.run_id === liveId));
  }

  function suiteStatusKey(item) {
    if (item.status === 'running') return 'running';
    if (item.status === 'failed' || (item.failed || 0) > 0) return 'failed';
    if (item.status === 'passed' && (item.known_failed || 0) > 0) return 'known_miss';
    if (item.status === 'passed') return 'passed';
    return 'skipped';
  }

  function suiteTone(item) {
    return TONES[suiteStatusKey(item)] || 'neutral';
  }

  function suiteVerdict(item) {
    const key = suiteStatusKey(item);
    if (key === 'running') return 'Running';
    if (key === 'failed') return 'Failed';
    if (key === 'known_miss') return 'Known miss';
    if (key === 'passed') return 'Passed';
    return 'Idle';
  }

  function passRate(board) {
    const decided = (board.passed || 0) + (board.failed || 0) + (board.known_failed || 0);
    if (!decided) return null;
    return Math.round(((board.passed || 0) / decided) * 1000) / 10;
  }

  function runElapsedMs(item) {
    if (item.elapsed_ms != null) return item.elapsed_ms;
    if (item.status === 'running' && item.started_at_ms) return Math.max(0, Date.now() - item.started_at_ms);
    return null;
  }

  function setLiveStatus(kind, label) {
    state.connState = kind;
    state.connLabel = label;
    $('live-status').dataset.state = kind;
    $('live-label').textContent = label;
  }

  function renderSuitesView() {
    const runs = state.runs || [];
    const latest = runs[0] || null;
    const prev = latest ? findPrevious(runs, latest) : null;

    if (latest) {
      const rate = latest.pass_rate_pct != null ? latest.pass_rate_pct : passRate(latest);
      const tone = suiteTone(latest);
      const rateEl = $('overview-rate');
      rateEl.textContent = rate == null ? '—' : `${rate.toFixed(1)}%`;
      rateEl.dataset.tone = tone;

      const verdict = $('overview-verdict');
      verdict.textContent = suiteVerdict(latest);
      verdict.dataset.tone = tone;

      renderDelta($('overview-delta'), rate, prev);

      const total = Math.max(latest.total || 0, (latest.passed || 0) + (latest.failed || 0) + (latest.known_failed || 0) + (latest.running || 0) + (latest.skipped || 0));
      $('overview-caption').textContent = `${suiteDisplayName(latest)} · ${latest.passed || 0}/${total} exact`;
      $('overview-last-run').textContent = `Last run ${formatDateTime(latest.started_at_ms || latest.finished_at_ms)}`;
    } else {
      $('overview-rate').textContent = '—';
      $('overview-rate').dataset.tone = 'neutral';
      $('overview-verdict').textContent = 'No runs yet';
      $('overview-verdict').dataset.tone = 'neutral';
      $('overview-delta').hidden = true;
      $('overview-caption').textContent = 'Run a suite to record results here';
      $('overview-last-run').textContent = 'Last run —';
    }
    $('overview-count').textContent = `Saved suites ${runs.length}`;
    const saved = $('saved-run-count');
    if (saved) saved.textContent = `${runs.length} saved run${runs.length === 1 ? '' : 's'}`;

    const activeRun = runs.find(r => r.status === 'running');
    const activeBanner = $('suites-active-banner');
    if (activeRun) {
      activeBanner.hidden = false;
      $('suites-active-name').textContent = suiteDisplayName(activeRun);
      $('suites-active-elapsed').textContent = formatDuration(runElapsedMs(activeRun));
    } else {
      activeBanner.hidden = true;
    }

    renderSparkline(runs);

    const counts = { all: runs.length, running: 0, failed: 0, known_miss: 0, passed: 0 };
    for (const run of runs) {
      const k = suiteStatusKey(run);
      if (counts[k] != null) counts[k] += 1;
    }
    $('scnt-all').textContent = `All ${counts.all}`;
    $('scnt-running').textContent = `Running ${counts.running}`;
    $('scnt-failed').textContent = `Failed ${counts.failed}`;
    $('scnt-known').textContent = `Known miss ${counts.known_miss}`;
    $('scnt-passed').textContent = `Passed ${counts.passed}`;
    $('suite-filter-select').value = state.suiteFilter;

    const q = state.suiteSearch.trim().toLowerCase();
    const visible = runs.filter(run => {
      if (state.suiteFilter !== 'all' && suiteStatusKey(run) !== state.suiteFilter) return false;
      if (!q) return true;
      const hay = `${suiteDisplayName(run)} ${run.name || ''} ${run.suite_id || ''} ${run.label || ''} ${run.engine_sha || ''} ${run.reason || ''}`.toLowerCase();
      return hay.includes(q);
    });

    const body = $('suites-body');
    if (!runs.length) {
      body.replaceChildren(
        el('div', { className: 'empty-state', textContent: 'No test suites have reported yet. Choose a suite and click Run.' }),
      );
      return;
    }
    if (!visible.length) {
      body.replaceChildren(el('div', { className: 'empty-state', textContent: 'No test suites match the current filter.' }));
      return;
    }

    const head = el('div', { className: 'suites-head' },
      el('span', { textContent: 'Suite / run' }),
      el('span', { textContent: 'Status' }),
      el('span', { textContent: 'Score' }),
      el('span', { textContent: 'Passed' }),
      el('span', { textContent: 'Duration' }),
      el('span', { textContent: 'Worker' }),
      el('span', { textContent: 'When' }),
      el('span', { textContent: '' }),
    );
    body.replaceChildren(head, ...visible.map(run => {
      const key = suiteStatusKey(run);
      const tone = TONES[key] || 'neutral';
      const rate = run.pass_rate_pct != null ? run.pass_rate_pct : passRate(run);
      const total = Math.max(run.total || 0, (run.passed || 0) + (run.failed || 0) + (run.known_failed || 0) + (run.running || 0) + (run.skipped || 0), 1);
      const breakdownParts = [`${run.passed || 0} exact`];
      if (run.failed) breakdownParts.push(`${run.failed} reg`);
      if (run.known_failed) breakdownParts.push(`${run.known_failed} known`);
      if (run.running) breakdownParts.push(`${run.running} running`);

      return el(
        'button',
        {
          type: 'button',
          className: 'suite-row',
          'data-state': key,
          onclick: () => openSuite(run.run_id),
        },
        el(
          'span',
          { className: 'suite-id-cell' },
          el('span', { className: 'suite-id-main', textContent: suiteDisplayName(run) }),
          el('span', { className: 'suite-id-sub', title: run.run_id || run.description || '', textContent: truncateRunId(run.run_id) || run.name || `${total} test${total === 1 ? '' : 's'}` }),
        ),
        el(
          'span',
          { className: 'suite-status-cell' },
          el('span', { className: 'status-badge', 'data-tone': tone }, svgIcon(key), suiteVerdict(run)),
        ),
        el(
          'span',
          { className: 'suite-score-cell', 'data-tone': tone },
          el('span', { className: 'suite-score-val', textContent: rate == null ? '—' : `${rate.toFixed(1)}%` }),
          el(
            'span',
            { className: 'suite-bar' },
            el('span', { className: 'seg seg-passed', style: `width:${((run.passed || 0) / total) * 100}%` }),
            el('span', { className: 'seg seg-known', style: `width:${((run.known_failed || 0) / total) * 100}%` }),
            el('span', { className: 'seg seg-failed', style: `width:${((run.failed || 0) / total) * 100}%` }),
            el('span', { className: 'seg seg-running', style: `width:${((run.running || 0) / total) * 100}%` }),
          ),
        ),
        el('span', { className: 'suite-breakdown', textContent: breakdownParts.join(' · ') }),
        el('span', { className: 'suite-duration', textContent: formatDuration(runElapsedMs(run)) }),
        el('span', { className: 'suite-worker' }, run.engine_sha ? el('code', { textContent: String(run.engine_sha).slice(0, 8) }) : '—'),
        el('span', { className: 'suite-date', textContent: formatDateTime(run.started_at_ms || run.finished_at_ms) }),
        el('span', { className: 'chevron suite-chev' }, svgIcon('chevron')),
      );
    }));
  }

  function renderSparkline(runs) {
    const sparkWrap = $('sparkline-wrap');
    const sparkRuns = [...runs].reverse().slice(-20);
    if (!sparkRuns.length) {
      sparkWrap.replaceChildren(el('span', { className: 'muted', textContent: 'Trend pending' }));
      return;
    }
    const w = 168;
    const h = 24;
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('class', 'sparkline');
    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    const gap = 4;
    const bw = Math.min(18, Math.max(5, Math.floor((w - (sparkRuns.length - 1) * gap) / sparkRuns.length)));
    const totalW = sparkRuns.length * bw + (sparkRuns.length - 1) * gap;
    const offsetX = Math.max(0, w - totalW);
    sparkRuns.forEach((run, idx) => {
      const rate = run.pass_rate_pct == null ? 0 : run.pass_rate_pct;
      const barH = Math.max(4, Math.round((rate / 100) * (h - 4)));
      const rect = document.createElementNS(svg.namespaceURI, 'rect');
      rect.setAttribute('x', String(offsetX + idx * (bw + gap)));
      rect.setAttribute('y', String(h - barH));
      rect.setAttribute('width', String(bw));
      rect.setAttribute('height', String(barH));
      rect.setAttribute('rx', '2');
      rect.setAttribute('class', 'spark-bar');
      const key = suiteStatusKey(run);
      const fill = key === 'running' ? '#7eb6ff'
        : key === 'failed' ? '#ff7b86'
        : key === 'known_miss' ? '#ffbe73'
        : '#5ce4bc';
      rect.setAttribute('fill', fill);
      const title = document.createElementNS(svg.namespaceURI, 'title');
      title.textContent = `${suiteDisplayName(run)}: ${rate.toFixed(1)}% · ${formatDateTime(run.started_at_ms)}`;
      rect.append(title);
      rect.addEventListener('click', () => openSuite(run.run_id));
      svg.append(rect);
    });
    sparkWrap.replaceChildren(svg);
  }

  function findPrevious(runs, current) {
    const idx = runs.findIndex(item => item.run_id === current.run_id);
    if (idx < 0) return null;
    const tail = runs.slice(idx + 1);
    return tail.find(item => item.suite_id === current.suite_id && (item.status === 'passed' || item.status === 'failed'))
      || null;
  }

  function renderDelta(node, rate, previous) {
    if (rate != null && previous && previous.pass_rate_pct != null) {
      const diff = Math.round((rate - previous.pass_rate_pct) * 10) / 10;
      node.hidden = false;
      if (diff > 0) {
        node.dataset.sentiment = 'positive';
        node.textContent = `↑ ${diff.toFixed(1)}% vs prev`;
      } else if (diff < 0) {
        node.dataset.sentiment = 'negative';
        node.textContent = `↓ ${Math.abs(diff).toFixed(1)}% vs prev`;
      } else {
        node.dataset.sentiment = 'neutral';
        node.textContent = '→ same as prev';
      }
    } else {
      node.hidden = true;
    }
  }

  function liveRunActive() {
    return Boolean(
      state.launching
      || state.launchStartedAt
      || (state.liveBoard && state.liveBoard.status === 'running'),
    );
  }

  function overlayLiveTests(tests) {
    if (!state.liveBoard || state.liveBoard.status !== 'running') return tests;
    const live = new Map((state.liveBoard.tests || []).map(test => [test.test_id, test]));
    return tests.map(test => {
      const current = live.get(test.test_id);
      if (!current) return test;
      return {
        ...test,
        status: current.status,
        reason: current.reason || test.reason,
        details: current.details || test.details,
        started_at_ms: current.started_at_ms || state.liveBoard.started_at_ms || test.started_at_ms,
        elapsed_ms: current.elapsed_ms,
        run_id: state.liveBoard.run_id,
        suite_name: suiteDisplayName(state.liveBoard),
        trigger_id: state.liveBoard.trigger_id || state.liveBoard.run_id,
        trigger_suite_name: suiteDisplayName(state.liveBoard),
      };
    });
  }

  function allTestsBoard() {
    const tests = overlayLiveTests(state.catalogTests.map(test => ({
      test_id: test.test_id,
      name: test.name,
      description: test.description,
      group: test.group || 'tests',
      group_name: test.group_name || 'Tests',
      status: test.status || 'not_run',
      reason: test.status === 'not_run' ? 'Not published yet' : null,
      run_id: test.run_id || null,
      suite_name: test.suite_name || null,
      trigger_id: test.trigger_id || null,
      trigger_suite_name: test.trigger_suite_name || null,
      started_at_ms: test.started_at_ms || null,
    })));
    const passed = tests.filter(test => test.status === 'passed').length;
    const failed = tests.filter(test => test.status === 'failed').length;
    const known = tests.filter(test => test.status === 'known_miss').length;
    const running = tests.filter(test => test.status === 'running').length;
    const skipped = tests.filter(test => test.status === 'skipped').length;
    const notRun = tests.filter(test => test.status === 'not_run').length;
    const live = liveRunActive();
    return {
      suite_id: 'all-tests',
      suite_name: 'All tests',
      description: live
        ? `Live results while ${state.launchName || suiteDisplayName(state.liveBoard || {})} is running.`
        : 'Every official test from every suite, using each test’s latest result.',
      status: live || running ? 'running' : (failed ? 'failed' : (passed || known ? 'passed' : 'idle')),
      started_at_ms: live ? (state.liveBoard?.started_at_ms || state.launchStartedAt) : null,
      passed,
      failed,
      known_failed: known,
      running: live && !running ? 1 : running,
      skipped,
      not_run: notRun,
      total: tests.length,
      tests,
    };
  }

  function runningTests(board) {
    return (board.tests || []).filter(test => test.status === 'running');
  }

  function liveBanner(board) {
    const active = runningTests(board);
    if (active.length) {
      const extra = active.length > 1 ? ` · ${active.length} tests` : '';
      return {
        suite: suiteDisplayName(state.liveBoard || board),
        test: `${testDisplayName(active[0])}${extra}`,
        elapsed: formatDuration(
          active[0].started_at_ms
            ? Math.max(0, Date.now() - active[0].started_at_ms)
            : runElapsedMs(state.liveBoard || board),
        ),
      };
    }
    if (!liveRunActive()) return null;
    const liveBoard = state.liveBoard && state.liveBoard.status === 'running' ? state.liveBoard : board;
    const finished = (liveBoard.tests || []).filter(test => test.status !== 'running' && test.status !== 'not_run');
    const latest = finished[finished.length - 1];
    const started = liveBoard.started_at_ms || state.launchStartedAt;
    const total = Math.max(liveBoard.total || 0, (liveBoard.tests || []).length);
    return {
      suite: state.launchName || suiteDisplayName(liveBoard),
      test: latest
        ? testDisplayName(latest)
        : (finished.length ? `${finished.length} / ${total} complete` : 'Starting'),
      elapsed: formatDuration(started ? Math.max(0, Date.now() - started) : 0),
    };
  }

  function liveStatusText() {
    const banner = liveBanner(state.selectedRunId && state.liveBoard ? state.liveBoard : allTestsBoard());
    if (!banner) return '';
    return `Running ${banner.suite} · ${banner.test} · ${banner.elapsed}`;
  }

  function testsNotRun(board) {
    return (board.tests || []).filter(test => test.status === 'not_run').length;
  }

  function renderDetailView() {
    const showingRun = Boolean(state.selectedRunId);
    const isLive = showingRun && state.liveBoard && state.liveBoard.run_id === state.selectedRunId;
    const board = showingRun
      ? (isLive ? state.liveBoard : (state.viewRun || {}))
      : allTestsBoard();
    const previous = showingRun
      ? (isLive ? (state.liveBoard.previous || findPrevious(state.runs, state.liveBoard)) : state.viewPrevious)
      : null;

    $('back-to-suites').hidden = !showingRun;
    $('back-to-suites').textContent = 'All tests';
    $('detail-suite-name').textContent = showingRun ? suiteDisplayName(board) : 'All tests';
    const contextParts = [];
    if (board.description) contextParts.push(board.description);
    else if (board.name && board.name !== suiteDisplayName(board)) contextParts.push(board.name);
    if (board.started_at_ms) contextParts.push(formatDateTime(board.started_at_ms));
    $('detail-context').textContent = contextParts.join(' · ') || (showingRun ? 'Saved test suite' : 'Every official test from every suite');

    const rate = passRate(board);
    const tone = suiteTone(board);
    const rateEl = $('pass-rate');
    rateEl.textContent = rate == null ? '—' : `${rate.toFixed(1)}%`;
    rateEl.dataset.tone = tone;

    const verdict = $('gate-verdict');
    const verdictKey = suiteStatusKey(board);
    const notRun = board.not_run || testsNotRun(board);
    verdict.textContent = verdictKey === 'known_miss' ? 'Gate passed · known miss'
      : verdictKey === 'failed' ? 'Gate failed'
      : verdictKey === 'passed' && notRun ? `${notRun} not run`
      : verdictKey === 'passed' ? 'Gate passed'
      : verdictKey === 'running' ? 'Running'
      : 'Idle';
    verdict.dataset.tone = verdictKey === 'passed' && notRun ? 'warning' : tone;

    renderDelta($('rate-delta'), rate, previous);

    const passed = board.passed || 0;
    const failed = board.failed || 0;
    const known = board.known_failed || 0;
    const running = board.running || 0;
    const skipped = board.skipped || 0;
    const tests = board.tests || [];
    const total = Math.max(board.total || 0, tests.length);
    const completed = passed + failed + known + skipped;

    const pending = Math.max(0, total - completed);
    $('pass-caption').textContent = total
      ? `${passed} / ${completed || total} exact${pending ? ` · ${pending} not run` : ''}${known ? ` · ${known} baseline miss${known === 1 ? '' : 'es'}` : ''}`
      : 'Waiting for tests';

    $('passed-count').textContent = String(passed);
    $('passed-count').dataset.nonzero = String(passed > 0);
    $('failed-count').textContent = String(failed);
    $('failed-count').dataset.nonzero = String(failed > 0);
    $('known-count').textContent = String(known);
    $('known-count').dataset.nonzero = String(known > 0);
    const duration = formatDuration(runElapsedMs(board));
    $('run-duration').textContent = duration === '—' ? 'n/a' : duration;
    const failCount = failed + known;
    const expand = $('toggle-failures');
    expand.disabled = failCount === 0;
    expand.textContent = failCount === 0 ? 'No failures' : (expand.textContent === 'Collapse failures' ? 'Collapse failures' : 'Expand failures');

    const denom = Math.max(total, 1);
    $('seg-passed').style.width = `${(passed / denom) * 100}%`;
    $('seg-known').style.width = `${(known / denom) * 100}%`;
    $('seg-failed').style.width = `${(failed / denom) * 100}%`;
    $('seg-running').style.width = `${(running / denom) * 100}%`;
    $('seg-skipped').style.width = `${(skipped / denom) * 100}%`;

    const pct = total ? Math.round((completed / total) * 100) : 0;
    $('progress-track').setAttribute('aria-valuenow', String(pct));
    $('completion-text').textContent = `${completed} / ${total} complete · ${pct}%`;

    const engineMeta = $('engine-meta');
    engineMeta.replaceChildren();
    if (board.engine_sha) engineMeta.append('Worker ', el('code', { textContent: board.engine_sha }));
    if (board.started_at_ms) {
      if (board.engine_sha) engineMeta.append(' · ');
      engineMeta.append(formatDateTime(board.started_at_ms));
    }

    const live = liveBanner(board);
    const banner = $('active-banner');
    if (live) {
      banner.hidden = false;
      $('active-suite-name').textContent = live.suite;
      $('active-test-name').textContent = live.test;
      $('active-elapsed').textContent = live.elapsed;
    } else {
      banner.hidden = true;
    }
    if (liveRunActive()) setRunStatus(liveStatusText());

    renderResults(board);
  }

  function hasDetails(test) {
    const details = test.details || {};
    return Boolean(
      testDescription(test) || test.reason || details.diff || details.error || details.attempts != null
      || details.completion_tokens != null || details.failure_class || details.known_miss
    );
  }

  function summaryText(test) {
    const details = test.details || {};
    if (test.status === 'passed') {
      const parts = [];
      if (test.reason && test.reason !== 'Exact match') parts.push(test.reason);
      if (details.attempts > 1) parts.push(`${details.attempts} attempts`);
      return parts.join(' · ');
    }
    if (details.diff) {
      return `Line ${details.diff.line}: expected ${details.diff.expected} → got ${details.diff.actual}`;
    }
    if (test.status === 'running') return 'In progress…';
    if (test.status === 'not_run') return 'Not published yet';
    return test.reason || details.error || '—';
  }

  function renderDetail(test) {
    const details = test.details || {};
    const chips = [];
    if (details.failure_class) chips.push(el('span', { className: 'detail-chip' }, 'Class', el('strong', { textContent: details.failure_class })));
    if (details.known_miss) chips.push(el('span', { className: 'detail-chip' }, 'Baseline', el('strong', { textContent: 'Known miss' })));
    if (details.attempts != null) chips.push(el('span', { className: 'detail-chip' }, 'Attempts', el('strong', { textContent: String(details.attempts) })));
    if (details.completion_tokens != null) chips.push(el('span', { className: 'detail-chip' }, 'Output', el('strong', { textContent: `${details.completion_tokens} tok` })));
    if (details.prompt_tokens != null) chips.push(el('span', { className: 'detail-chip' }, 'Prompt', el('strong', { textContent: `${details.prompt_tokens} tok` })));

    const items = [];
    const description = testDescription(test);
    if (description) {
      items.push(el('p', { className: 'test-description', textContent: description }));
    }
    if (chips.length) items.push(el('div', { className: 'detail-chips' }, ...chips));
    if (details.diff) {
      items.push(
        el(
          'div',
          { className: 'diff-box' },
          el('div', { className: 'diff-head', textContent: `Line ${details.diff.line ?? '?'}` }),
          el('div', { className: 'diff-line diff-expected', textContent: `- expected: ${details.diff.expected ?? ''}` }),
          el('div', { className: 'diff-line diff-actual', textContent: `+ actual:   ${details.diff.actual ?? ''}` }),
        ),
      );
    }
    if (details.error) {
      items.push(el('div', { className: 'reason-raw', textContent: details.error }));
    } else if (test.reason && !details.diff) {
      items.push(el('div', { className: 'reason-raw', textContent: test.reason }));
    }
    return el('div', { className: 'test-detail' }, el('div', { className: 'detail-grid' }, ...items));
  }

  function renderResults(board) {
    const tests = board.tests || [];
    $('cnt-all').textContent = `All ${tests.length}`;
    $('cnt-failed').textContent = `Regressions ${board.failed || 0}`;
    $('cnt-known').textContent = `Known misses ${board.known_failed || 0}`;
    $('cnt-running').textContent = `Running ${board.running || 0}`;
    $('cnt-passed').textContent = `Passed ${board.passed || 0}`;
    $('cnt-skipped').textContent = `Skipped ${board.skipped || 0}`;
    $('cnt-not-run').textContent = `Not run ${board.not_run || tests.filter(test => test.status === 'not_run').length}`;
    $('filter-select').value = state.filter;

    if (board.run_id && state.autoExpandedRunId !== board.run_id) {
      state.autoExpandedRunId = board.run_id;
      for (const test of tests) {
        if (test.status === 'failed') state.expanded.add(test.test_id);
      }
    }

    const query = state.search.trim().toLowerCase();
    const visible = tests.filter(test => {
      if (state.filter !== 'all' && test.status !== state.filter) return false;
      if (!query) return true;
      const hay = `${testDisplayName(test)} ${test.test_id || ''} ${test.group || ''} ${test.group_name || ''} ${testDescription(test)} ${test.reason || ''}`.toLowerCase();
      return hay.includes(query);
    });

    const body = $('results-body');
    if (!tests.length) {
      body.replaceChildren(el('div', { className: 'empty-state', textContent: 'No tests reported for this suite yet.' }));
      return;
    }
    if (!visible.length) {
      body.replaceChildren(el('div', { className: 'empty-state', textContent: 'No tests match the current filter.' }));
      return;
    }

    const maxMs = Math.max(
      1,
      ...tests.map(t => t.elapsed_ms != null ? t.elapsed_ms : (t.status === 'running' && t.started_at_ms ? Date.now() - t.started_at_ms : 0)),
    );

    const groups = new Map();
    for (const test of visible) {
      const trigger = triggerGroup(test, board);
      if (!groups.has(trigger.key)) {
        groups.set(trigger.key, { key: trigger.key, name: trigger.name, started: trigger.started, items: [] });
      }
      groups.get(trigger.key).items.push(test);
    }
    const orderedGroups = [...groups.values()].sort((left, right) => right.started - left.started);

    const sections = [];
    for (const group of orderedGroups) {
      const items = group.items;
      const open = groupIsOpen(group.key, items);
      const gPassed = items.filter(t => t.status === 'passed').length;
      const gFailed = items.filter(t => t.status === 'failed').length;
      const gKnown = items.filter(t => t.status === 'known_miss').length;
      const gDecided = gPassed + gFailed + gKnown;
      const gPct = gDecided ? Math.round((gPassed / gDecided) * 100) : 0;

      const rows = !open ? [] : items.map(test => {
        const expandable = hasDetails(test);
        const isOpen = expandable && state.expanded.has(test.test_id);
        const tone = TONES[test.status] || 'neutral';
        const liveMs = test.elapsed_ms != null
          ? test.elapsed_ms
          : (test.status === 'running' && test.started_at_ms ? Math.max(0, Date.now() - test.started_at_ms) : null);
        const barPct = liveMs == null ? 0 : Math.min(100, Math.round((liveMs / maxMs) * 100));
        const durationMissing = liveMs == null;

        const main = el(
          'button',
          {
            type: 'button',
            className: 'test-main',
            'data-expandable': String(expandable),
            'aria-expanded': expandable ? String(isOpen) : null,
            onclick: () => {
              if (!expandable) return;
              if (state.expanded.has(test.test_id)) state.expanded.delete(test.test_id);
              else state.expanded.add(test.test_id);
              render();
            },
          },
          el('span', { className: 'status-badge', 'data-tone': tone }, svgIcon(test.status), LABELS[test.status] || test.status),
          el('span', { className: 'test-name', textContent: testDisplayName(test) }),
          el('span', { className: 'test-summary', textContent: summaryText(test) }),
          el(
            'span',
            { className: 'dur-cell', 'data-tone': tone, 'data-empty': String(durationMissing) },
            durationMissing ? null : el('span', { className: 'dur-bar-track' }, el('span', { className: 'dur-bar', style: `width:${barPct}%` })),
            el('span', { className: 'dur-text', textContent: durationMissing ? '' : formatDuration(liveMs) }),
          ),
          el('span', { className: 'chevron' }, expandable ? svgIcon('chevron') : null),
        );

        return el(
          'div',
          {
            className: 'test-row',
            'data-status': test.status,
            'data-test-id': test.test_id,
            'data-focus': String(state.selectedTestId === test.test_id),
          },
          main,
          isOpen ? renderDetail(test) : null,
        );
      });

      sections.push(
        el(
          'div',
          { className: 'group-section' },
          el(
            'button',
            {
              type: 'button',
              className: 'group-head',
              'aria-expanded': String(open),
              onclick: () => {
                if (state.expandedGroups.has(group.key)) state.expandedGroups.delete(group.key);
                else state.expandedGroups.add(group.key);
                render();
              },
            },
            el('span', { className: 'group-chevron' }, svgIcon('chevron')),
            el('span', { className: 'group-name', textContent: group.name }),
            el(
              'div',
              { className: 'group-meta' },
              el('span', { textContent: `${gPassed}/${items.length} passed${gDecided ? ` · ${gPct}%` : ''}` }),
              el(
                'div',
                { className: 'mini-track' },
                el('div', { className: 'seg seg-passed', style: `width:${(gPassed / items.length) * 100}%` }),
                el('div', { className: 'seg seg-known', style: `width:${(gKnown / items.length) * 100}%` }),
                el('div', { className: 'seg seg-failed', style: `width:${(gFailed / items.length) * 100}%` }),
              ),
            ),
          ),
          ...rows,
        ),
      );
    }
    body.replaceChildren(...sections);
    focusSelectedTest();
  }

  function focusSelectedTest() {
    if (!state.selectedTestId) return;
    const row = document.querySelector(`[data-test-id="${CSS.escape(state.selectedTestId)}"]`);
    if (row) row.scrollIntoView({ block: 'center' });
  }

  function render() {
    const showingRun = Boolean(state.selectedRunId);
    $('suites-view').hidden = showingRun;
    $('suites-disclosure').hidden = showingRun;
    $('detail-view').hidden = false;
    $('suites-subtitle').textContent = showingRun
      ? 'One saved suite run. Use the back button to return to All tests.'
      : (liveRunActive()
        ? 'Live results for the suite that is running now.'
        : 'Latest result for every official test.');
    renderDetailView();
    if (!showingRun) renderSuitesView();
  }

  function followLiveRun() {
    if (!state.followLive) return;
    if (!state.liveBoard || state.liveBoard.status !== 'running' || !state.liveBoard.run_id) return;
    if (state.selectedRunId === state.liveBoard.run_id) return;
    openSuite(state.liveBoard.run_id, true);
  }

  async function openSuite(runId, pushHistory = true) {
    state.selectedRunId = runId;
    state.filter = 'all';
    state.search = '';
    $('search-input').value = '';
    state.expanded.clear();
    state.autoExpandedRunId = null;
    if (state.selectedTestId) state.expanded.add(state.selectedTestId);
    if (pushHistory) {
      const url = new URL(location.href);
      url.searchParams.set('run', runId);
      if (state.selectedTestId) url.searchParams.set('test', state.selectedTestId);
      else url.searchParams.delete('test');
      history.pushState({ run: runId, test: state.selectedTestId }, '', url);
    }
    if (state.liveBoard && state.liveBoard.run_id === runId) {
      state.viewRun = state.liveBoard;
      state.viewPrevious = state.liveBoard.previous || null;
      render();
      return;
    }
    render();
    try {
      const response = await fetch(`/dashboard/scorecard/runs/${encodeURIComponent(runId)}`);
      if (!response.ok) return;
      const payload = await response.json();
      if (state.selectedRunId !== runId) return;
      state.viewRun = payload.run;
      state.viewPrevious = payload.previous || null;
      render();
    } catch {
      // Keep the view empty if fetch fails.
    }
  }

  function closeSuite(pushHistory = true) {
    state.followLive = false;
    state.selectedRunId = null;
    state.viewRun = null;
    state.viewPrevious = null;
    state.expanded.clear();
    state.autoExpandedRunId = null;
    if (pushHistory) {
      const url = new URL(location.href);
      url.searchParams.delete('run');
      if (state.selectedTestId) url.searchParams.set('test', state.selectedTestId);
      else url.searchParams.delete('test');
      history.pushState({ test: state.selectedTestId }, '', url);
    }
    render();
  }

  function showAllTests(pushHistory = true) {
    state.followLive = false;
    state.selectedRunId = null;
    state.viewRun = null;
    state.viewPrevious = null;
    state.selectedTestId = null;
    state.testStatus = '';
    if (pushHistory) {
      const url = new URL(location.href);
      url.searchParams.delete('run');
      url.searchParams.delete('test');
      history.pushState({}, '', url);
    }
    render();
  }

  function applyPayload(payload) {
    if (!payload) return;
    const snapshot = payload.snapshot || payload;
    if (snapshot && snapshot.run_id) {
      state.liveBoard = { ...snapshot, previous: payload.previous || state.liveBoard?.previous || null };
      if (state.selectedRunId === snapshot.run_id) {
        state.viewRun = state.liveBoard;
        state.viewPrevious = state.liveBoard.previous;
      }
    }
    if (Array.isArray(payload.runs)) {
      state.runs = payload.runs;
    }
    if (snapshot && snapshot.status === 'running') {
      followLiveRun();
    }
    render();
    renderLaunchSuites();
    if (snapshot && snapshot.status && snapshot.status !== 'running') {
      state.launchStartedAt = null;
      if (!state.launching) setRunStatus('');
      loadCatalogTests();
    }
  }

  function connect() {
    const protocol = location.protocol === 'https:' ? 'wss' : 'ws';
    const socket = new WebSocket(`${protocol}://${location.host}/dashboard/scorecard/ws`);
    socket.addEventListener('open', () => setLiveStatus('live', 'Live'));
    socket.addEventListener('message', event => {
      try {
        applyPayload(JSON.parse(event.data));
      } catch {
        // Ignore malformed frame.
      }
    });
    socket.addEventListener('close', () => {
      setLiveStatus('reconnecting', 'Reconnecting…');
      setTimeout(connect, 1200);
    });
    socket.addEventListener('error', () => socket.close());
  }

  function setRunStatus(text) {
    const node = $('run-suite-status');
    node.textContent = text || '';
    node.dataset.running = String(Boolean(text) && liveRunActive());
  }

  function renderLaunchSuites() {
    const select = $('suite-select');
    const selected = select.value;
    select.replaceChildren(
      ...state.launchSuites.map(suite => el('option', { value: suite.suite_id, textContent: suite.name })),
    );
    if (state.launchSuites.some(suite => suite.suite_id === selected)) {
      select.value = selected;
    } else if (state.launchSuites.some(suite => suite.suite_id === 'all-tests')) {
      select.value = 'all-tests';
    }
    const busy = state.launching || state.runs.some(run => run.status === 'running');
    $('run-suite').disabled = busy || state.launchSuites.length === 0;
  }

  async function loadCatalogTests() {
    try {
      const response = await fetch('/dashboard/scorecard/tests');
      if (!response.ok) return;
      const payload = await response.json();
      state.catalogTests = Array.isArray(payload.tests) ? payload.tests : [];
      render();
    } catch {
      setRunStatus('Could not load official tests');
    }
  }

  async function loadLaunchSuites() {
    try {
      const response = await fetch('/dashboard/scorecard/suites');
      if (!response.ok) return;
      const payload = await response.json();
      state.launchSuites = Array.isArray(payload.suites) ? payload.suites : [];
      renderLaunchSuites();
    } catch {
      setRunStatus('Could not load runnable suites');
    }
  }

  async function runSelectedSuite(event) {
    event.preventDefault();
    const suiteId = $('suite-select').value;
    if (!suiteId || state.launching) return;
    state.launching = true;
    state.followLive = true;
    state.launchStartedAt = Date.now();
    state.launchName = $('suite-select').selectedOptions[0]?.textContent || suiteId;
    renderLaunchSuites();
    setRunStatus(`Starting ${state.launchName}…`);
    render();
    try {
      const response = await fetch('/dashboard/scorecard/launch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ suite_id: suiteId }),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        state.launchStartedAt = null;
        setRunStatus(payload.error || payload.message || 'Could not start the suite');
        return;
      }
      setRunStatus(`Running ${payload.name || state.launchName}`);
      await refreshLiveBoard();
    } catch {
      state.launchStartedAt = null;
      setRunStatus('Could not start the suite');
    } finally {
      state.launching = false;
      renderLaunchSuites();
      render();
    }
  }

  async function refreshLiveBoard() {
    try {
      const response = await fetch('/dashboard/scorecard/data');
      if (!response.ok) return;
      applyPayload(await response.json());
    } catch {
      // The websocket will retry if this fetch misses the first event.
    }
  }

  $('back-to-suites').addEventListener('click', () => closeSuite(true));
  $('run-suite-form').addEventListener('submit', runSelectedSuite);

  $('suite-filter-select').addEventListener('change', event => {
    state.suiteFilter = event.target.value;
    renderSuitesView();
  });

  $('suite-search').addEventListener('input', event => {
    state.suiteSearch = event.target.value;
    renderSuitesView();
  });

  $('filter-select').addEventListener('change', event => {
    state.filter = event.target.value;
    renderDetailView();
  });

  $('search-input').addEventListener('input', event => {
    state.search = event.target.value;
    renderDetailView();
  });

  $('toggle-failures').addEventListener('click', () => {
    const showingRun = Boolean(state.selectedRunId);
    const isLive = showingRun && state.liveBoard && state.liveBoard.run_id === state.selectedRunId;
    const board = showingRun ? (isLive ? state.liveBoard : (state.viewRun || {})) : allTestsBoard();
    const failIds = (board.tests || []).filter(t => t.status === 'failed' || t.status === 'known_miss').map(t => t.test_id);
    const allOpen = failIds.length > 0 && failIds.every(id => state.expanded.has(id));
    if (allOpen) {
      failIds.forEach(id => state.expanded.delete(id));
      $('toggle-failures').textContent = 'Expand failures';
    } else {
      failIds.forEach(id => state.expanded.add(id));
      for (const test of board.tests || []) {
        if (failIds.includes(test.test_id)) state.expandedGroups.add(triggerGroup(test, board).key);
      }
      $('toggle-failures').textContent = 'Collapse failures';
    }
    renderDetailView();
  });

  window.addEventListener('popstate', () => {
    const params = new URLSearchParams(location.search);
    const runId = params.get('run');
    state.selectedTestId = params.get('test');
    if (runId) openSuite(runId, false);
    else showAllTests(false);
  });

  setInterval(() => {
    if (liveRunActive() || state.runs.some(r => r.status === 'running')) render();
  }, 1000);

  fetch('/dashboard/scorecard/data')
    .then(response => response.json())
    .then(payload => {
      applyPayload(payload);
      if (state.selectedRunId && !state.selectedTestId) openSuite(state.selectedRunId, false);
      else if (state.followLive) followLiveRun();
      else render();
    })
    .catch(() => setLiveStatus('offline', 'Offline'));
  loadLaunchSuites();
  loadCatalogTests();
  connect();
})();
