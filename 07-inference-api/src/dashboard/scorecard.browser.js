(() => {
  const live = document.getElementById('live-status');
  const rows = document.getElementById('score-rows');

  function text(id, value) {
    document.getElementById(id).textContent = value;
  }

  function elapsed(ms) {
    if (ms == null) return '—';
    return `${(ms / 1000).toFixed(1)} s`;
  }

  function render(snapshot) {
    const board = snapshot || {};
    text('suite-id', board.suite_id || '—');
    text('run-id', board.run_id || '—');
    text('run-status', board.status || 'idle');
    text('passed-count', String(board.passed || 0));
    text('failed-count', String(board.failed || 0));
    text('running-count', String(board.running || 0));
    const tests = board.tests || [];
    if (!tests.length) {
      rows.innerHTML = '<tr class="empty"><td colspan="4">No tests have reported yet.</td></tr>';
      return;
    }
    rows.replaceChildren(...tests.map(test => {
      const tr = document.createElement('tr');
      tr.dataset.status = test.status || '';
      const name = document.createElement('td');
      name.textContent = test.name || test.test_id;
      const status = document.createElement('td');
      status.className = `status-${test.status || 'running'}`;
      status.textContent = test.status || 'running';
      const time = document.createElement('td');
      time.textContent = elapsed(test.elapsed_ms);
      const why = document.createElement('td');
      why.className = 'why';
      why.textContent = test.reason || (test.status === 'passed' ? 'Passed' : '—');
      tr.append(name, status, time, why);
      return tr;
    }));
  }

  function connect() {
    const protocol = location.protocol === 'https:' ? 'wss' : 'ws';
    const socket = new WebSocket(`${protocol}://${location.host}/dashboard/scorecard/ws`);
    socket.addEventListener('open', () => {
      live.textContent = 'Live';
    });
    socket.addEventListener('message', event => {
      const payload = JSON.parse(event.data);
      if (payload.snapshot) render(payload.snapshot);
    });
    socket.addEventListener('close', () => {
      live.textContent = 'Reconnecting…';
      setTimeout(connect, 1000);
    });
    socket.addEventListener('error', () => socket.close());
  }

  fetch('/dashboard/scorecard/data')
    .then(response => response.json())
    .then(render)
    .catch(() => {});
  connect();
})();
