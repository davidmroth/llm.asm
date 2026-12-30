(() => {
  const header = document.querySelector('.site-header');
  if (!header) return;
  const panel = header.querySelector('.site-panel');
  const paths = {
    brand: 'M4 4h6v6H4z M14 4h6v6h-6z M4 14h6v6H4z M14 14h6v6h-6z',
    menu: 'M3 5h18 M3 12h18 M3 19h18',
    close: 'M5 5l14 14 M19 5 5 19',
    sun: 'M12 4V2 M12 22v-2 M4 12H2 M22 12h-2 M5.6 5.6 4.2 4.2 M19.8 19.8l-1.4-1.4 M18.4 5.6l1.4-1.4 M4.2 19.8l1.4-1.4 M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8z',
    moon: 'M20 14.5A8.5 8.5 0 1 1 9.5 4 7 7 0 0 0 20 14.5z',
    '/dashboard': 'M2 12h5l3-9 4 18 3-9h5',
    '/dashboard/requests': 'M8 5h13 M8 12h13 M8 19h13 M3 5h.1 M3 12h.1 M3 19h.1',
    '/dashboard/model': 'M3 7l9-5 9 5-9 5z M3 12l9 5 9-5 M3 17l9 5 9-5',
    '/dashboard/scorecard': 'M9 11l3 3L22 4 M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11',
    '/dashboard/metrics': 'M4 3v17h17 M9 15v-4 M14 15V5 M19 15V8'
  };

  function icon(name) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    const path = document.createElementNS(svg.namespaceURI, 'path');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    path.setAttribute('d', paths[name]);
    svg.append(path);
    return svg;
  }

  const brand = header.querySelector('strong');
  if (brand && !brand.closest('a')) {
    const home = document.createElement('a');
    home.className = 'brand';
    home.href = '/dashboard';
    brand.replaceWith(home);
    home.append(brand);
  }
  if (brand && !brand.querySelector('svg')) brand.prepend(icon('brand'));
  if (brand && !brand.querySelector('.word-asm')) {
    brand.replaceChildren(icon('brand'));
    const llm = document.createElement('span');
    llm.className = 'word-llm';
    llm.textContent = 'llm';
    const asm = document.createElement('span');
    asm.className = 'word-asm';
    asm.textContent = '.asm';
    brand.append(llm, asm);
  }

  for (const link of panel.querySelectorAll('a')) {
    if (link.pathname === location.pathname) link.setAttribute('aria-current', 'page');
    if (paths[link.pathname] && !link.querySelector('svg')) link.prepend(icon(link.pathname));
  }

  const themeButton = document.createElement('button');
  themeButton.type = 'button';
  themeButton.className = 'theme-toggle';
  const applyTheme = theme => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem('llm-asm-theme', theme);
    themeButton.replaceChildren(icon(theme === 'light' ? 'moon' : 'sun'));
    themeButton.setAttribute('aria-label', theme === 'light' ? 'Switch to dark mode' : 'Switch to light mode');
    themeButton.title = themeButton.getAttribute('aria-label');
  };
  applyTheme(document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');
  themeButton.addEventListener('click', () => {
    applyTheme(document.documentElement.dataset.theme === 'light' ? 'dark' : 'light');
  });
  header.append(themeButton);

  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'menu-toggle';
  button.setAttribute('aria-controls', panel.id);
  button.append(icon('menu'), icon('close'), 'Menu');
  panel.before(button);

  const isOpen = () => button.getAttribute('aria-expanded') === 'true';
  function setOpen(open) {
    button.setAttribute('aria-expanded', String(open));
  }
  setOpen(false);
  button.addEventListener('click', () => setOpen(!isOpen()));
  document.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || !isOpen()) return;
    setOpen(false);
    button.focus();
  });
  function closeOutside(event) {
    if (isOpen() && !button.contains(event.target) && !panel.contains(event.target) && !themeButton.contains(event.target)) setOpen(false);
  }
  document.addEventListener('click', closeOutside);
  document.addEventListener('focusin', closeOutside);
  panel.addEventListener('click', event => {
    if (event.target.closest('a')) setOpen(false);
  });
  window.matchMedia('(max-width: 960px)').addEventListener('change', () => setOpen(false));

  const NUMBER = new Intl.NumberFormat('en-US');
  function fillChrome(snapshot) {
    const view = snapshot.view || {};
    const pill = header.querySelector('#status, #engine-status');
    if (pill && view.banner) {
      pill.dataset.tone = view.banner.tone || 'neutral';
      pill.textContent = view.banner.label || '';
    }
    const modelChip = document.getElementById('model-chip');
    if (modelChip && snapshot.model) modelChip.textContent = snapshot.model;
    const ctxChip = document.getElementById('ctx-chip');
    if (ctxChip) {
      ctxChip.hidden = !view.context_label;
      if (view.context_label) ctxChip.textContent = view.context_label;
    }
    const engineChip = document.getElementById('engine-chip');
    if (engineChip) {
      const engine = snapshot.engine;
      engineChip.hidden = !engine;
      if (engine) {
        const commit = engine.release?.commit;
        const id = commit || engine.sha256;
        engineChip.replaceChildren(commit ? 'Engine' : 'SHA-256', Object.assign(document.createElement('code'), { textContent: id.slice(0, 12) }));
        engineChip.title = `${commit ? `Commit ${commit}\n` : ''}Worker SHA-256 ${engine.sha256}`;
        if (engine.release) {
          const utc = new Date(engine.release.deployed_at_s * 1000).toISOString();
          const date = document.createElement('time');
          date.dateTime = utc;
          date.textContent = `· ${utc.slice(0, 10)} UTC`;
          engineChip.title += `\nDeployed ${utc}`;
          engineChip.append(date);
        }
      }
    }
    const count = document.getElementById('requests-count');
    if (count && view.filter_counts) {
      const counts = view.filter_counts;
      count.toggleAttribute('data-issues', counts.issues > 0);
      count.textContent = counts.all === 0 ? '' : counts.issues > 0 ? `${NUMBER.format(counts.issues)} issues` : NUMBER.format(counts.all);
      count.title = counts.issues > 0 ? `${NUMBER.format(counts.issues)} issues` : `${NUMBER.format(counts.all)} requests`;
    }
  }

  if (!document.getElementById('poll-state')) {
    fetch('/dashboard/data?scope=chrome', { cache: 'no-store' })
      .then(response => response.ok ? response.json() : null)
      .then(snapshot => { if (snapshot) fillChrome(snapshot); })
      .catch(() => {});
  }
})();
