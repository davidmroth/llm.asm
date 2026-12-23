(() => {
  const header = document.querySelector('.site-header');
  const panel = header.querySelector('.site-panel');
  const paths = {
    brand: 'M4 4h6v6H4z M14 4h6v6h-6z M4 14h6v6H4z M14 14h6v6h-6z',
    menu: 'M3 5h18 M3 12h18 M3 19h18',
    close: 'M5 5l14 14 M19 5 5 19',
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

  header.querySelector('strong').prepend(icon('brand'));
  for (const link of panel.querySelectorAll('a')) {
    if (link.pathname === location.pathname) link.setAttribute('aria-current', 'page');
    if (paths[link.pathname]) link.prepend(icon(link.pathname));
  }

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
    if (isOpen() && !button.contains(event.target) && !panel.contains(event.target)) setOpen(false);
  }
  document.addEventListener('click', closeOutside);
  document.addEventListener('focusin', closeOutside);
  panel.addEventListener('click', event => {
    if (event.target.closest('a')) setOpen(false);
  });
  window.matchMedia('(max-width: 960px)').addEventListener('change', () => setOpen(false));
})();
