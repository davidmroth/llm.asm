(() => {
  const menu = document.querySelector('.site-menu');
  if (!menu) return;
  const summary = menu.querySelector('summary');
  const wide = window.matchMedia('(min-width: 1101px)');
  const inline = () => wide.matches;
  const mark = () => summary?.setAttribute('aria-expanded', String(menu.open));
  const showInline = () => {
    if (inline()) menu.open = true;
  };
  menu.addEventListener('toggle', () => {
    if (inline() && !menu.open) menu.open = true;
    mark();
  });
  wide.addEventListener('change', showInline);
  showInline();
  mark();
  const here = location.pathname.replace(/\/$/, '') || '/';
  for (const link of menu.querySelectorAll('a')) {
    const path = new URL(link.getAttribute('href'), location.origin).pathname.replace(/\/$/, '') || '/';
    if (path === here) link.setAttribute('aria-current', 'page');
  }
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !inline()) menu.open = false;
  });
  document.addEventListener('click', event => {
    if (!inline() && menu.open && !menu.contains(event.target)) menu.open = false;
  });
})();
