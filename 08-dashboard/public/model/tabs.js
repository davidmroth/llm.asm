// Switches between the panels of "Inside the model" and remembers the choice in the URL.
(() => {
  'use strict';
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const STEPS = {ArrowRight: i => i + 1, ArrowLeft: i => i - 1, Home: () => 0, End: () => tabs.length - 1};

  function select(chosen) {
    for (const tab of tabs) {
      const active = tab === chosen;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      document.getElementById(tab.getAttribute('aria-controls')).hidden = !active;
    }
  }

  function choose(tab) {
    select(tab);
    history.replaceState(null, '', `#${tab.dataset.tab}`);
  }

  const fromUrl = () => tabs.find(tab => `#${tab.dataset.tab}` === location.hash) || tabs[0];

  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => choose(tab));
    tab.addEventListener('keydown', event => {
      const step = STEPS[event.key];
      if (!step) return;
      event.preventDefault();
      const next = tabs[(step(index) + tabs.length) % tabs.length];
      choose(next);
      next.focus();
    });
  });
  window.addEventListener('hashchange', () => select(fromUrl()));
  select(fromUrl());
})();
