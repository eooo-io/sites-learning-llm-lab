(() => {
  const key = 'llm-lab-theme';
  const root = document.documentElement;

  function applyTheme(dark) {
    const changed = root.classList.contains('dark') !== dark;
    root.classList.toggle('dark', dark);
    document.querySelector('meta[name="theme-color"]').content = dark ? '#1a1522' : '#f7f6fb';
    document.getElementById('mode')?.setAttribute('aria-pressed', String(dark));
    if (changed) window.dispatchEvent(new Event('themechange'));
  }

  // Apply the saved choice before the stylesheets load.
  function restoreTheme() {
    try {
      applyTheme(localStorage.getItem(key) !== 'light');
    } catch {
      // Keep the current theme if storage is unavailable.
    }
  }
  restoreTheme();
  window.addEventListener('pageshow', event => {
    if (event.persisted) restoreTheme();
  });
  window.addEventListener('storage', event => {
    if (event.key === key || event.key === null) restoreTheme();
  });

  document.addEventListener('DOMContentLoaded', () => {
    const button = document.getElementById('mode');
    button.setAttribute('aria-pressed', String(root.classList.contains('dark')));
    button.addEventListener('click', () => {
      const dark = !root.classList.contains('dark');
      applyTheme(dark);
      try {
        localStorage.setItem(key, dark ? 'dark' : 'light');
      } catch {
        // The current page still switches when storage is unavailable.
      }
    });
  });
})();
