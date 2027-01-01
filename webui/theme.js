// Applied before the page paints, so a saved choice does not flash. The page is dark unless light or the system's own look was chosen.
(function () {
  var root = document.documentElement;
  var choice = 'dark';
  try {
    choice = localStorage.getItem('manprot-theme') || 'dark';
  } catch (error) { /* private mode: stay dark */ }
  root.dataset.choice = choice;
  root.dataset.theme = choice === 'light' || (choice === 'system' && matchMedia('(prefers-color-scheme: light)').matches) ? 'light' : 'dark';
  if (location.protocol === 'manprot:') root.dataset.desktop = '';
})();
