// Applied before the page paints, so a saved choice does not flash. The page is dark unless light was chosen.
(function () {
  var theme = 'dark';
  try {
    if (localStorage.getItem('manprot-theme') === 'light') theme = 'light';
  } catch (error) { /* private mode: stay dark */ }
  document.documentElement.dataset.theme = theme;
  if (location.protocol === 'manprot:') document.documentElement.dataset.desktop = '';
})();
