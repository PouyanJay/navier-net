
[...document.querySelectorAll('body > section')].map(s => {
  const r = s.getBoundingClientRect(); const z = r.width / 1920; let maxb = 0, maxr = 0, who = '';
  s.querySelectorAll('*').forEach(e => { if (e.closest('.foot') || e.closest('svg') && e.tagName !== 'svg') return; const b = e.getBoundingClientRect(); if (!b.width) return;
    const bb = (b.bottom - r.top) / z, rr = (b.right - r.left) / z; if (bb > maxb) { maxb = bb; who = e.className || e.tagName; } if (rr > maxr) maxr = rr; });
  return s.id + ' bottom ' + Math.round(maxb) + ' right ' + Math.round(maxr) + (maxb > 922 || maxr > 1794 ? '  <-- OVER (' + who + ')' : '');
}).join('\n')
