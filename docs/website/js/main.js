// Highlight the nav link of the section currently on screen.
(function () {
  const links = Array.from(document.querySelectorAll('.nav a.link'));
  const byId = new Map(links.map((a) => [a.getAttribute('href').slice(1), a]));
  const sections = Array.from(document.querySelectorAll('section.top[id]'));
  if (!('IntersectionObserver' in window) || sections.length === 0) return;

  const visible = new Set();
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((e) => (e.isIntersecting ? visible.add(e.target.id) : visible.delete(e.target.id)));
    const current = sections.find((s) => visible.has(s.id));
    links.forEach((a) => a.classList.remove('active'));
    if (current && byId.has(current.id)) byId.get(current.id).classList.add('active');
  }, { rootMargin: '-80px 0px -55% 0px' });

  sections.forEach((s) => observer.observe(s));
})();
