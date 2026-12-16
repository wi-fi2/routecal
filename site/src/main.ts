import './style.css';

// The explorer is the only interactive. Load its code and data when it scrolls into view.
const host = document.getElementById('explorer');
if (host) {
  const start = () => {
    import('./explorer').then((m) => m.mount(host)).catch(() => {
      host.innerHTML = '<p class="loading">The explorer could not load. The same numbers are in the tables under Results.</p>';
    });
  };
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { io.disconnect(); start(); }
    }, { rootMargin: '300px 0px' });
    io.observe(host);
  } else start();
}
