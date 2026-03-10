/* ============================================================
   AI Hedge Fund Dashboard - Shared utilities
   ============================================================ */

/** Fetch JSON from an API endpoint. */
async function api(url, options = {}) {
  const resp = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`${resp.status}: ${text}`);
  }
  return resp.json();
}

/** Escape HTML to prevent XSS. */
function esc(str) {
  if (str === null || str === undefined) return '';
  const d = document.createElement('div');
  d.textContent = String(str);
  return d.innerHTML;
}

/** Format a number as USD currency. */
function fmtCurrency(v) {
  const n = Number(v);
  if (isNaN(n)) return '$0.00';
  if (Math.abs(n) >= 1e6) return '$' + (n / 1e6).toFixed(2) + 'M';
  if (Math.abs(n) >= 1e3) return '$' + (n / 1e3).toFixed(2) + 'K';
  return '$' + n.toFixed(2);
}

/** Format a decimal as percentage. */
function fmtPct(v, decimals = 2) {
  const n = Number(v);
  if (isNaN(n)) return '0.00%';
  return (n * 100).toFixed(decimals) + '%';
}

/** Get CSS class for a P&L value. */
function plClass(v) {
  const n = Number(v);
  if (n > 0) return 'text-bullish';
  if (n < 0) return 'text-bearish';
  return 'text-muted';
}

/** Get signal badge HTML. */
function signalBadge(signal) {
  const s = String(signal).toUpperCase();
  const cls = s === 'BULLISH' ? 'badge-bullish' : s === 'BEARISH' ? 'badge-bearish' : 'badge-neutral';
  return `<span class="badge ${cls}">${esc(s)}</span>`;
}

/** Get signal color hex. */
function signalColor(signal) {
  const s = String(signal).toUpperCase();
  if (s === 'BULLISH') return '#00d4aa';
  if (s === 'BEARISH') return '#ff4757';
  return '#ffa502';
}

/** Format a datetime string to short local format. */
function fmtTime(dt) {
  if (!dt) return '--';
  const d = new Date(dt + 'Z'); // SQLite stores UTC
  return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' }) +
    ' ' + d.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' });
}

/** Show a toast notification. */
function showToast(message, type = 'info') {
  const container = document.getElementById('toastContainer');
  if (!container) return;
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transition = 'opacity 0.3s';
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}

/** Common Chart.js defaults for dark theme. */
const CHART_DEFAULTS = {
  backgroundColor: 'transparent',
  borderColor: '#6366f1',
  color: '#94a3b8',
  gridColor: 'rgba(30, 41, 59, 0.5)',
  font: { family: "'JetBrains Mono', monospace" },
};

function applyChartDefaults() {
  Chart.defaults.color = CHART_DEFAULTS.color;
  Chart.defaults.font.family = CHART_DEFAULTS.font.family;
  Chart.defaults.font.size = 11;
  Chart.defaults.plugins.legend.labels.boxWidth = 12;
  Chart.defaults.plugins.legend.labels.padding = 16;
}

// Apply chart defaults on load
if (typeof Chart !== 'undefined') {
  applyChartDefaults();
}
