/* ============================================================
   Trades page - filtering, frequency chart, trade log
   ============================================================ */

let tradeFreqChart = null;

async function loadTrades() {
  try {
    const [summary, symbols, frequency] = await Promise.all([
      api('/api/trades/summary'),
      api('/api/trades/symbols'),
      api('/api/trades/frequency'),
    ]);

    renderTradeSummary(summary);
    populateSymbolFilter(symbols);
    renderTradeFrequency(frequency);
    await applyFilters();
  } catch (err) {
    console.error('Trades load failed:', err);
    showToast('Failed to load trades: ' + err.message, 'error');
  }
}

function renderTradeSummary(summary) {
  document.getElementById('totalTrades').textContent = summary.total_trades;
  document.getElementById('totalBuys').textContent = summary.total_buys;
  document.getElementById('totalSells').textContent = summary.total_sells;
  document.getElementById('totalFilled').textContent = summary.total_filled;
}

function populateSymbolFilter(symbols) {
  const sel = document.getElementById('filterSymbol');
  symbols.forEach(s => {
    const opt = document.createElement('option');
    opt.value = s;
    opt.textContent = s;
    sel.appendChild(opt);
  });
}

function renderTradeFrequency(data) {
  const ctx = document.getElementById('tradeFreqChart').getContext('2d');

  if (!data || data.length === 0) return;

  // Reverse so oldest is first
  const sorted = [...data].reverse();
  const labels = sorted.map(d => d.date);
  const counts = sorted.map(d => d.count);

  if (tradeFreqChart) tradeFreqChart.destroy();

  tradeFreqChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Trades',
        data: counts,
        backgroundColor: 'rgba(99, 102, 241, 0.6)',
        borderRadius: 3,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: CHART_DEFAULTS.gridColor } },
        y: {
          grid: { color: CHART_DEFAULTS.gridColor },
          ticks: { stepSize: 1 },
        },
      },
    },
  });
}

async function applyFilters() {
  const symbol = document.getElementById('filterSymbol').value;
  const side = document.getElementById('filterSide').value;

  let url = '/api/trades?limit=100';
  if (symbol) url += `&symbol=${encodeURIComponent(symbol)}`;
  if (side) url += `&side=${encodeURIComponent(side)}`;

  try {
    const trades = await api(url);
    renderTradeLog(trades);
  } catch (err) {
    showToast('Failed to filter trades: ' + err.message, 'error');
  }
}

function renderTradeLog(trades) {
  const tbody = document.getElementById('tradeLogBody');

  if (!trades || trades.length === 0) {
    tbody.innerHTML = '<tr><td colspan="9" class="text-muted" style="text-align:center;">No trades found</td></tr>';
    return;
  }

  tbody.innerHTML = trades.map(t => `
    <tr>
      <td>${t.id}</td>
      <td style="font-size: 0.7rem; color: var(--text-muted);">${esc(t.run_id)}</td>
      <td class="td-symbol">${esc(t.symbol)}</td>
      <td class="${t.side === 'buy' ? 'td-side-buy' : 'td-side-sell'}">${esc(t.side).toUpperCase()}</td>
      <td>${Number(t.qty).toFixed(0)}</td>
      <td>${esc(t.order_type)}</td>
      <td>${t.filled_price ? fmtCurrency(t.filled_price) : '--'}</td>
      <td><span class="badge ${t.status === 'filled' || t.status === 'accepted' ? 'badge-bullish' : 'badge-neutral'}">${esc(t.status)}</span></td>
      <td>${fmtTime(t.created_at)}</td>
    </tr>
  `).join('');
}

document.addEventListener('DOMContentLoaded', loadTrades);
