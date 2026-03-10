/* ============================================================
   Dashboard page - equity curve, heatmap, positions, trades
   ============================================================ */

let equityChart = null;

async function refreshDashboard() {
  try {
    const [summary, heatmap, trades] = await Promise.all([
      api('/api/portfolio/summary'),
      api('/api/decisions/heatmap'),
      api('/api/trades?limit=10'),
    ]);

    renderStats(summary);
    renderEquityCurve(summary.snapshots || []);
    renderHeatmap(heatmap);
    renderPositions(summary.positions || {});
    renderTrades(trades);

    document.getElementById('lastUpdate').textContent =
      'Updated ' + new Date().toLocaleTimeString();
  } catch (err) {
    console.error('Dashboard refresh failed:', err);
    showToast('Failed to refresh dashboard: ' + err.message, 'error');
  }
}

function renderStats(summary) {
  const acct = summary.account || {};
  document.getElementById('statEquity').textContent = fmtCurrency(acct.equity || 0);
  document.getElementById('statCash').textContent = fmtCurrency(acct.cash || 0);
  document.getElementById('statPositions').textContent = String(summary.position_count || 0);

  const plEl = document.getElementById('statPL');
  plEl.textContent = fmtCurrency(summary.total_unrealized_pl || 0);
  plEl.className = 'stat-value ' + plClass(summary.total_unrealized_pl);

  const changeEl = document.getElementById('statEquityChange');
  if (summary.daily_pl !== 0) {
    const sign = summary.daily_pl > 0 ? '+' : '';
    changeEl.textContent = sign + fmtCurrency(summary.daily_pl) + ' (' + sign + fmtPct(summary.daily_pl_pct) + ')';
    changeEl.className = 'stat-change ' + plClass(summary.daily_pl);
  } else {
    changeEl.textContent = '';
  }
}

function renderEquityCurve(snapshots) {
  const ctx = document.getElementById('equityChart').getContext('2d');

  if (snapshots.length === 0) {
    if (equityChart) equityChart.destroy();
    equityChart = null;
    return;
  }

  const labels = snapshots.map(s => {
    const d = new Date(s.created_at + 'Z');
    return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
  });
  const data = snapshots.map(s => s.total_equity);

  if (equityChart) {
    equityChart.data.labels = labels;
    equityChart.data.datasets[0].data = data;
    equityChart.update('none');
    return;
  }

  equityChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [{
        label: 'Equity',
        data,
        borderColor: '#6366f1',
        backgroundColor: 'rgba(99, 102, 241, 0.1)',
        fill: true,
        tension: 0.3,
        pointRadius: 3,
        pointBackgroundColor: '#6366f1',
        borderWidth: 2,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => fmtCurrency(ctx.parsed.y),
          },
        },
      },
      scales: {
        x: {
          grid: { color: CHART_DEFAULTS.gridColor },
          ticks: { maxTicksLimit: 10 },
        },
        y: {
          grid: { color: CHART_DEFAULTS.gridColor },
          ticks: {
            callback: v => fmtCurrency(v),
          },
        },
      },
    },
  });
}

function renderHeatmap(heatmapData) {
  const container = document.getElementById('heatmapContainer');

  if (!heatmapData || heatmapData.length === 0) {
    container.innerHTML = '<div class="empty-state"><div class="empty-text">No signal data yet</div></div>';
    return;
  }

  // Group by symbol and collect agents
  const symbols = [...new Set(heatmapData.map(d => d.symbol))];
  const agents = [...new Set(heatmapData.map(d => d.agent))];

  // Short agent names
  const shortName = (name) => {
    return name
      .replace('Agent', '')
      .replace('Quantitative', 'Quant')
      .replace('SECFiling', 'SEC')
      .replace('EarningsCall', 'Earn')
      .replace('Sentiment', 'Sent')
      .replace('PortfolioManager', 'PM')
      .replace('RiskManager', 'Risk');
  };

  const cols = agents.length + 1; // +1 for symbol column
  let html = `<div class="heatmap-grid" style="grid-template-columns: 60px repeat(${agents.length}, 1fr);">`;

  // Header row
  html += '<div class="heatmap-header"></div>';
  agents.forEach(a => {
    html += `<div class="heatmap-header">${esc(shortName(a))}</div>`;
  });

  // Data rows
  symbols.forEach(sym => {
    html += `<div class="heatmap-header" style="text-align:left; font-family: var(--font-mono);">${esc(sym)}</div>`;
    agents.forEach(agent => {
      const d = heatmapData.find(h => h.symbol === sym && h.agent === agent);
      if (d) {
        const cls = d.signal === 'BULLISH' ? 'bullish' : d.signal === 'BEARISH' ? 'bearish' : 'neutral';
        html += `<div class="heatmap-cell ${cls}" title="${d.signal} (${(d.confidence * 100).toFixed(0)}%)">${(d.confidence * 100).toFixed(0)}</div>`;
      } else {
        html += '<div class="heatmap-cell" style="color: var(--text-muted);">--</div>';
      }
    });
  });

  html += '</div>';
  container.innerHTML = html;
}

function renderPositions(positions) {
  const tbody = document.getElementById('positionsBody');
  const entries = Object.entries(positions);

  if (entries.length === 0) {
    tbody.innerHTML = '<tr><td colspan="6" class="text-muted" style="text-align:center;">No open positions</td></tr>';
    return;
  }

  tbody.innerHTML = entries.map(([sym, pos]) => `
    <tr>
      <td class="td-symbol"><a href="/analysis/${esc(sym)}">${esc(sym)}</a></td>
      <td>${Number(pos.qty).toFixed(0)}</td>
      <td>${fmtCurrency(pos.avg_entry_price)}</td>
      <td>${fmtCurrency(pos.current_price)}</td>
      <td class="${plClass(pos.unrealized_pl)}">${fmtCurrency(pos.unrealized_pl)}</td>
      <td class="${plClass(pos.unrealized_plpc)}">${fmtPct(pos.unrealized_plpc)}</td>
    </tr>
  `).join('');
}

function renderTrades(trades) {
  const tbody = document.getElementById('tradesBody');

  if (!trades || trades.length === 0) {
    tbody.innerHTML = '<tr><td colspan="5" class="text-muted" style="text-align:center;">No recent trades</td></tr>';
    return;
  }

  tbody.innerHTML = trades.map(t => `
    <tr>
      <td class="td-symbol">${esc(t.symbol)}</td>
      <td class="${t.side === 'buy' ? 'td-side-buy' : 'td-side-sell'}">${esc(t.side).toUpperCase()}</td>
      <td>${Number(t.qty).toFixed(0)}</td>
      <td><span class="badge ${t.status === 'filled' || t.status === 'accepted' ? 'badge-bullish' : 'badge-neutral'}">${esc(t.status)}</span></td>
      <td>${fmtTime(t.created_at)}</td>
    </tr>
  `).join('');
}

// Auto-refresh every 60 seconds
document.addEventListener('DOMContentLoaded', () => {
  refreshDashboard();
  setInterval(refreshDashboard, 60000);
});
