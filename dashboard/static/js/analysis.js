/* ============================================================
   Analysis page - agent cards with SVG gauges, signal history
   ============================================================ */

let signalHistoryChart = null;

async function loadAnalysis() {
  try {
    const [decisions, history] = await Promise.all([
      api(`/api/decisions/${ANALYSIS_SYMBOL}`),
      api(`/api/decisions/${ANALYSIS_SYMBOL}/history?limit=50`),
    ]);

    renderAgentCards(decisions);
    renderSignalHistory(history);
  } catch (err) {
    console.error('Analysis load failed:', err);
    showToast('Failed to load analysis: ' + err.message, 'error');
  }
}

function renderAgentCards(decisions) {
  const grid = document.getElementById('agentCardsGrid');

  if (!decisions || decisions.length === 0) {
    grid.innerHTML = `
      <div class="empty-state" style="grid-column: 1 / -1;">
        <div class="empty-icon">&#128269;</div>
        <div class="empty-text">No agent decisions found for ${esc(ANALYSIS_SYMBOL)}</div>
      </div>
    `;
    return;
  }

  grid.innerHTML = decisions.map((d, i) => {
    const color = signalColor(d.signal);
    const pct = Math.round(d.confidence * 100);
    const gaugeId = `gauge-${i}`;

    return `
      <div class="agent-card">
        <div class="agent-card-header">
          <span class="agent-name">${esc(formatAgentName(d.agent_name))}</span>
          ${signalBadge(d.signal)}
        </div>
        <div class="gauge-container">
          ${svgGauge(gaugeId, pct, color)}
        </div>
        <div style="margin-top: 0.75rem;">
          <button class="accordion-toggle" onclick="toggleAccordion(this)">
            <span>Reasoning</span>
            <span>&#9660;</span>
          </button>
          <div class="accordion-content">
            <div class="accordion-body">${esc(d.reasoning || 'No reasoning provided.')}</div>
          </div>
        </div>
      </div>
    `;
  }).join('');
}

function svgGauge(id, pct, color) {
  const radius = 50;
  const stroke = 8;
  const cx = 60;
  const cy = 60;
  const circumference = Math.PI * radius; // semi-circle
  const offset = circumference - (pct / 100) * circumference;

  return `
    <svg width="120" height="75" viewBox="0 0 120 75">
      <!-- Background arc -->
      <path d="M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}"
            fill="none" stroke="#1e293b" stroke-width="${stroke}" stroke-linecap="round"/>
      <!-- Value arc -->
      <path d="M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}"
            fill="none" stroke="${color}" stroke-width="${stroke}" stroke-linecap="round"
            stroke-dasharray="${circumference}" stroke-dashoffset="${offset}"
            style="transition: stroke-dashoffset 0.8s ease;"/>
      <!-- Center text -->
      <text x="${cx}" y="${cy - 8}" text-anchor="middle" class="gauge-label" style="font-size: 18px;">${pct}%</text>
      <text x="${cx}" y="${cy + 6}" text-anchor="middle" class="gauge-sublabel">confidence</text>
    </svg>
  `;
}

function toggleAccordion(btn) {
  const content = btn.nextElementSibling;
  content.classList.toggle('open');
  const arrow = btn.querySelector('span:last-child');
  arrow.textContent = content.classList.contains('open') ? '\u25B2' : '\u25BC';
}

function formatAgentName(name) {
  return name
    .replace('Agent', '')
    .replace(/([A-Z])/g, ' $1')
    .trim();
}

function renderSignalHistory(history) {
  const ctx = document.getElementById('signalHistoryChart').getContext('2d');

  if (!history || history.length === 0) {
    return;
  }

  // Group by run_id and compute average confidence per signal type
  const runs = {};
  history.forEach(d => {
    if (!runs[d.run_id]) {
      runs[d.run_id] = { run_id: d.run_id, created_at: d.created_at, decisions: [] };
    }
    runs[d.run_id].decisions.push(d);
  });

  const sortedRuns = Object.values(runs).sort((a, b) =>
    new Date(a.created_at) - new Date(b.created_at)
  );

  const labels = sortedRuns.map(r => {
    const d = new Date(r.created_at + 'Z');
    return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
  });

  // For each run, count signals
  const bullishData = sortedRuns.map(r =>
    r.decisions.filter(d => d.signal === 'BULLISH').length
  );
  const bearishData = sortedRuns.map(r =>
    r.decisions.filter(d => d.signal === 'BEARISH').length
  );
  const neutralData = sortedRuns.map(r =>
    r.decisions.filter(d => d.signal === 'NEUTRAL').length
  );

  if (signalHistoryChart) signalHistoryChart.destroy();

  signalHistoryChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        {
          label: 'Bullish',
          data: bullishData,
          backgroundColor: 'rgba(0, 212, 170, 0.7)',
          borderRadius: 3,
        },
        {
          label: 'Bearish',
          data: bearishData,
          backgroundColor: 'rgba(255, 71, 87, 0.7)',
          borderRadius: 3,
        },
        {
          label: 'Neutral',
          data: neutralData,
          backgroundColor: 'rgba(255, 165, 2, 0.7)',
          borderRadius: 3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: 'top' },
      },
      scales: {
        x: {
          stacked: true,
          grid: { color: CHART_DEFAULTS.gridColor },
        },
        y: {
          stacked: true,
          grid: { color: CHART_DEFAULTS.gridColor },
          ticks: { stepSize: 1 },
        },
      },
    },
  });
}

document.addEventListener('DOMContentLoaded', loadAnalysis);
