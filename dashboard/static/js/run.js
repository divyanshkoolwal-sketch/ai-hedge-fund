/* ============================================================
   Run Pipeline page - symbol pills, pipeline trigger, polling,
   auto-scheduler
   ============================================================ */

const selectedSymbols = [];
let pollInterval = null;
let schedulerPollInterval = null;

function addSymbol(sym) {
  sym = sym.trim().toUpperCase();
  if (!sym || selectedSymbols.includes(sym)) return;
  if (!/^[A-Z]{1,5}$/.test(sym)) {
    showToast('Invalid symbol: ' + sym, 'error');
    return;
  }
  selectedSymbols.push(sym);
  renderPills();
}

function removeSymbol(sym) {
  const idx = selectedSymbols.indexOf(sym);
  if (idx !== -1) {
    selectedSymbols.splice(idx, 1);
    renderPills();
  }
}

function renderPills() {
  const container = document.getElementById('pillContainer');
  const input = document.getElementById('symbolInput');

  // Remove existing pills
  container.querySelectorAll('.pill').forEach(p => p.remove());

  // Add pills before input
  selectedSymbols.forEach(sym => {
    const pill = document.createElement('span');
    pill.className = 'pill';
    pill.innerHTML = `${esc(sym)} <span class="pill-remove" onclick="removeSymbol('${sym}')">&times;</span>`;
    container.insertBefore(pill, input);
  });
}

function addQuickSymbols(syms) {
  syms.forEach(s => addSymbol(s));
}

// Handle input events
document.addEventListener('DOMContentLoaded', () => {
  const input = document.getElementById('symbolInput');
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ',') {
      e.preventDefault();
      addSymbol(input.value.replace(',', ''));
      input.value = '';
    }
    if (e.key === 'Backspace' && input.value === '' && selectedSymbols.length > 0) {
      removeSymbol(selectedSymbols[selectedSymbols.length - 1]);
    }
  });
});

async function startPipeline() {
  if (selectedSymbols.length === 0) {
    showToast('Add at least one symbol', 'error');
    return;
  }

  const btn = document.getElementById('runBtn');
  btn.disabled = true;

  try {
    await api('/api/pipeline/run', {
      method: 'POST',
      body: JSON.stringify({ symbols: selectedSymbols }),
    });

    showToast('Pipeline started for: ' + selectedSymbols.join(', '), 'success');
    document.getElementById('idleMessage').style.display = 'none';
    document.getElementById('progressSection').style.display = 'block';

    // Start polling
    if (pollInterval) clearInterval(pollInterval);
    pollInterval = setInterval(pollPipelineStatus, 2000);
    pollPipelineStatus();
  } catch (err) {
    showToast('Failed to start pipeline: ' + err.message, 'error');
    btn.disabled = false;
  }
}

async function pollPipelineStatus() {
  try {
    const state = await api('/api/pipeline/status');

    document.getElementById('progressFill').style.width = state.progress + '%';
    document.getElementById('progressText').textContent = state.progress + '%';
    document.getElementById('currentSymbol').textContent = state.current_symbol || '';

    const statusBadge = document.getElementById('pipelineStatus');
    if (state.status === 'running') {
      statusBadge.className = 'badge badge-accent';
      statusBadge.textContent = 'Running';
    } else if (state.status === 'complete') {
      statusBadge.className = 'badge badge-bullish';
      statusBadge.textContent = 'Complete';
      document.getElementById('progressFill').classList.add('complete');
      clearInterval(pollInterval);
      pollInterval = null;
      document.getElementById('runBtn').disabled = false;
      showToast('Pipeline complete!', 'success');

      if (state.results) {
        renderResults(state.results);
      }
    } else if (state.status === 'error') {
      statusBadge.className = 'badge badge-bearish';
      statusBadge.textContent = 'Error';
      document.getElementById('progressFill').classList.add('error');
      clearInterval(pollInterval);
      pollInterval = null;
      document.getElementById('runBtn').disabled = false;
      showToast('Pipeline failed: ' + (state.error || 'Unknown error'), 'error');
    }
  } catch (err) {
    console.error('Poll failed:', err);
  }
}

// --- Auto-scheduler ---

async function toggleScheduler() {
  try {
    const state = await api('/api/scheduler/status');

    if (state.enabled) {
      // Stop it
      await api('/api/scheduler/stop', { method: 'POST' });
      showToast('Auto-scheduler stopped', 'info');
      updateSchedulerUI(false);
      if (schedulerPollInterval) {
        clearInterval(schedulerPollInterval);
        schedulerPollInterval = null;
      }
    } else {
      // Start it - use the symbols from the pill input
      if (selectedSymbols.length === 0) {
        showToast('Add at least one symbol before starting the scheduler', 'error');
        return;
      }
      const interval = parseInt(document.getElementById('scheduleInterval').value, 10);
      await api('/api/scheduler/start', {
        method: 'POST',
        body: JSON.stringify({ symbols: selectedSymbols, interval_minutes: interval }),
      });
      showToast(`Auto-scheduler started: every ${interval} min`, 'success');
      updateSchedulerUI(true);
      // Poll scheduler status
      schedulerPollInterval = setInterval(pollSchedulerStatus, 5000);
      pollSchedulerStatus();
    }
  } catch (err) {
    showToast('Scheduler error: ' + err.message, 'error');
  }
}

async function pollSchedulerStatus() {
  try {
    const state = await api('/api/scheduler/status');
    updateSchedulerUI(state.enabled, state);

    // Also check pipeline status to show progress from auto runs
    const pState = await api('/api/pipeline/status');
    if (pState.running) {
      document.getElementById('idleMessage').style.display = 'none';
      document.getElementById('progressSection').style.display = 'block';
      document.getElementById('progressFill').style.width = pState.progress + '%';
      document.getElementById('progressText').textContent = pState.progress + '%';
      document.getElementById('currentSymbol').textContent = pState.current_symbol || '';
      document.getElementById('progressFill').className = 'progress-fill';

      const statusBadge = document.getElementById('pipelineStatus');
      statusBadge.className = 'badge badge-accent';
      statusBadge.textContent = 'Running';
    } else if (pState.status === 'complete') {
      document.getElementById('progressFill').style.width = '100%';
      document.getElementById('progressFill').className = 'progress-fill complete';
      document.getElementById('progressText').textContent = '100%';

      const statusBadge = document.getElementById('pipelineStatus');
      statusBadge.className = 'badge badge-bullish';
      statusBadge.textContent = 'Complete';

      if (pState.results) renderResults(pState.results);
    }
  } catch (err) {
    console.error('Scheduler poll failed:', err);
  }
}

function updateSchedulerUI(enabled, state) {
  const badge = document.getElementById('schedulerStatus');
  const btn = document.getElementById('scheduleStartBtn');
  const info = document.getElementById('schedulerInfo');

  if (enabled) {
    badge.className = 'badge badge-bullish';
    badge.textContent = 'Running';
    btn.textContent = 'Stop Auto-Run';
    btn.classList.remove('btn-primary');
    btn.style.borderColor = 'var(--bearish)';
    btn.style.color = 'var(--bearish)';
    info.style.display = 'block';

    if (state) {
      document.getElementById('schedSymbols').textContent = (state.symbols || []).join(', ');
      document.getElementById('schedTotalRuns').textContent = state.total_runs || 0;
      document.getElementById('schedLastRun').textContent = state.last_run || '--';
      document.getElementById('schedNextRun').textContent = state.next_run || '--';
    }
  } else {
    badge.className = 'badge badge-neutral';
    badge.textContent = 'Off';
    btn.textContent = 'Start Auto-Run';
    btn.classList.add('btn-primary');
    btn.style.borderColor = '';
    btn.style.color = '';
    info.style.display = 'none';
  }
}

// Check scheduler state on page load
document.addEventListener('DOMContentLoaded', async () => {
  try {
    const state = await api('/api/scheduler/status');
    if (state.enabled) {
      updateSchedulerUI(true, state);
      schedulerPollInterval = setInterval(pollSchedulerStatus, 5000);
    }
  } catch (err) { /* ignore */ }
});

function renderResults(results) {
  const section = document.getElementById('resultsSection');
  const container = document.getElementById('resultsContainer');
  section.style.display = 'block';

  container.innerHTML = Object.entries(results).map(([sym, r]) => {
    if (r.error) {
      return `
        <div class="result-card" style="border-left: 3px solid var(--bearish);">
          <div class="result-symbol">${esc(sym)}</div>
          <div class="result-details"><span class="text-bearish">Error: ${esc(r.error)}</span></div>
        </div>
      `;
    }

    const actionColor = r.action === 'buy' ? 'text-bullish' : r.action === 'sell' ? 'text-bearish' : 'text-neutral';
    return `
      <div class="result-card">
        <div style="display: flex; align-items: center; justify-content: space-between;">
          <span class="result-symbol"><a href="/analysis/${esc(sym)}">${esc(sym)}</a></span>
          <span class="${actionColor}" style="font-weight: 700; text-transform: uppercase;">${esc(r.action || 'hold')}</span>
        </div>
        <div class="result-details">
          <span>Confidence: ${r.pm_confidence ? (r.pm_confidence * 100).toFixed(0) + '%' : '--'}</span>
          <span>Risk Approved: ${r.risk_approved ? 'Yes' : 'No'}</span>
          <span>Shares: ${r.shares || 0}</span>
          <span>Executed: ${r.trade_executed ? 'Yes' : 'No'}</span>
        </div>
      </div>
    `;
  }).join('');
}
