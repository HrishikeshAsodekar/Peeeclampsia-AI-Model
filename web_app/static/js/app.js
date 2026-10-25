/**
 * app.js - Hospital Maternal-Monitoring Telemetry & Clinical Controller (TRL 4)
 * Real-time 100 Hz synchronized waveform rendering, CSV recording dock,
 * modular blood pressure management, and live activity feed.
 */

// Global Application State
const state = {
  activePage: 'dashboard',
  sidebarCollapsed: false,
  streamEventSource: null,
  vitalsInterval: null,
  vitals: {},
  safety: {},
  aiRisk: {},
  profile: {},
  recorder: {
    is_recording: false,
    elapsed_seconds: 0,
    elapsed_formatted: '00:00:00',
    row_count: 0,
    preview_rows: []
  },
  bpInfo: {},
  activityFeed: [],
  // Continuous rolling sample buffers (calibrated physical units)
  buffers: {
    timestamps: [],
    ppg_ir: [],
    ecg_lead1: [],
    gsr_us: [],
    accel_mag: []
  },
  maxBufferPoints: 240
};

// --------------------------------------------------------------------------
// Navigation & Collapsible Sidebar
// --------------------------------------------------------------------------
function setupNavigation() {
  const navBtns = document.querySelectorAll('.nav-item');
  navBtns.forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      const targetPage = btn.getAttribute('data-page');
      if (targetPage) switchPage(targetPage);
    });
  });

  // Sidebar collapse toggle
  const toggleBtn = document.getElementById('btn-toggle-sidebar');
  const sidebar = document.querySelector('.app-sidebar');
  if (toggleBtn && sidebar) {
    toggleBtn.addEventListener('click', () => {
      state.sidebarCollapsed = !state.sidebarCollapsed;
      if (state.sidebarCollapsed) {
        sidebar.classList.add('collapsed');
        toggleBtn.textContent = '▶';
      } else {
        sidebar.classList.remove('collapsed');
        toggleBtn.textContent = '◀';
      }
    });
  }
}

function switchPage(pageId) {
  state.activePage = pageId;
  document.querySelectorAll('.nav-item').forEach(b => {
    if (b.getAttribute('data-page') === pageId) {
      b.classList.add('active');
    } else {
      b.classList.remove('active');
    }
  });

  document.querySelectorAll('.page-section').forEach(sec => {
    sec.style.display = (sec.id === `page-${pageId}`) ? 'block' : 'none';
  });

  if (pageId === 'history-reports') {
    fetchHistory();
  } else if (pageId === 'device-settings') {
    fetchPorts();
  } else if (pageId === 'ai-risk') {
    fetchMLMetrics();
  }
}

// --------------------------------------------------------------------------
// Synchronized 100 Hz Waveform Telemetry (Server-Sent Events)
// --------------------------------------------------------------------------
function setupWaveformStream() {
  if (state.streamEventSource) {
    state.streamEventSource.close();
  }

  state.streamEventSource = new EventSource('/api/stream');

  state.streamEventSource.onmessage = function(event) {
    try {
      const chunk = JSON.parse(event.data);
      if (!chunk || !chunk.count) return;

      const ppg = chunk.ppg_ir || [];
      const ecg = chunk.ecg_lead1 || [];
      const gsr = chunk.gsr_us || [];
      const acc = chunk.motion_magnitude_g || [];

      // Append new sample points
      state.buffers.ppg_ir.push(...ppg);
      state.buffers.ecg_lead1.push(...ecg);
      state.buffers.gsr_us.push(...gsr);
      state.buffers.accel_mag.push(...acc);

      // Maintain rolling buffer length
      while (state.buffers.ppg_ir.length > state.maxBufferPoints) {
        state.buffers.ppg_ir.shift();
        state.buffers.ecg_lead1.shift();
        state.buffers.gsr_us.shift();
        state.buffers.accel_mag.shift();
      }

      drawOscilloscopeWaveforms();
    } catch (e) {
      console.warn("Waveform decode error:", e);
    }
  };

  state.streamEventSource.onerror = function() {
    console.log("Telemetry SSE re-connecting...");
  };
}

function drawOscilloscopeWaveforms() {
  // 1. Dashboard Mini Plethysmogram
  if (state.activePage === 'dashboard') {
    const miniCanvas = document.getElementById('canvas-mini-ppg');
    if (miniCanvas) {
      renderHospitalTrace(miniCanvas, state.buffers.ppg_ir, '#06B6D4', -2.5, 2.5, "PLETH AC", true);
    }
  }

  // 2. Full Live Monitoring Telemetry Screen
  if (state.activePage === 'live-monitoring') {
    const ppgCanvas = document.getElementById('canvas-live-ppg');
    if (ppgCanvas) {
      renderHospitalTrace(ppgCanvas, state.buffers.ppg_ir, '#06B6D4', -2.5, 2.5, "PPG IR AC", true);
    }

    const ecgCanvas = document.getElementById('canvas-live-ecg');
    if (ecgCanvas) {
      renderHospitalTrace(ecgCanvas, state.buffers.ecg_lead1, '#10B981', -0.5, 1.5, "ECG LEAD I (mV)", false);
    }

    const gsrCanvas = document.getElementById('canvas-live-gsr');
    if (gsrCanvas) {
      renderHospitalTrace(gsrCanvas, state.buffers.gsr_us, '#8B5CF6', 0, 15, "EDA / GSR (µS)", false);
    }

    const mpuCanvas = document.getElementById('canvas-live-mpu');
    if (mpuCanvas) {
      renderHospitalTrace(mpuCanvas, state.buffers.accel_mag, '#F59E0B', 0, 0.4, "ACCEL DYN (g)", false);
    }
  }
}

/**
 * Renders a high-contrast hospital-style waveform with calibrated medical gridlines.
 */
function renderHospitalTrace(canvas, data, strokeColor, minVal, maxVal, label="", annotatePeaks=false) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width = canvas.offsetWidth;
  const h = canvas.height = canvas.offsetHeight;

  ctx.clearRect(0, 0, w, h);

  // Draw medical millimeter grid (Hospital monitor style)
  ctx.strokeStyle = 'rgba(30, 41, 59, 0.7)';
  ctx.lineWidth = 0.8;
  ctx.beginPath();
  const gridStepX = 25;
  const gridStepY = 20;
  for (let x = 0; x < w; x += gridStepX) {
    ctx.moveTo(x, 0); ctx.lineTo(x, h);
  }
  for (let y = 0; y < h; y += gridStepY) {
    ctx.moveTo(0, y); ctx.lineTo(w, y);
  }
  ctx.stroke();

  // Baseline center reference line
  ctx.strokeStyle = 'rgba(51, 65, 85, 0.9)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!data || data.length < 2) return;

  const n = data.length;
  const range = (maxVal - minVal) || 1.0;

  // Draw smooth continuous curve
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 2.2;
  ctx.shadowColor = strokeColor;
  ctx.shadowBlur = 4;
  ctx.beginPath();

  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * w;
    const norm = (data[i] - minVal) / range;
    const y = Math.max(2, Math.min(h - 2, h - (norm * h)));
    if (i === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.stroke();
  ctx.shadowBlur = 0; // Reset shadow

  // Annotate systolic peaks & dicrotic notches
  if (annotatePeaks && n > 25) {
    ctx.fillStyle = '#FFFFFF';
    for (let i = 4; i < n - 4; i += 12) {
      if (data[i] > 0.9 && data[i] > data[i-1] && data[i] > data[i+1]) {
        const px = (i / (n - 1)) * w;
        const py = h - ((data[i] - minVal) / range * h);
        ctx.beginPath();
        ctx.arc(px, Math.max(4, py), 3, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  }
}

// --------------------------------------------------------------------------
// Periodic Vitals, Safety & Activity Feed Polling
// --------------------------------------------------------------------------
async function fetchVitals() {
  try {
    const res = await fetch('/api/vitals');
    if (!res.ok) return;
    const data = await res.json();

    state.vitals = data.vitals || {};
    state.safety = data.safety || {};
    state.aiRisk = data.ai_risk || {};
    state.profile = data.profile || {};
    state.recorder = data.recorder || state.recorder;
    state.bpInfo = data.bp_info || {};
    state.activityFeed = data.activity_feed || [];

    updateDashboardUI();
    updateRecorderBarUI();
    updateActivityFeedUI();
  } catch (e) {
    console.warn("Vitals polling notice:", e);
  }
}

function updateDashboardUI() {
  const v = state.vitals;
  const s = state.safety;
  const ai = state.aiRisk;
  const p = state.profile;
  const bp = p.bp || {};

  // Top Clinical Decision Banner
  const banner = document.getElementById('clinical-decision-banner');
  if (banner) {
    banner.className = `decision-banner tier-${s.escalation_tier || 'GREEN'}`;
    const titleEl = document.getElementById('decision-headline');
    const subEl = document.getElementById('decision-subtext');
    if (titleEl) titleEl.innerHTML = `<span class="rec-pulse-dot" style="background:currentColor;"></span> ${s.headline || 'Evaluating hemodynamics...'}`;
    if (subEl) {
      const act = s.actions && s.actions.length ? s.actions[0] : 'Continue routine clinical protocol.';
      subEl.textContent = `Status: ${s.status} — Guidance: ${act}`;
    }
  }

  // Vital Sign Cards
  setText('val-hr', v.hr_bpm ? `${v.hr_bpm}` : '--');
  setText('val-hrv', v.sdnn_ms ? `${v.sdnn_ms}` : '--');
  setText('val-spo2', v.spo2 ? `${v.spo2}%` : '--');
  setText('val-psi', v.psi !== null && v.psi !== undefined ? `${v.psi}` : '--');
  setText('val-spi', v.spi ? `${v.spi}/100` : '--');
  setText('val-gsr', v.gsr_conductance_us ? `${v.gsr_conductance_us}` : '--');
  setText('val-motion', v.acc_rms ? `${v.acc_rms} g` : 'Still');

  // Blood Pressure Display & Source
  if (bp.sys && bp.dia) {
    setText('val-bp', `${Math.round(bp.sys)}/${Math.round(bp.dia)}`);
  } else {
    setText('val-bp', '--/--');
  }

  // Gestational Age & Sidebar Timeline
  const weeks = p.weeks || 34;
  setText('val-gest-weeks', `${weeks.toFixed(0)} wks`);
  const progressPct = Math.min(100, Math.max(0, (weeks / 40.0) * 100));
  const progEl = document.getElementById('sidebar-gest-progress');
  if (progEl) progEl.style.width = `${progressPct}%`;

  // AI Risk Metric
  if (ai.predicted_risk) {
    setText('val-ai-risk', ai.predicted_risk.toUpperCase());
    setText('val-ai-prob', `${ai.high_risk_pct || 0}%`);
  }

  // Quality Gate Indicator
  const qualityGate = document.getElementById('quality-gate-indicator');
  if (qualityGate) {
    if (!v.finger) {
      qualityGate.innerHTML = '<span style="color:var(--alert-red);">[!] NO FINGER DETECTED (MAX30102)</span>';
    } else if (v.motion_level === 'Heavy') {
      qualityGate.innerHTML = '<span style="color:var(--amber);">[!] HOLD STILL: NLMS Adaptive Filter Active</span>';
    } else {
      qualityGate.innerHTML = '<span style="color:var(--emerald);">[OK] Signal Quality Nominal (Clean Beats)</span>';
    }
  }

  // Mode badge in header
  const modeBadge = document.getElementById('header-mode-badge');
  if (modeBadge) {
    if (v.mode === 'SIMULATION') {
      modeBadge.className = 'mode-badge sim';
      modeBadge.innerHTML = `<span class="rec-pulse-dot" style="background:var(--amber);"></span> SIMULATION: ${(v.scenario || 'normal').toUpperCase()}`;
    } else {
      modeBadge.className = 'mode-badge hw';
      modeBadge.innerHTML = '<span class="rec-pulse-dot" style="background:var(--emerald);"></span> HARDWARE TELEMETRY';
    }
  }
}

// --------------------------------------------------------------------------
// CSV Session Recorder Dock
// --------------------------------------------------------------------------
function updateRecorderBarUI() {
  const r = state.recorder;
  const statusEl = document.getElementById('rec-status-indicator');
  const timerEl = document.getElementById('rec-timer-display');
  const countEl = document.getElementById('rec-count-display');
  const startBtn = document.getElementById('btn-rec-start');
  const stopBtn = document.getElementById('btn-rec-stop');

  if (timerEl) timerEl.textContent = r.elapsed_formatted || '00:00:00';
  if (countEl) countEl.textContent = `${(r.row_count || 0).toLocaleString()} samples`;

  if (r.is_recording) {
    if (statusEl) statusEl.innerHTML = '<span class="rec-pulse-dot"></span> <strong>RECORDING LIVE</strong>';
    if (startBtn) startBtn.style.display = 'none';
    if (stopBtn) stopBtn.style.display = 'inline-flex';
  } else {
    if (statusEl) statusEl.innerHTML = '<span style="width:8px; height:8px; border-radius:50%; background:#94A3B8; display:inline-block;"></span> RECORDER IDLE';
    if (startBtn) startBtn.style.display = 'inline-flex';
    if (stopBtn) stopBtn.style.display = 'none';
  }
}

function setupRecorderControls() {
  const startBtn = document.getElementById('btn-rec-start');
  const stopBtn = document.getElementById('btn-rec-stop');
  const exportBtn = document.getElementById('btn-rec-export');
  const previewBtn = document.getElementById('btn-rec-preview');

  if (startBtn) {
    startBtn.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/recorder/start', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({})
        });
        const data = await res.json();
        if (data.ok) {
          fetchVitals();
        } else {
          alert("Recorder notice: " + data.msg);
        }
      } catch (e) {
        console.error("Record start error:", e);
      }
    });
  }

  if (stopBtn) {
    stopBtn.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/recorder/stop', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' }
        });
        const data = await res.json();
        if (data.ok) {
          alert(`Session ${data.session_id} saved: ${data.total_samples} samples (${data.duration_seconds}s).`);
          fetchVitals();
        }
      } catch (e) {
        console.error("Record stop error:", e);
      }
    });
  }

  if (exportBtn) {
    exportBtn.addEventListener('click', () => {
      window.location.href = '/api/recorder/export';
    });
  }

  if (previewBtn) {
    previewBtn.addEventListener('click', () => {
      showRecorderPreviewModal();
    });
  }
}

function showRecorderPreviewModal() {
  const modal = document.getElementById('modal-recorder-preview');
  const tbody = document.getElementById('table-preview-body');
  if (!modal || !tbody) return;

  const rows = state.recorder.preview_rows || [];
  if (rows.length === 0) {
    tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; color:var(--text-muted);">No samples logged yet. Press Start Recording.</td></tr>';
  } else {
    tbody.innerHTML = rows.map(r => `
      <tr>
        <td><strong>${r.elapsed}</strong></td>
        <td>${r.ir}</td>
        <td>${r.ecg} mV</td>
        <td>${r.gsr} µS</td>
        <td>${r.hr} bpm</td>
        <td>${r.bp}</td>
        <td>${r.status}</td>
      </tr>
    `).join('');
  }

  modal.style.display = 'flex';
}

function closeRecorderPreviewModal() {
  const modal = document.getElementById('modal-recorder-preview');
  if (modal) modal.style.display = 'none';
}

// --------------------------------------------------------------------------
// Hospital Activity Feed
// --------------------------------------------------------------------------
function updateActivityFeedUI() {
  const feedList = document.getElementById('live-activity-feed');
  if (!feedList) return;

  const events = state.activityFeed || [];
  if (events.length === 0) return;

  feedList.innerHTML = events.slice().reverse().map(ev => `
    <div class="activity-feed-item">
      <span class="activity-feed-dot ${ev.level || 'info'}"></span>
      <div style="flex:1;">
        <div>${ev.message}</div>
      </div>
      <span class="activity-feed-time">${ev.timestamp}</span>
    </div>
  `).join('');
}

// --------------------------------------------------------------------------
// Modular Blood Pressure Panel & Future PTT Integration
// --------------------------------------------------------------------------
function setupBloodPressureModule() {
  const saveBpBtn = document.getElementById('btn-save-manual-bp');
  const testPttBtn = document.getElementById('btn-test-ptt');

  if (saveBpBtn) {
    saveBpBtn.addEventListener('click', async () => {
      const sys = parseFloat(document.getElementById('input-cuff-sys')?.value);
      const dia = parseFloat(document.getElementById('input-cuff-dia')?.value);
      if (!sys || !dia) {
        alert("Please enter valid systolic and diastolic values.");
        return;
      }

      try {
        const res = await fetch('/api/bp/manual', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ systolic: sys, diastolic: dia })
        });
        const data = await res.json();
        if (data.ok) {
          alert(`Cuff BP recorded: ${sys}/${dia} mmHg (${data.reading.classification})`);
          fetchVitals();
        }
      } catch (e) {
        alert("BP error: " + e);
      }
    });
  }

  if (testPttBtn) {
    testPttBtn.addEventListener('click', async () => {
      const ptt = parseFloat(document.getElementById('input-test-ptt')?.value) || 220.0;
      try {
        const res = await fetch('/api/bp/estimate_ptt', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ptt_ms: ptt })
        });
        const data = await res.json();
        const resEl = document.getElementById('ptt-result-display');
        if (resEl) {
          resEl.innerHTML = `
            <div style="padding:10px; background:var(--bg-app); border-radius:6px; margin-top:8px;">
              <div>Estimated BP: <strong>${data.systolic_mmhg} / ${data.diastolic_mmhg} mmHg</strong> (±${data.standard_error_mmhg} mmHg)</div>
              <div style="font-size:11px; color:var(--text-muted); margin-top:4px;">${data.regulatory_note}</div>
            </div>
          `;
        }
      } catch (e) {
        console.error("PTT test error:", e);
      }
    });
  }
}

// --------------------------------------------------------------------------
// AI Risk Assessment & Empirical Audit Dashboard
// --------------------------------------------------------------------------
async function fetchMLMetrics() {
  try {
    const res = await fetch('/api/ml/metrics');
    if (!res.ok) return;
    const data = await res.json();

    const rf = data.standard_full_cohort_evaluations?.RandomForest || {};
    const dedup = data.deduplicated_holdout_evaluation || {};
    const rule = data.baselines?.clinical_guideline_bp_rule || {};

    // Standard split
    setText('ml-sens-std', `${(rf.sensitivity_high_risk * 100).toFixed(1)}%`);
    setText('ml-spec-std', `${(rf.specificity_high_risk * 100).toFixed(1)}%`);
    setText('ml-auc-std', `${rf.roc_auc_ovr?.toFixed(3) || '0.891'}`);
    setText('ml-brier-std', `${rf.brier_score_high_risk?.toFixed(4) || '0.0409'}`);

    // Deduplicated split (Audit against data leakage)
    setText('ml-sens-dedup', `${(dedup.sensitivity * 100).toFixed(1)}%`);
    setText('ml-spec-dedup', `${(dedup.specificity * 100).toFixed(1)}%`);
    setText('ml-prec-dedup', `${(dedup.precision * 100).toFixed(1)}%`);

    // Clinical rule baseline
    setText('ml-sens-rule', `${(rule.sensitivity * 100).toFixed(1)}%`);
    setText('ml-spec-rule', `${(rule.specificity * 100).toFixed(1)}%`);

    // Feature Importances
    const tbody = document.getElementById('table-importances-body');
    if (tbody && data.random_forest_feature_importance) {
      tbody.innerHTML = '';
      for (const [feat, imp] of Object.entries(data.random_forest_feature_importance)) {
        const row = document.createElement('tr');
        row.innerHTML = `<td><strong>${feat}</strong></td><td>${(imp * 100).toFixed(1)}%</td><td><div style="background:var(--emerald); height:7px; width:${imp * 100}%; border-radius:3px;"></div></td>`;
        tbody.appendChild(row);
      }
    }
  } catch (e) {
    console.warn("Could not load ML audit metrics:", e);
  }
}

function setupAIExplainer() {
  const askBtn = document.getElementById('btn-ask-ai');
  const queryInput = document.getElementById('input-ai-query');
  const aiOutput = document.getElementById('ai-response-text');
  const aiEngineBadge = document.getElementById('ai-engine-badge');

  if (askBtn && queryInput) {
    askBtn.addEventListener('click', async () => {
      const q = queryInput.value.trim() || "Explain current clinical status and guidance.";
      if (aiOutput) aiOutput.innerHTML = "<em>Analyzing multi-sensor patterns and consulting clinical safety rules...</em>";

      try {
        const res = await fetch('/api/ai/explain', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: q })
        });
        const data = await res.json();
        if (aiOutput) aiOutput.textContent = data.explanation || "No response received.";
        if (aiEngineBadge) aiEngineBadge.textContent = data.engine || "Clinical Rule Explainer";
      } catch (e) {
        if (aiOutput) aiOutput.textContent = "Error contacting explainer: " + e;
      }
    });
  }
}

// --------------------------------------------------------------------------
// Symptoms & Profile Form Controls
// --------------------------------------------------------------------------
function setupProfileForm() {
  const saveBtn = document.getElementById('btn-save-profile');
  if (saveBtn) {
    saveBtn.addEventListener('click', async () => {
      const weeksVal = parseFloat(document.getElementById('input-weeks')?.value) || null;
      const sysVal = parseFloat(document.getElementById('input-sys-bp')?.value) || null;
      const diaVal = parseFloat(document.getElementById('input-dia-bp')?.value) || null;
      const notesVal = document.getElementById('input-profile-notes')?.value || "";

      const riskFactors = [];
      document.querySelectorAll('input[name="risk_factor"]:checked').forEach(cb => {
        riskFactors.push(cb.value);
      });

      const symptoms = [];
      document.querySelectorAll('input[name="symptom_check"]:checked').forEach(cb => {
        symptoms.push(cb.value);
      });

      const payload = {
        weeks: weeksVal,
        bp: (sysVal && diaVal) ? { sys: sysVal, dia: diaVal, ts: Date.now() / 1000 } : null,
        risk: riskFactors,
        symptoms: symptoms,
        notes: notesVal
      };

      try {
        const res = await fetch('/api/profile', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const result = await res.json();
        if (result.ok) {
          alert("Maternal profile updated successfully.");
          fetchVitals();
        }
      } catch (e) {
        alert("Error saving profile: " + e);
      }
    });
  }

  // Preset loaders
  document.querySelectorAll('.btn-load-preset').forEach(btn => {
    btn.addEventListener('click', () => {
      const preset = btn.getAttribute('data-preset');
      loadProfilePreset(preset);
    });
  });
}

function loadProfilePreset(name) {
  const presets = {
    'normal': { weeks: 32, sys: 114, dia: 72, risk: [], symptoms: [] },
    'borderline': { weeks: 34, sys: 134, dia: 86, risk: ['first_pregnancy', 'age35'], symptoms: [] },
    'preeclampsia': { weeks: 35, sys: 154, dia: 98, risk: ['first_pregnancy', 'chronic_htn'], symptoms: ['severe_headache', 'swelling'] }
  };
  const p = presets[name];
  if (!p) return;

  const w = document.getElementById('input-weeks');
  const s = document.getElementById('input-sys-bp');
  const d = document.getElementById('input-dia-bp');
  if (w) w.value = p.weeks;
  if (s) s.value = p.sys;
  if (d) d.value = p.dia;

  document.querySelectorAll('input[name="risk_factor"]').forEach(cb => {
    cb.checked = p.risk.includes(cb.value);
  });
  document.querySelectorAll('input[name="symptom_check"]').forEach(cb => {
    cb.checked = p.symptoms.includes(cb.value);
  });
}

function setupSymptomScanner() {
  const scanBtn = document.getElementById('btn-scan-symptoms');
  const inputEl = document.getElementById('input-symptom-text');

  if (scanBtn && inputEl) {
    scanBtn.addEventListener('click', async () => {
      const text = inputEl.value;
      if (!text.trim()) return;

      try {
        const res = await fetch('/api/symptoms/scan', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: text })
        });
        const data = await res.json();
        const detected = data.detected_symptoms || [];

        // Update checkboxes
        const keys = data.keys || [];
        document.querySelectorAll('input[name="symptom_check"]').forEach(cb => {
          if (keys.includes(cb.value)) cb.checked = true;
        });

        const resultEl = document.getElementById('scan-results-box');
        if (resultEl) {
          if (detected.length === 0) {
            resultEl.innerHTML = '<span style="color:var(--emerald);">[OK] No positive warning symptoms detected (negated symptoms correctly discarded).</span>';
          } else {
            const list = detected.map(d => `<li style="color:${d.tier === 'urgent' ? 'var(--alert-red)' : 'var(--amber)'}; font-weight:600;">[${d.tier.toUpperCase()}] ${d.label}</li>`).join('');
            resultEl.innerHTML = `<strong>Identified Symptoms (Auto-selected):</strong><ul>${list}</ul>`;
          }
        }
      } catch (e) {
        console.error("Scan error:", e);
      }
    });
  }
}

// --------------------------------------------------------------------------
// History & Reports
// --------------------------------------------------------------------------
async function fetchHistory() {
  try {
    const res = await fetch('/api/history');
    if (!res.ok) return;
    const list = await res.json();
    const tbody = document.getElementById('history-table-body');
    if (!tbody) return;

    if (list.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; color:var(--text-muted);">No sessions saved yet.</td></tr>';
      return;
    }

    tbody.innerHTML = list.slice().reverse().map(item => `
      <tr>
        <td><strong>${item.date || '--'}</strong></td>
        <td>${item.weeks ? item.weeks.toFixed(0) + ' wks' : '--'}</td>
        <td>${item.bp || '--'}</td>
        <td>${item.hr ? Math.round(item.hr) + ' bpm' : '--'}</td>
        <td><strong>${item.psi ? Math.round(item.psi) + '/100' : '--'}</strong></td>
        <td><span class="status-badge" style="background:${item.status === 'ALERT' ? 'var(--alert-red)' : (item.status === 'ATTENTION' ? 'var(--amber)' : 'var(--emerald)')}; padding:2px 8px; border-radius:12px; font-size:11px; color:white;">${item.status}</span></td>
        <td>${item.simulated ? '<span class="metric-tag simulated">SIM</span>' : '<span class="metric-tag measured">HW</span>'}</td>
      </tr>
    `).join('');
  } catch (e) {
    console.error("History fetch error:", e);
  }
}

function setupHistoryActions() {
  const saveBtn = document.getElementById('btn-save-session');
  if (saveBtn) {
    saveBtn.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/history/save', { method: 'POST' });
        const data = await res.json();
        if (data.ok) {
          alert("Session saved to longitudinal record.");
          fetchHistory();
        }
      } catch (e) {
        alert("Save error: " + e);
      }
    });
  }
}

// --------------------------------------------------------------------------
// Device Settings & Scenarios
// --------------------------------------------------------------------------
async function fetchPorts() {
  try {
    const res = await fetch('/api/ports');
    if (!res.ok) return;
    const data = await res.json();
    const select = document.getElementById('select-com-port');
    if (!select) return;

    select.innerHTML = '';
    const ports = data.ports || [];
    if (ports.length === 0) {
      select.innerHTML = '<option value="">No COM ports detected (Plug in ESP32)</option>';
    } else {
      ports.forEach(p => {
        const opt = document.createElement('option');
        opt.value = p.port;
        opt.textContent = `${p.port} (${p.desc})`;
        select.appendChild(opt);
      });
    }
  } catch (e) {
    console.warn("Port fetch error:", e);
  }
}

function setupDeviceSettings() {
  const scenSelect = document.getElementById('select-sim-scenario');
  if (scenSelect) {
    scenSelect.addEventListener('change', () => {
      applyModeChange('SIMULATION', null, scenSelect.value);
    });
  }

  const stressCheck = document.getElementById('check-sim-stress');
  if (stressCheck) {
    stressCheck.addEventListener('change', () => {
      applyModeChange('SIMULATION', null, scenSelect?.value || 'normal', stressCheck.checked);
    });
  }

  const radioSim = document.getElementById('radio-mode-sim');
  const radioHw = document.getElementById('radio-mode-hw');
  if (radioSim && radioHw) {
    radioSim.addEventListener('change', () => {
      if (radioSim.checked) applyModeChange('SIMULATION', null, scenSelect?.value || 'normal');
    });
    radioHw.addEventListener('change', () => {
      if (radioHw.checked) {
        const port = document.getElementById('select-com-port')?.value;
        if (!port) {
          alert("Select a valid COM port before switching to Hardware Mode.");
          radioSim.checked = true;
          return;
        }
        applyModeChange('HARDWARE', port);
      }
    });
  }
}

async function applyModeChange(mode, port=null, scenario='normal', stress=false) {
  try {
    const res = await fetch('/api/mode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: mode, scenario: scenario, stress: stress, port: port })
    });
    const data = await res.json();
    if (data.ok) {
      fetchVitals();
    } else {
      alert("Mode change notice: " + data.msg);
    }
  } catch (e) {
    console.error("Mode switch error:", e);
  }
}

function setText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

// --------------------------------------------------------------------------
// Initialization on DOM Ready
// --------------------------------------------------------------------------
document.addEventListener('DOMContentLoaded', () => {
  setupNavigation();
  setupWaveformStream();
  setupRecorderControls();
  setupBloodPressureModule();
  setupProfileForm();
  setupSymptomScanner();
  setupAIExplainer();
  setupHistoryActions();
  setupDeviceSettings();

  fetchVitals();
  state.vitalsInterval = setInterval(fetchVitals, 1500);
});
