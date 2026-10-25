"""
report_generator.py
===================
Clinical Report Generator for TRL 4 Maternal Monitoring Research Prototype.
Generates comprehensive clinical summary reports formatted for review and
browser PDF export (window.print() with @media print CSS).
"""

import time
import json
from datetime import datetime
from typing import Dict, Any, List

def format_timestamp(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

def generate_clinical_report_data(
    profile: Dict[str, Any],
    vitals: Dict[str, Any],
    safety_eval: Dict[str, Any],
    ai_risk: Dict[str, Any],
    session_history: List[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Assembles all data blocks into a structured clinical report."""
    now = time.time()
    session_id = f"PE-TRL4-{int(now)}"
    
    # Extract profile items
    weeks = profile.get("weeks")
    bp = profile.get("bp") or {}
    symptoms = profile.get("symptoms", [])
    risk_factors = profile.get("risk", [])
    
    # Blood pressure string
    if bp and bp.get("sys") and bp.get("dia"):
        bp_str = f"{bp['sys']:.0f} / {bp['dia']:.0f} mmHg"
        bp_age_hours = round((now - bp.get("ts", now)) / 3600.0, 1)
        bp_recorded = f"{bp_str} (Recorded {bp_age_hours}h ago)"
    else:
        bp_str = "Not Recorded"
        bp_recorded = "No cuff BP entered in session"

    report = {
        "report_id": session_id,
        "generated_at": format_timestamp(now),
        "prototype_version": "TRL 4 Laboratory Prototype v1.0",
        "gestational_age": f"{weeks:.0f} weeks" if weeks else "Not Entered",
        "is_under_20_weeks": (weeks is not None and weeks < 20),
        "disclaimer": (
            "RESEARCH PROTOTYPE ONLY: This software and associated wearable instrumentation "
            "constitute a laboratory experimental prototype (TRL 4). It is NOT a cleared or "
            "approved medical diagnostic device and cannot diagnose preeclampsia, eclampsia, "
            "or gestational hypertension. Clinical decisions must always be made by a licensed "
            "healthcare provider using validated diagnostic criteria (certified sphygmomanometry, "
            "urinary protein-to-creatinine ratio, and laboratory biomarkers)."
        ),
        "patient_profile": {
            "gestational_age_weeks": weeks,
            "cuff_bp_display": bp_recorded,
            "cuff_bp_raw": bp,
            "risk_factors": list(risk_factors),
            "reported_symptoms": list(symptoms)
        },
        "vitals_summary": {
            "heart_rate_bpm": vitals.get("hr_bpm"),
            "sdnn_ms": vitals.get("sdnn_ms"),
            "rmssd_ms": vitals.get("rmssd_ms"),
            "spo2_pct": vitals.get("spo2"),
            "arterial_stiffness_spi": vitals.get("spi"),
            "skin_conductance_us": vitals.get("gsr_conductance_us"),
            "motion_rms_g": vitals.get("acc_rms"),
            "signal_quality_snr_db": vitals.get("snr_db"),
            "data_mode": vitals.get("mode", "SIMULATION"),
            "is_simulated": vitals.get("mode") == "SIMULATION"
        },
        "safety_assessment": {
            "status": safety_eval.get("status", "UNABLE_TO_ASSESS"),
            "escalation_tier": safety_eval.get("escalation_tier", "GREEN"),
            "headline": safety_eval.get("headline", ""),
            "alerts": safety_eval.get("alerts", []),
            "actions": safety_eval.get("actions", []),
            "reasons": safety_eval.get("reasons", []),
            "sensor_verdict": safety_eval.get("sensor_verdict", "OK"),
            "ai_overridden": safety_eval.get("ai_overridden", False)
        },
        "ai_ml_assessment": {
            "predicted_risk": ai_risk.get("predicted_risk", "Unable to assess"),
            "high_risk_prob_pct": ai_risk.get("high_risk_pct", 0.0),
            "probabilities": ai_risk.get("probabilities", {}),
            "uncertainty_level": ai_risk.get("uncertainty_level", "High"),
            "missing_variables": ai_risk.get("missing_variables", []),
            "contributing_factors": ai_risk.get("contributing_factors", []),
            "algorithm": ai_risk.get("model_metadata", {}).get("algorithm", "RandomForest"),
            "notes": ai_risk.get("notes", "")
        },
        "psi_heuristic": {
            "psi_score": vitals.get("psi"),
            "psi_level": vitals.get("psi_level", "n/a"),
            "outcome": vitals.get("outcome", {})
        },
        "recent_history": (session_history or [])[-5:]
    }
    
    return report

def render_printable_report_html(report_data: Dict[str, Any]) -> str:
    """Renders self-contained clinical HTML report with print styles."""
    rep = report_data
    p = rep["patient_profile"]
    v = rep["vitals_summary"]
    s = rep["safety_assessment"]
    ai = rep["ai_ml_assessment"]
    psi = rep["psi_heuristic"]
    
    tier_colors = {
        "CRITICAL": "#A95A57",
        "RED": "#C28F52",
        "YELLOW": "#D4A373",
        "GREEN": "#5B8A68"
    }
    status_color = tier_colors.get(s["escalation_tier"], "#6B3B52")
    
    alerts_html = "".join(f"<li class='alert-item'><strong>{a}</strong></li>" for a in s["alerts"])
    actions_html = "".join(f"<li class='action-item'>{act}</li>" for act in s["actions"])
    reasons_html = "".join(f"<li class='reason-item'>{r}</li>" for r in s["reasons"])
    
    risk_factors_str = ", ".join(p["risk_factors"]) if p["risk_factors"] else "None recorded"
    symptoms_str = ", ".join(p["reported_symptoms"]) if p["reported_symptoms"] else "None reported"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Clinical Evaluation Report - {rep['report_id']}</title>
  <style>
    @page {{
      size: A4;
      margin: 15mm 15mm 20mm 15mm;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #2D3748;
      background: #FFFFFF;
      margin: 0;
      padding: 24px;
      font-size: 13px;
      line-height: 1.5;
    }}
    .no-print-bar {{
      background: #F7FAFC;
      border: 1px solid #E2E8F0;
      padding: 12px 20px;
      margin-bottom: 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-radius: 8px;
    }}
    @media print {{
      .no-print-bar {{ display: none; }}
      body {{ padding: 0; }}
    }}
    .btn-print {{
      background: #6B3B52;
      color: white;
      border: none;
      padding: 8px 18px;
      border-radius: 6px;
      font-weight: 600;
      cursor: pointer;
    }}
    .header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      border-bottom: 2px solid #6B3B52;
      padding-bottom: 16px;
      margin-bottom: 20px;
    }}
    .brand h1 {{
      font-size: 20px;
      color: #6B3B52;
      margin: 0 0 4px 0;
      font-weight: 700;
      letter-spacing: -0.5px;
    }}
    .brand p {{
      margin: 0;
      color: #718096;
      font-size: 12px;
    }}
    .meta-box {{
      text-align: right;
      font-size: 12px;
    }}
    .disclaimer-banner {{
      background: #FFF5F5;
      border-left: 4px solid #E53E3E;
      padding: 10px 14px;
      font-size: 11px;
      color: #9B2C2C;
      margin-bottom: 20px;
      border-radius: 4px;
    }}
    .status-badge {{
      display: inline-block;
      padding: 4px 12px;
      border-radius: 20px;
      color: white;
      font-weight: 700;
      font-size: 12px;
      background: {status_color};
    }}
    .section-title {{
      font-size: 14px;
      color: #4A5568;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      border-bottom: 1px solid #E2E8F0;
      padding-bottom: 4px;
      margin: 20px 0 12px 0;
      font-weight: 700;
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }}
    .grid-4 {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
    }}
    .card {{
      background: #F8FAFC;
      border: 1px solid #EDF2F7;
      border-radius: 6px;
      padding: 12px;
    }}
    .card-label {{
      font-size: 11px;
      color: #718096;
      text-transform: uppercase;
      margin-bottom: 4px;
    }}
    .card-value {{
      font-size: 16px;
      font-weight: 700;
      color: #2D3748;
    }}
    .card-sub {{
      font-size: 11px;
      color: #A0AEC0;
      margin-top: 2px;
    }}
    ul {{
      margin: 6px 0 0 0;
      padding-left: 18px;
    }}
    li {{
      margin-bottom: 4px;
    }}
    .alert-item {{ color: #C53030; }}
    .action-item {{ color: #2B6CB0; font-weight: 500; }}
    .footer {{
      margin-top: 32px;
      border-top: 1px solid #E2E8F0;
      padding-top: 12px;
      font-size: 11px;
      color: #A0AEC0;
      text-align: center;
    }}
  </style>
</head>
<body>
  <div class="no-print-bar">
    <div><strong>TRL 4 Research Prototype Report</strong> &mdash; Ready for clinical documentation or PDF generation.</div>
    <div>
      <button class="btn-print" onclick="window.print()">Print / Save as PDF</button>
    </div>
  </div>

  <div class="header">
    <div class="brand">
      <h1>Maternal Preeclampsia Monitoring &amp; Risk Screening</h1>
      <p>Continuous Wrist Sensor Prototype &bull; Physiological Signal Processing &bull; Clinical Safety Engine</p>
    </div>
    <div class="meta-box">
      <div><strong>Report ID:</strong> {rep['report_id']}</div>
      <div><strong>Date/Time:</strong> {rep['generated_at']}</div>
      <div><strong>Status:</strong> <span class="status-badge">{s['status']}</span></div>
    </div>
  </div>

  <div class="disclaimer-banner">
    <strong>WARNING / REGULATORY NOTICE:</strong> {rep['disclaimer']}
  </div>

  <div class="section-title">Patient Profile &amp; Clinical Parameters</div>
  <div class="grid-4">
    <div class="card">
      <div class="card-label">Gestational Age</div>
      <div class="card-value">{rep['gestational_age']}</div>
      <div class="card-sub">{'Pre-20 weeks (Baseline)' if rep['is_under_20_weeks'] else 'Active Preeclampsia Window'}</div>
    </div>
    <div class="card">
      <div class="card-label">Cuff Blood Pressure</div>
      <div class="card-value">{p['cuff_bp_display']}</div>
      <div class="card-sub">Standard arm cuff required</div>
    </div>
    <div class="card">
      <div class="card-label">Medical Risk Factors</div>
      <div class="card-value" style="font-size: 12px; font-weight: 600;">{risk_factors_str}</div>
      <div class="card-sub">{len(p['risk_factors'])} factors logged</div>
    </div>
    <div class="card">
      <div class="card-label">Active Symptoms</div>
      <div class="card-value" style="font-size: 12px; font-weight: 600;">{symptoms_str}</div>
      <div class="card-sub">{len(p['reported_symptoms'])} symptoms reported</div>
    </div>
  </div>

  <div class="section-title">Wearable Physiological Biomarkers (TRL 4 Prototype)</div>
  <div class="grid-4">
    <div class="card">
      <div class="card-label">Resting Heart Rate</div>
      <div class="card-value">{v['heart_rate_bpm'] or '--'} <span style="font-size: 12px; font-weight: normal;">bpm</span></div>
      <div class="card-sub">MAX30102 Optical PPG</div>
    </div>
    <div class="card">
      <div class="card-label">Autonomic HRV (SDNN)</div>
      <div class="card-value">{v['sdnn_ms'] or '--'} <span style="font-size: 12px; font-weight: normal;">ms</span></div>
      <div class="card-sub">RMSSD: {v['rmssd_ms'] or '--'} ms</div>
    </div>
    <div class="card">
      <div class="card-label">Vascular Stiffness (SPI)</div>
      <div class="card-value">{v['arterial_stiffness_spi'] or '--'}/100</div>
      <div class="card-sub">Pulse morphology reflection</div>
    </div>
    <div class="card">
      <div class="card-label">Electrodermal Arousal</div>
      <div class="card-value">{v['skin_conductance_us'] or '--'} <span style="font-size: 12px; font-weight: normal;">&mu;S</span></div>
      <div class="card-sub">Grove GSR Conductance</div>
    </div>
  </div>

  <div class="section-title">Deterministic Clinical Safety Engine Findings</div>
  <div class="card" style="border-left: 4px solid {status_color};">
    <div style="font-size: 15px; font-weight: 700; color: #2D3748; margin-bottom: 8px;">
      {s['headline']}
    </div>
    {f"<div><strong>Active Safety Alerts:</strong><ul>{alerts_html}</ul></div>" if s['alerts'] else ""}
    {f"<div style='margin-top: 8px;'><strong>Required Clinical Actions:</strong><ul>{actions_html}</ul></div>" if s['actions'] else ""}
    {f"<div style='margin-top: 8px;'><strong>Clinical Rationale:</strong><ul>{reasons_html}</ul></div>" if s['reasons'] else ""}
  </div>

  <div class="section-title">Machine Learning Risk Modeling (Maternal Health Cohort)</div>
  <div class="grid-2">
    <div class="card">
      <div class="card-label">ML Model Classification ({ai['algorithm']})</div>
      <div class="card-value" style="text-transform: capitalize;">{ai['predicted_risk']}</div>
      <div class="card-sub">High-Risk Statistical Probability: <strong>{ai['high_risk_prob_pct']}%</strong></div>
      <p style="margin: 8px 0 0 0; font-size: 11px; color: #718096;">
        {ai['notes']}
      </p>
    </div>
    <div class="card">
      <div class="card-label">Screening Heuristic Index (PSI)</div>
      <div class="card-value">{psi['psi_score'] or '--'}/100 &bull; {psi['psi_level']}</div>
      <div class="card-sub">Outcome: {psi['outcome'].get('answer', 'UNKNOWN')} ({psi['outcome'].get('level', 'n/a')})</div>
      <p style="margin: 8px 0 0 0; font-size: 11px; color: #718096;">
        {psi['outcome'].get('note', '')}
      </p>
    </div>
  </div>

  <div class="footer">
    Generated by Antigravity TRL 4 Maternal Monitoring Research Engine &bull; Non-Diagnostic Laboratory Proof-of-Concept &bull; {rep['generated_at']}
  </div>
</body>
</html>"""

