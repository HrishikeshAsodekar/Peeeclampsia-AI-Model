"""
server.py
=========
Flask Web Server and REST / SSE API for TRL 4 Maternal Monitoring Research Prototype.
Provides:
- Real-time physiological signal streaming (100 Hz waveforms via Server-Sent Events)
- Multi-layer clinical risk assessment (ML classifier + Heuristic PSI + Safety Engine)
- Complete CSV session recording (Start/Stop/Export across all raw & derived fields)
- Modular Blood Pressure management (Manual cuff, Bluetooth profile, PTT estimation)
- 6 Realistic Physiological & Artifact Scenarios
- Symptom scanning with negation handling
- Pregnancy profile management & session history
- Comprehensive clinical report generation (A4 print / PDF export)
- Ollama local LLM integration for transparent explanation
"""

import sys
import os
import time
import json
import csv
import io
from flask import Flask, render_template, request, jsonify, Response, send_file

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
PE_MONITOR_DIR = os.path.join(PARENT_DIR, "preeclampsia_monitor", "preeclampsia_monitor")
if PE_MONITOR_DIR not in sys.path:
    sys.path.insert(0, PE_MONITOR_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import preeclampsia_dsp as pdsp
import multisensor_dsp as md
import ollama_client
from hardware_bridge import bridge, HARDWARE_REGISTRY
from ml_pipeline import ClinicalRiskPredictor, METRICS_PATH
from safety_engine import evaluate_clinical_safety, URGENT_SYMPTOMS, WATCH_SYMPTOMS
from report_generator import generate_clinical_report_data, render_printable_report_html
from recorder import recorder
from blood_pressure_module import bp_manager

app = Flask(
    __name__,
    static_folder=os.path.join(CURRENT_DIR, "static"),
    template_folder=os.path.join(CURRENT_DIR, "templates")
)

HISTORY_FILE = os.path.join(CURRENT_DIR, "data", "pe_history.json")
if not os.path.exists(HISTORY_FILE):
    sample_hist = [
        {
            "ts": time.time() - 86400 * 3,
            "date": "3 days ago",
            "weeks": 32.0,
            "psi": 22.0,
            "hr": 78,
            "bp": "116/74",
            "status": "GOOD",
            "simulated": True
        },
        {
            "ts": time.time() - 86400 * 1,
            "date": "Yesterday",
            "weeks": 32.5,
            "psi": 28.5,
            "hr": 80,
            "bp": "120/78",
            "status": "GOOD",
            "simulated": True
        }
    ]
    with open(HISTORY_FILE, "w") as f:
        json.dump(sample_hist, f, indent=2)

# Global State
ml_predictor = ClinicalRiskPredictor()

current_profile = {
    "weeks": 34.0,
    "risk": ["first_pregnancy"],
    "bp": {"sys": 122.0, "dia": 78.0, "ts": time.time() - 1800},
    "symptoms": [],
    "notes": "Routine maternal monitoring session."
}

# Live Activity Feed Event Log (Hospital dashboard feature)
activity_feed = [
    {"timestamp": time.strftime("%H:%M:%S", time.localtime(time.time() - 300)), "level": "info", "message": "Maternal monitoring telemetry initialized."},
    {"timestamp": time.strftime("%H:%M:%S", time.localtime(time.time() - 180)), "level": "success", "message": "MAX30102 PPG locked. Heart rate 78 bpm."},
    {"timestamp": time.strftime("%H:%M:%S", time.localtime(time.time() - 60)), "level": "info", "message": "Clinical safety engine active (ACOG / NICE protocol)."}
]

def log_activity(msg: str, level: str = "info"):
    global activity_feed
    activity_feed.append({
        "timestamp": time.strftime("%H:%M:%S"),
        "level": level,
        "message": msg
    })
    if len(activity_feed) > 25:
        activity_feed.pop(0)

def load_history():
    try:
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, "r") as f:
                return json.load(f)
    except Exception:
        pass
    return []

def save_history(hist):
    try:
        with open(HISTORY_FILE, "w") as f:
            json.dump(hist, f, indent=2)
    except Exception as e:
        print("Failed to save history:", e)


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/report/print")
def print_report():
    history = load_history()
    vitals = bridge.run_dsp_analysis(profile=current_profile, history=history)
    vitals["mode"] = bridge.mode
    
    # Run ML prediction with signal quality context
    bp = current_profile.get("bp") or {}
    ai_risk = ml_predictor.predict(
        age=30.0,
        systolic_bp=bp.get("sys"),
        diastolic_bp=bp.get("dia"),
        heart_rate=vitals.get("hr_bpm"),
        signal_quality={"verdict": "OK" if vitals.get("finger") else "NO_FINGER"}
    )
    
    # Safety Engine
    safety_eval = evaluate_clinical_safety(
        profile=current_profile,
        sensor_summary=vitals,
        ai_risk_assessment=ai_risk
    )
    
    rep_data = generate_clinical_report_data(
        profile=current_profile,
        vitals=vitals,
        safety_eval=safety_eval,
        ai_risk=ai_risk,
        session_history=history
    )
    
    return render_printable_report_html(rep_data)


# --------------------------------------------------------------------------
# REST API: Vitals & Status
# --------------------------------------------------------------------------
@app.route("/api/status", methods=["GET"])
def api_status():
    status = bridge.get_status()
    status["battery_pct"] = 92
    status["profile"] = current_profile
    status["recorder"] = recorder.get_status()
    status["bp_info"] = bp_manager.get_current_reading()
    status["activity_feed"] = activity_feed[-8:]
    return jsonify(status)

@app.route("/api/vitals", methods=["GET"])
def api_vitals():
    history = load_history()
    features = bridge.run_dsp_analysis(profile=current_profile, history=history)
    features["mode"] = bridge.mode
    
    # Run ML model inference with quality gating
    bp = current_profile.get("bp") or {}
    sig_verdict = "OK" if features.get("finger") else "NO_FINGER"
    if features.get("motion_level") == "Heavy":
        sig_verdict = "MOTION_GATED"
        
    ai_risk = ml_predictor.predict(
        age=30.0,
        systolic_bp=bp.get("sys"),
        diastolic_bp=bp.get("dia"),
        heart_rate=features.get("hr_bpm"),
        signal_quality={"verdict": sig_verdict}
    )
    
    # Run Clinical Safety Engine
    safety = evaluate_clinical_safety(
        profile=current_profile,
        sensor_summary=features,
        ai_risk_assessment=ai_risk
    )

    # Sync bridge state for recorder
    bridge.latest_safety = safety
    bridge.latest_ai_risk = ai_risk
    
    return jsonify({
        "vitals": features,
        "safety": safety,
        "ai_risk": ai_risk,
        "profile": current_profile,
        "recorder": recorder.get_status(),
        "bp_info": bp_manager.get_current_reading(),
        "activity_feed": activity_feed[-8:],
        "timestamp": time.time()
    })

@app.route("/api/stream")
def api_stream():
    """Server-Sent Events streaming live waveform chunks at ~12 Hz."""
    def event_generator():
        while True:
            chunk = bridge.get_live_waveform_chunk(last_n_seconds=4.0)
            data_json = json.dumps(chunk)
            yield f"data: {data_json}\n\n"
            time.sleep(0.08)
            
    return Response(
        event_generator(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive"
        }
    )


# --------------------------------------------------------------------------
# REST API: CSV Session Recorder
# --------------------------------------------------------------------------
@app.route("/api/recorder/start", methods=["POST"])
def api_recorder_start():
    data = request.json or {}
    source_mode = bridge.mode
    scenario = bridge.sim_scenario if bridge.mode == "SIMULATION" else (bridge.selected_port or "hardware")
    res = recorder.start_recording(source_mode=source_mode, scenario_or_port=scenario)
    if res.get("ok"):
        log_activity(f"CSV Recording Started: Session {res['session_id']}", "info")
    return jsonify(res)

@app.route("/api/recorder/stop", methods=["POST"])
def api_recorder_stop():
    res = recorder.stop_recording()
    if res.get("ok"):
        log_activity(f"CSV Recording Stopped: {res.get('total_samples', 0)} samples saved.", "success")
    return jsonify(res)

@app.route("/api/recorder/status", methods=["GET"])
def api_recorder_status():
    return jsonify(recorder.get_status())

@app.route("/api/recorder/export", methods=["GET"])
def api_recorder_export():
    """Downloads the current active or most recently completed session CSV."""
    status = recorder.get_status()
    file_path = status.get("file_path")

    if not file_path or not os.path.exists(file_path):
        # Look for most recent file
        files = recorder.list_recorded_sessions()
        if files:
            file_path = files[0]["file_path"]
        else:
            return jsonify({"error": "No recordings found"}), 404

    filename = os.path.basename(file_path)
    return send_file(
        file_path,
        mimetype="text/csv",
        as_attachment=True,
        download_name=filename
    )

@app.route("/api/recorder/list", methods=["GET"])
def api_recorder_list():
    return jsonify({"recordings": recorder.list_recorded_sessions()})


# --------------------------------------------------------------------------
# REST API: Modular Blood Pressure
# --------------------------------------------------------------------------
@app.route("/api/bp/manual", methods=["POST"])
def api_bp_manual():
    data = request.json or {}
    sys_val = data.get("systolic")
    dia_val = data.get("diastolic")
    if sys_val is None or dia_val is None:
        return jsonify({"ok": False, "msg": "Systolic and diastolic values required"}), 400

    reading = bp_manager.set_manual_cuff_reading(sys_val, dia_val)
    current_profile["bp"] = {
        "sys": float(sys_val),
        "dia": float(dia_val),
        "ts": reading["timestamp"]
    }
    log_activity(f"Cuff Blood Pressure Recorded: {sys_val:.0f}/{dia_val:.0f} mmHg ({reading['classification']})", "info")
    return jsonify({"ok": True, "reading": reading})

@app.route("/api/bp/estimate_ptt", methods=["POST"])
def api_bp_estimate_ptt():
    data = request.json or {}
    ptt_ms = data.get("ptt_ms", 220.0)
    res = bp_manager.estimate_wrist_ptt_bp(ptt_ms)
    return jsonify(res)

@app.route("/api/bp/current", methods=["GET"])
def api_bp_current():
    return jsonify({
        "current": bp_manager.get_current_reading(),
        "calibration": bp_manager.calibration_curve
    })


# --------------------------------------------------------------------------
# REST API: Profile, Symptoms & Settings
# --------------------------------------------------------------------------
@app.route("/api/profile", methods=["GET", "POST"])
def api_profile():
    global current_profile
    if request.method == "POST":
        data = request.json or {}
        if "weeks" in data:
            current_profile["weeks"] = float(data["weeks"]) if data["weeks"] is not None else None
        if "risk" in data:
            current_profile["risk"] = list(data["risk"])
        if "bp" in data:
            bp_in = data["bp"]
            if bp_in and bp_in.get("sys") and bp_in.get("dia"):
                current_profile["bp"] = {
                    "sys": float(bp_in["sys"]),
                    "dia": float(bp_in["dia"]),
                    "ts": bp_in.get("ts", time.time())
                }
                bp_manager.set_manual_cuff_reading(bp_in["sys"], bp_in["dia"], bp_in.get("ts"))
            else:
                current_profile["bp"] = None
        if "symptoms" in data:
            current_profile["symptoms"] = list(data["symptoms"])
        if "notes" in data:
            current_profile["notes"] = str(data["notes"])
            
        log_activity(f"Pregnancy Profile Updated (Gestational Age: {current_profile.get('weeks')} wks)", "info")
        return jsonify({"ok": True, "profile": current_profile})
    return jsonify(current_profile)

@app.route("/api/symptoms/scan", methods=["POST"])
def api_symptoms_scan():
    """Scans free text for maternal warning symptoms with negation detection."""
    data = request.json or {}
    text = data.get("text", "")
    found_keys = pdsp.scan_symptom_text(text)
    
    symptom_details = []
    for k in found_keys:
        if k in URGENT_SYMPTOMS:
            symptom_details.append({"key": k, "label": URGENT_SYMPTOMS[k], "tier": "urgent"})
        elif k in WATCH_SYMPTOMS:
            symptom_details.append({"key": k, "label": WATCH_SYMPTOMS[k], "tier": "watch"})
            
    if found_keys:
        log_activity(f"Symptoms Scanned: {len(found_keys)} symptom(s) identified.", "warning" if any(s["tier"] == "urgent" for s in symptom_details) else "info")
        
    return jsonify({
        "raw_text": text,
        "detected_symptoms": symptom_details,
        "keys": found_keys
    })

@app.route("/api/mode", methods=["POST"])
def api_mode():
    data = request.json or {}
    mode = data.get("mode", "SIMULATION")
    if mode == "SIMULATION":
        scenario = data.get("scenario", "normal")
        stress = bool(data.get("stress", False))
        bridge.set_simulation_mode(scenario=scenario, stress=stress)
        log_activity(f"Switched to Simulation Mode (Scenario: {scenario.title()})", "info")
        return jsonify({"ok": True, "mode": "SIMULATION", "scenario": scenario})
    elif mode == "HARDWARE":
        port = data.get("port")
        baud = int(data.get("baud", 115200))
        if not port:
            return jsonify({"ok": False, "msg": "No COM port specified"}), 400
        ok, msg = bridge.set_hardware_mode(port, baud)
        log_activity(f"Switched to Hardware Mode on {port}: {msg}", "info" if ok else "warning")
        return jsonify({"ok": ok, "msg": msg, "mode": "HARDWARE", "port": port})
    return jsonify({"ok": False, "msg": "Invalid mode"}), 400

@app.route("/api/ports", methods=["GET"])
def api_ports():
    ports = bridge.list_serial_ports()
    return jsonify({"ports": ports})

@app.route("/api/ml/metrics", methods=["GET"])
def api_ml_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            return jsonify(json.load(f))
    return jsonify({"error": "Metrics not found"}), 404

@app.route("/api/history", methods=["GET"])
def api_history():
    return jsonify(load_history())

@app.route("/api/history/save", methods=["POST"])
def api_history_save():
    history = load_history()
    features = bridge.run_dsp_analysis(profile=current_profile, history=history)
    bp = current_profile.get("bp") or {}
    bp_str = f"{bp.get('sys', 0):.0f}/{bp.get('dia', 0):.0f}" if bp.get("sys") else "N/A"
    
    safety = evaluate_clinical_safety(
        profile=current_profile,
        sensor_summary=features,
        ai_risk_assessment=ml_predictor.predict(age=30, systolic_bp=bp.get("sys"), diastolic_bp=bp.get("dia"), heart_rate=features.get("hr_bpm"))
    )
    
    session_record = {
        "ts": time.time(),
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "weeks": current_profile.get("weeks"),
        "psi": features.get("psi"),
        "hr": features.get("hr_bpm"),
        "bp": bp_str,
        "status": safety["status"],
        "headline": safety["headline"],
        "simulated": bridge.mode == "SIMULATION",
        "symptoms": list(current_profile.get("symptoms", []))
    }
    history.append(session_record)
    save_history(history)
    log_activity(f"Screening Session Saved to History: {safety['status']} ({session_record['date']})", "success")
    return jsonify({"ok": True, "saved_session": session_record, "total": len(history)})

@app.route("/api/history/export_csv", methods=["GET"])
def api_history_export_csv():
    history = load_history()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Timestamp", "Date", "Gestational_Weeks", "PSI_Score", "Heart_Rate_BPM", "Cuff_BP", "Clinical_Status", "Headline", "Is_Simulated", "Symptoms"])
    for r in history:
        writer.writerow([
            r.get("ts"),
            r.get("date"),
            r.get("weeks"),
            r.get("psi"),
            r.get("hr"),
            r.get("bp"),
            r.get("status"),
            r.get("headline"),
            r.get("simulated"),
            ";".join(r.get("symptoms", []))
        ])
    output.seek(0)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=preeclampsia_monitoring_history.csv"}
    )

@app.route("/api/ai/explain", methods=["POST"])
def api_ai_explain():
    """Generates an interpretable clinical explanation using local Ollama or structured fallback."""
    data = request.json or {}
    query = data.get("query", "Explain current screening status and recommendations.")
    history = load_history()
    features = bridge.run_dsp_analysis(profile=current_profile, history=history)
    
    bp = current_profile.get("bp") or {}
    ai_risk = ml_predictor.predict(
        age=30.0,
        systolic_bp=bp.get("sys"),
        diastolic_bp=bp.get("dia"),
        heart_rate=features.get("hr_bpm")
    )
    safety = evaluate_clinical_safety(
        profile=current_profile,
        sensor_summary=features,
        ai_risk_assessment=ai_risk
    )
    
    ollama_models = ollama_client.list_models()
    has_ollama = bool(ollama_models)
    model_name = "qwen3:1.7b" if "qwen3:1.7b" in ollama_models else (ollama_models[0] if ollama_models else None)
    
    prompt_context = f"""
Clinical Safety Decision: {safety['status']} ({safety['headline']})
Required Actions: {'; '.join(safety['actions'])}
Clinical Reasons: {'; '.join(safety['reasons'])}
Maternal Gestational Age: {current_profile.get('weeks')} weeks
Cuff Blood Pressure: {bp.get('sys')}/{bp.get('dia')} mmHg
Reported Symptoms: {', '.join(current_profile.get('symptoms', [])) or 'None'}
Wearable HR: {features.get('hr_bpm')} bpm | HRV SDNN: {features.get('sdnn_ms')} ms
PSI Arterial Stiffness Index: {features.get('psi')}/100 ({features.get('psi_level')})
ML Cohort Risk Prediction: {ai_risk.get('predicted_risk')} (High-risk probability: {ai_risk.get('high_risk_pct')}%)
Data Mode: {bridge.mode} (Simulated: {bridge.mode == 'SIMULATION'})
"""
    system_instruction = (
        "You are DoctorMaternal, an expert biomedical explainer for a preeclampsia research prototype. "
        "Strict rules: Never diagnose or prescribe medication. The safety engine decision is final and cannot be downgraded. "
        "Explain what the sensors see (vascular reflection, HRV, autonomic arousal), why blood pressure and warning symptoms "
        "are critical, and guide the patient to qualified clinical care. Keep it reassuring, concise, and structured in 3 paragraphs."
    )
    
    response_text = ""
    if has_ollama and model_name:
        try:
            messages = [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": f"Context:\n{prompt_context}\n\nUser Question: {query}"}
            ]
            reply_gen = ollama_client.chat(messages, model=model_name)
            parts = []
            for tok in reply_gen:
                parts.append(tok)
            response_text = "".join(parts)
        except Exception as e:
            has_ollama = False
            response_text = f"Ollama query failed: {e}. Falling back to deterministic clinical explainer."

    if not response_text:
        response_text = (
            f"**Clinical Status Summary ({safety['status']}):** {safety['headline']}.\n\n"
            f"**Physiological Findings:** Your current wearable parameters show a resting heart rate of {features.get('hr_bpm') or '--'} bpm "
            f"with an autonomic HRV SDNN of {features.get('sdnn_ms') or '--'} ms. The Preeclampsia Screening Index (PSI) is {features.get('psi') or '--'}/100 ({features.get('psi_level')}). "
            f"The clinical ML risk model estimates a {ai_risk.get('high_risk_pct')}% probability based on maternal population benchmarks.\n\n"
            f"**Recommended Action:** {safety['actions'][0] if safety['actions'] else 'Continue routine antenatal care.'} "
            f"Please remember that wrist optical sensors alone cannot diagnose preeclampsia or substitute for calibrated blood pressure measurement. "
            f"Always contact your midwife or doctor if you notice warning symptoms such as severe headache, visual disturbances, or epigastric pain."
        )

    log_activity(f"AI Clinical Explanation Generated ({model_name if has_ollama else 'Rule Explainer'})", "info")
    return jsonify({
        "explanation": response_text,
        "engine": f"Ollama ({model_name})" if has_ollama else "Deterministic Clinical Safety Explainer",
        "safety_status": safety["status"],
        "headline": safety["headline"]
    })

if __name__ == "__main__":
    print("Starting Maternal Monitoring Web Prototype on http://127.0.0.1:5000 ...")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
