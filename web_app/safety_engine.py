"""
safety_engine.py
================
Medical Safety Rule Engine for TRL 4 Maternal Monitoring Research Prototype.

CLINICAL SAFETY PRINCIPLES:
1. Research Prototype Only: Not a diagnostic device. Clearly communicate limitations.
2. Hard Precedence: Clinical safety rules override ALL AI/ML predictions. A low AI
   risk score CANNOT downgrade an emergency blood pressure or red-flag symptom.
3. Quality Gating: Poor signal quality (motion, no finger, disconnected sensor)
   MUST result in "Unable to assess", NEVER "Low Risk".
4. Blood Pressure Thresholds (ACOG / NICE / ISSHP guidelines):
   - Severe: Systolic >= 160 or Diastolic >= 110 mmHg -> IMMEDIATE EMERGENCY CARE
   - Hypertensive: Systolic >= 140 or Diastolic >= 90 mmHg -> PROMPT SAME-DAY EVALUATION
   - Borderline: Systolic 130-139 or Diastolic 80-89 mmHg -> ATTENTION / RE-CHECK
5. Red-Flag Symptoms:
   - Severe headache, visual changes, upper right quadrant pain, dyspnea, seizure,
     fainting, reduced fetal movements, bleeding -> IMMEDIATE CLINICAL ESCALATION.
6. Gestational Window:
   - <20 weeks: Label sensor PSI as informational/baseline; maintain BP alerts.
"""

import time
from typing import Dict, List, Any, Optional

# Clinical thresholds
BP_SEVERE_SYS = 160
BP_SEVERE_DIA = 110
BP_HYPERTENSIVE_SYS = 140
BP_HYPERTENSIVE_DIA = 90
BP_BORDERLINE_SYS = 130
BP_BORDERLINE_DIA = 80
GESTATIONAL_MIN_WEEKS = 20.0
MAX_BP_AGE_HOURS = 24.0

URGENT_SYMPTOMS = {
    "severe_headache": "Severe or persistent headache",
    "vision": "Blurred vision, flashes, or spots",
    "upper_pain": "Upper right abdominal or epigastric pain",
    "breathless": "Shortness of breath or difficulty breathing",
    "chest": "Chest pain or tightness",
    "seizure": "Seizure or convulsion",
    "faint": "Fainting or severe dizziness",
    "fetal": "Marked reduction in fetal movements",
    "bleeding": "Vaginal bleeding"
}

WATCH_SYMPTOMS = {
    "swelling": "Sudden swelling of face, hands, or feet",
    "headache": "New or mild headache",
    "nausea": "New late-pregnancy nausea or vomiting",
    "weight_gain": "Sudden rapid fluid weight gain",
    "less_urine": "Significantly reduced urine output"
}

def classify_blood_pressure(sys: Optional[float], dia: Optional[float]) -> Dict[str, Any]:
    if sys is None or dia is None:
        return {"category": "MISSING", "level": 0, "label": "No cuff reading", "description": "No recent blood pressure measurement available."}
    
    sys = float(sys)
    dia = float(dia)
    
    if sys >= BP_SEVERE_SYS or dia >= BP_SEVERE_DIA:
        return {
            "category": "SEVERE_HYPERTENSION",
            "level": 3,
            "label": "Severe-Range BP",
            "is_emergency": True,
            "description": f"Cuff BP {sys:.0f}/{dia:.0f} mmHg is in the severe hypertensive range (≥160/110 mmHg). Immediate hospital assessment required."
        }
    elif sys >= BP_HYPERTENSIVE_SYS or dia >= BP_HYPERTENSIVE_DIA:
        return {
            "category": "HYPERTENSION",
            "level": 2,
            "label": "Hypertensive-Range BP",
            "is_emergency": False,
            "description": f"Cuff BP {sys:.0f}/{dia:.0f} mmHg meets clinical criteria for gestational hypertension (≥140/90 mmHg). Contact doctor/midwife today."
        }
    elif sys >= BP_BORDERLINE_SYS or dia >= BP_BORDERLINE_DIA:
        return {
            "category": "BORDERLINE",
            "level": 1,
            "label": "Borderline BP",
            "is_emergency": False,
            "description": f"Cuff BP {sys:.0f}/{dia:.0f} mmHg is slightly elevated (130-139 / 80-89 mmHg). Rest 15 minutes and repeat measurement."
        }
    else:
        return {
            "category": "NORMOTENSIVE",
            "level": 0,
            "label": "Normal BP",
            "is_emergency": False,
            "description": f"Cuff BP {sys:.0f}/{dia:.0f} mmHg is within normal limits. Continue routine monitoring."
        }


def evaluate_clinical_safety(
    profile: Dict[str, Any],
    sensor_summary: Dict[str, Any],
    ai_risk_assessment: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Evaluates patient state using deterministic clinical safety rules.
    Takes precedence over any machine learning or heuristic score.
    """
    alerts = []
    actions = []
    reasons = []
    escalation_tier = "GREEN"  # GREEN, YELLOW (ATTENTION), RED (ALERT), CRITICAL (EMERGENCY)
    headline = "Readings within acceptable parameters"
    
    # 1. Inspect Gestational Age
    weeks = profile.get("weeks")
    is_early = weeks is not None and weeks < GESTATIONAL_MIN_WEEKS
    if weeks is None:
        reasons.append("Gestational age is not entered. Clinical screening is most specific after 20 weeks.")
    elif is_early:
        reasons.append(f"Gestational age is {weeks:.0f} weeks. Preeclampsia is clinically defined after 20 weeks; findings are considered baseline/informational.")
        
    # 2. Inspect Cuff Blood Pressure
    bp = profile.get("bp")
    bp_eval = None
    fresh_bp = False
    if bp:
        ts = bp.get("ts", time.time())
        age_hours = (time.time() - ts) / 3600.0
        fresh_bp = age_hours <= MAX_BP_AGE_HOURS
        bp_eval = classify_blood_pressure(bp.get("sys"), bp.get("dia"))
        
        if not fresh_bp:
            reasons.append(f"Previous BP reading ({bp.get('sys')}/{bp.get('dia')}) is {age_hours:.1f} hours old. Recent cuff BP required.")
        else:
            if bp_eval["category"] == "SEVERE_HYPERTENSION":
                escalation_tier = "CRITICAL"
                headline = "Severe-range blood pressure — Seek emergency care now"
                alerts.append("CRITICAL: Systolic ≥ 160 or Diastolic ≥ 110 mmHg detected.")
                actions.append("Go immediately to the nearest maternity triage, emergency obstetric unit, or call emergency services.")
                actions.append("Do not wait for symptoms or sensor readings before seeking immediate medical help.")
            elif bp_eval["category"] == "HYPERTENSION":
                if escalation_tier != "CRITICAL":
                    escalation_tier = "RED"
                    headline = "Raised blood pressure in pregnancy — Contact doctor today"
                alerts.append("ALERT: Blood pressure meets clinical criteria for pregnancy-induced hypertension (≥140/90 mmHg).")
                actions.append("Rest seated for 15 minutes and repeat measurement with a validated arm cuff.")
                actions.append("Contact your obstetrician, midwife, or maternity assessment unit for a same-day review.")
            elif bp_eval["category"] == "BORDERLINE":
                if escalation_tier == "GREEN":
                    escalation_tier = "YELLOW"
                    headline = "Blood pressure slightly elevated — Repeat measurement"
                actions.append("Re-check blood pressure later today and note trend in your maternity record.")
    else:
        reasons.append("No cuff blood pressure entered. A wrist optical sensor cannot diagnose hypertension.")
        actions.append("Measure your blood pressure with a validated upper-arm cuff and record it in the Pregnancy Profile.")

    # 3. Inspect Symptoms (Strict Override)
    reported_symptoms = profile.get("symptoms", [])
    urgent_found = [s for s in reported_symptoms if s in URGENT_SYMPTOMS]
    watch_found = [s for s in reported_symptoms if s in WATCH_SYMPTOMS]
    
    if urgent_found:
        urgent_labels = [URGENT_SYMPTOMS[s] for s in urgent_found]
        if escalation_tier != "CRITICAL":
            escalation_tier = "RED"
            headline = "Warning symptoms reported — Seek prompt medical evaluation"
        alerts.append(f"URGENT SYMPTOMS: {', '.join(urgent_labels)}.")
        actions.append("Warning symptoms in pregnancy can signify preeclampsia or fetal distress. Seek immediate clinical assessment regardless of sensor scores.")
        reasons.append(f"Patient reported {len(urgent_found)} red-flag symptom(s): {', '.join(urgent_labels)}.")
        
    if watch_found:
        watch_labels = [WATCH_SYMPTOMS[s] for s in watch_found]
        if escalation_tier == "GREEN":
            escalation_tier = "YELLOW"
            headline = "Symptoms to report to clinical team"
        reasons.append(f"Watch symptoms reported: {', '.join(watch_labels)}.")
        actions.append("Report secondary symptoms to your midwife or obstetrician today.")

    # Combined Raised BP + Symptoms escalation
    if fresh_bp and bp_eval and bp_eval["category"] in ("HYPERTENSION", "SEVERE_HYPERTENSION") and (urgent_found or watch_found):
        if escalation_tier != "CRITICAL":
            escalation_tier = "RED"
            headline = "Raised blood pressure with maternal symptoms — Urgent assessment needed"
        actions.insert(0, "Combination of hypertension with maternal symptoms strongly warrants immediate maternity assessment.")

    # 4. Sensor Quality & Gating Logic
    # If the sensor signal is invalid, DO NOT claim "Low Risk"
    finger = sensor_summary.get("finger", False)
    motion_level = sensor_summary.get("motion_level", "Heavy")
    sensor_connected = sensor_summary.get("connected", False)
    clean_beats = sensor_summary.get("clean_beats", 0)
    
    sensor_verdict = "OK"
    if not sensor_connected:
        sensor_verdict = "DISCONNECTED"
        reasons.append("Wearable sensor is disconnected.")
    elif not finger:
        sensor_verdict = "NO_FINGER"
        reasons.append("Optical sensor does not detect contact (low photoplethysmogram DC level).")
    elif motion_level == "Heavy":
        sensor_verdict = "MOTION_GATED"
        reasons.append(f"Excessive motion artifact detected ({sensor_summary.get('acc_rms', 0):.2f} g RMS). Adaptive filter holding.")
    elif clean_beats < 4:
        sensor_verdict = "INSUFFICIENT_BEATS"
        reasons.append("Waiting for stable beat morphology (fewer than 4 validated beats in window).")

    # If sensors are gated, what should the overall status show?
    final_status = "GOOD"
    if escalation_tier == "CRITICAL":
        final_status = "EMERGENCY_ALERT"
    elif escalation_tier == "RED":
        final_status = "CLINICAL_ALERT"
    elif escalation_tier == "YELLOW":
        final_status = "ATTENTION"
    else:
        # No clinical alerts. Look at sensor gating.
        if sensor_verdict != "OK":
            final_status = "UNABLE_TO_ASSESS"
            if sensor_verdict == "NO_FINGER":
                headline = "No finger detected on sensor"
                actions.append("Ensure wrist/finger sensor is properly aligned with gentle, stable pressure.")
            elif sensor_verdict == "MOTION_GATED":
                headline = "Too much movement for reliable signal"
                actions.append("Sit down comfortably, rest forearm flat on table, and remain still for 10-15 seconds.")
            elif sensor_verdict == "DISCONNECTED":
                headline = "Sensor disconnected"
                actions.append("Connect the ESP32 wearable via USB or activate Simulation Mode in Device Settings.")
            else:
                headline = "Warming up sensor analysis buffer..."
                actions.append("Allow 10 seconds of continuous clean signal for algorithmic baseline.")
        else:
            # Sensors are clean and no clinical alerts
            psi = sensor_summary.get("psi")
            if psi is not None and psi >= 60:
                final_status = "ATTENTION"
                headline = "Elevated vascular stiffness pattern detected"
                reasons.append(f"Screening Index (PSI: {psi:.0f}/100) indicates increased arterial reflection or autonomic shift.")
                actions.append("Check blood pressure with a validated upper-arm cuff to verify.")
            elif psi is not None and psi >= 35:
                final_status = "ATTENTION"
                headline = "Moderate screening pattern — Continue tracking"
                reasons.append(f"Screening Index (PSI: {psi:.0f}/100) is borderline.")
            else:
                final_status = "GOOD"
                headline = "Reassuring physiological screening pattern"
                actions.append("Maintain routine antenatal appointments and seek medical review if symptoms arise.")

    # 5. Check if AI predicted low risk while clinical safety fired
    ai_overridden = False
    if ai_risk_assessment and ai_risk_assessment.get("predicted_risk") == "low risk" and escalation_tier in ("RED", "CRITICAL"):
        ai_overridden = True
        reasons.append("SAFETY OVERRIDE: Clinical safety engine escalated alert despite low statistical ML output.")

    return {
        "status": final_status,
        "escalation_tier": escalation_tier,
        "headline": headline,
        "alerts": alerts,
        "actions": actions,
        "reasons": reasons,
        "sensor_verdict": sensor_verdict,
        "bp_evaluation": bp_eval,
        "ai_overridden": ai_overridden,
        "safety_guarantee": "Deterministic clinical safety rules strictly enforce patient escalation."
    }

