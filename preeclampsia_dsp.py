"""
preeclampsia_dsp.py
===================
Preeclampsia-specific screening + decision logic (no GUI, no serial).

It sits ON TOP of the unchanged vascular-project modules:
    stiffness_dsp.py    beat detection, HRV, waveform morphology, stiffness proxy
    multisensor_dsp.py  MPU6050 motion cancellation (NLMS), GSR analysis, SpO2

so the sensors and the raw readings are exactly the same as in the vascular
stiffness project. What is new here:

  1. Preeclampsia Screening Index (PSI, 0-100) - a transparent heuristic that
     combines what a finger PPG / GSR / MPU6050 setup CAN see:
        * vascular load   (stiffness proxy: early/strong reflected wave)   50 %
        * autonomic state (low HRV + raised resting HR)                    30 %
        * sympathetic arousal (GSR)                                        12 %
        * oxygen (uncalibrated SpO2)                                        8 %
     plus up to +15 points for known clinical risk factors.
     Rationale from the literature: preeclampsia is associated with raised
     vascular resistance / arterial stiffness, reduced HRV and sympathetic
     over-activity. In normal pregnancy the arteries are vasodilated, so a
     "stiff-looking" pulse wave is more notable than in a non-pregnant person.

  2. Things the sensors CANNOT see, entered by the user instead:
        * blood pressure from a validated upper-arm cuff  (the real criterion)
        * gestational age (preeclampsia is defined after 20 weeks)
        * warning symptoms (severe headache, visual disturbance, upper
          abdominal pain, sudden swelling, ...)
        * risk factors (first pregnancy, previous preeclampsia, ...)

  3. A rule-based decision engine. The sensors alone NEVER produce an ALERT:
     ALERT comes only from a cuff BP in the hypertensive range, urgent
     symptoms, or a very high resting heart rate. The LLM explains, never decides.

HONESTY: educational heuristic, NOT a diagnostic tool. A finger sensor cannot
measure blood pressure or protein in urine, and preeclampsia can develop
within hours. Always confirm with a validated BP measurement and a clinician.
"""

import collections
import re
import time

import numpy as np

import multisensor_dsp as md

STATUS_COLORS = md.STATUS_COLORS

# ---------------------------------------------------------------- constants
PSI_LOW_MAX = 35.0               # < 35 Low, 35-60 Moderate, >= 60 Elevated
PSI_MOD_MAX = 60.0
PSI_WEIGHTS = {"vascular": 0.50, "autonomic": 0.30, "arousal": 0.12, "oxygen": 0.08}
CONTEXT_MAX_POINTS = 15.0        # risk factors can add at most this many PSI points
RISK_POINTS_FULL = 5.0           # risk-factor points that give the full context score
PREECLAMPSIA_MIN_WEEKS = 20.0
BP_FRESH_HOURS = 24.0
HISTORY_RISE_POINTS = 15.0       # PSI rise vs earlier sessions that triggers a note

# key -> (label, points)
RISK_FACTORS = {
    "first_pregnancy": ("First pregnancy", 1.0),
    "prev_pe":         ("Preeclampsia in a previous pregnancy", 2.0),
    "chronic_htn":     ("Chronic high blood pressure", 2.0),
    "diabetes":        ("Diabetes (before pregnancy)", 1.5),
    "kidney":          ("Kidney disease", 1.5),
    "autoimmune":      ("Autoimmune disease (e.g. lupus)", 1.5),
    "multiples":       ("Twins / multiple pregnancy", 1.0),
    "age35":           ("Age 35 or older", 0.5),
    "obesity":         ("BMI 30 or higher", 1.0),
    "family":          ("Mother or sister had preeclampsia", 1.0),
    "ivf":             ("Conceived with IVF", 0.5),
}

# key -> (label, tier, trigger phrases for the chat box)
#   tier "urgent": needs prompt medical assessment            -> ALERT
#   tier "watch" : report to the doctor/midwife today          -> ATTENTION
SYMPTOMS = {
    "severe_headache": ("Severe or persistent headache", "urgent",
                        ["severe headache", "bad headache", "terrible headache", "worst headache",
                         "persistent headache", "headache that won't go", "headache that wont go",
                         "headache that does not go"]),
    "vision":          ("Blurred vision, spots or flashing lights", "urgent",
                        ["blurred vision", "blurry vision", "seeing spots", "flashing lights",
                         "vision changes", "visual disturbance", "double vision", "spots in my vision"]),
    "upper_pain":      ("Pain in upper right abdomen / under the ribs", "urgent",
                        ["upper abdominal pain", "pain under my ribs", "pain under the ribs",
                         "upper right abdomen", "epigastric", "pain below my ribs",
                         "upper stomach pain", "pain in my upper stomach"]),
    "breathless":      ("Shortness of breath", "urgent",
                        ["shortness of breath", "short of breath", "can't breathe", "cant breathe",
                         "difficulty breathing", "trouble breathing"]),
    "chest":           ("Chest pain or tightness", "urgent", ["chest pain", "chest tightness"]),
    "seizure":         ("Seizure / convulsion", "urgent", ["seizure", "convulsion"]),
    "faint":           ("Fainting or severe dizziness", "urgent",
                        ["faint", "blacked out", "severe dizziness", "very dizzy"]),
    "fetal":           ("Baby moving much less than usual", "urgent",
                        ["baby not moving", "baby is not moving", "reduced fetal movement",
                         "decreased fetal movement", "baby moving less", "baby is moving less",
                         "less movement from the baby"]),
    "bleeding":        ("Vaginal bleeding", "urgent", ["vaginal bleeding", "bleeding"]),
    "swelling":        ("Sudden swelling of face / hands", "watch",
                        ["swollen face", "swollen hands", "puffy face", "puffy hands", "face swelling",
                         "swelling in my face", "swelling in my hands", "sudden swelling", "swelling"]),
    "headache":        ("Headache (mild / new)", "watch", ["headache"]),
    "nausea":          ("New nausea or vomiting (late pregnancy)", "watch", ["nausea", "vomiting"]),
    "weight_gain":     ("Sudden weight gain", "watch", ["sudden weight gain", "gained weight quickly"]),
    "less_urine":      ("Passing much less urine", "watch", ["less urine", "passing less urine"]),
}


# ---------------------------------------------------------------- profile helpers
def new_profile():
    """weeks: float|None | risk: set(keys) | bp: {'sys','dia','ts'}|None | symptoms: set(keys)"""
    return {"weeks": None, "risk": set(), "bp": None, "symptoms": set()}


def _negated(low, start):
    pre = low[max(0, start - 14):start]
    pre = re.split(r"[,.;]|\bbut\b|\band\b", pre)[-1]
    return bool(re.search(r"\b(no|not|never|without|none|neither)\b|n't\b", pre))


def scan_symptom_text(text):
    """Symptom keys mentioned (and not negated) in free text from the chat box."""
    low = (text or "").lower()
    found = set()
    for key, (_label, _tier, phrases) in SYMPTOMS.items():
        for ph in phrases:
            for m in re.finditer(re.escape(ph), low):
                if not _negated(low, m.start()):
                    found.add(key)
                    break
            if key in found:
                break
    if "severe_headache" in found:
        found.discard("headache")
    return sorted(found)


def symptom_labels(keys):
    return [SYMPTOMS[k][0] for k in keys if k in SYMPTOMS]


def classify_bp(sys_mmhg, dia_mmhg):
    """severe >=160/110 | hypertensive >=140/90 | borderline >=130/80 | normal"""
    if sys_mmhg >= 160 or dia_mmhg >= 110:
        return "severe"
    if sys_mmhg >= 140 or dia_mmhg >= 90:
        return "hypertensive"
    if sys_mmhg >= 130 or dia_mmhg >= 80:
        return "borderline"
    return "normal"


def context_score(profile):
    pts = sum(RISK_FACTORS[k][1] for k in profile.get("risk", ()) if k in RISK_FACTORS)
    return float(min(pts / RISK_POINTS_FULL, 1.0))


# ---------------------------------------------------------------- the index
def psi_level(v):
    if v is None:
        return "n/a"
    return "Low" if v < PSI_LOW_MAX else ("Moderate" if v < PSI_MOD_MAX else "Elevated")


def compute_psi(res, profile=None):
    """Preeclampsia Screening Index from one analysed window (md.analyze_window result)."""
    out = {"psi": None, "level": "n/a", "parts": {}, "meas": None, "ctx": 0.0}
    if not res or not res.get("ok"):
        return out
    parts = {}
    if res.get("index") is not None:
        parts["vascular"] = float(np.clip(res["index"] / 100.0, 0, 1))
    h = res.get("hrv")
    if h:
        sdnn_s = float(np.clip(1.0 - h["sdnn_ms"] / 80.0, 0, 1))
        hr_s = float(np.clip((h["hr_bpm"] - 80.0) / 30.0, 0, 1))
        parts["autonomic"] = 0.7 * sdnn_s + 0.3 * hr_s
    g = res.get("gsr", {})
    if g.get("has") and g.get("contact"):
        parts["arousal"] = float(np.clip(g["arousal_score"] / 100.0, 0, 1))
    if res.get("spo2") is not None:
        parts["oxygen"] = float(np.clip((96.0 - res["spo2"]) / 6.0, 0, 1))
    if "vascular" not in parts and "autonomic" not in parts:
        return out                              # not enough pulse information
    wsum = sum(PSI_WEIGHTS[k] for k in parts)
    meas = sum(PSI_WEIGHTS[k] * v for k, v in parts.items()) / wsum
    ctx = context_score(profile or new_profile())
    psi = float(np.clip(100.0 * meas + CONTEXT_MAX_POINTS * ctx, 0, 100))
    out.update(psi=psi, level=psi_level(psi), meas=100.0 * meas, ctx=ctx,
               parts={k: {"score": v, "weight": PSI_WEIGHTS[k] / wsum} for k, v in parts.items()})
    return out


class PsiSmoother:
    """Averages the PSI over the last ~12 s of VALID windows (still hand, finger present)
    so one noisy window cannot flip the status."""

    def __init__(self, n=24):
        self.buf = collections.deque(maxlen=n)

    def update(self, res, profile):
        p = compute_psi(res, profile)
        if (p["psi"] is not None and res.get("finger")
                and res["motion"]["level"] != "Heavy"):
            self.buf.append(p["psi"])
        return self.value()

    def value(self):
        return float(np.mean(self.buf)) if len(self.buf) >= 4 else None

    def clear(self):
        self.buf.clear()


# ---------------------------------------------------------------- decision engine
def _sensor_part(res, profile, psi_smooth, history, d):
    """Fills d with sensor-based reasons/actions. Returns severity 0/1/2, or None if gated
    (no finger / heavy motion / too few beats / still warming up)."""
    if not res or not res.get("ok"):
        d["reasons"].append((res or {}).get("msg", "Waiting for data..."))
        return None

    reasons, actions = [], []
    sev, rel = 0, 100.0
    mo, q, hrv, g = res["motion"], res["quality"], res["hrv"], res["gsr"]

    # ---- reliability gating (same philosophy as the vascular project) ----
    if not res["finger"]:
        d.update(status="NO FINGER", headline="No finger detected on the MAX30102", reliability=0)
        d["reasons"].append("IR level is very low - the finger is not covering the sensor.")
        d["actions"].append("Rest a fingertip gently but firmly on the sensor.")
        return None
    if mo["level"] == "Heavy":
        d.update(status="HOLD STILL", headline="Too much movement for a reliable reading", reliability=10)
        d["reasons"].append(f"MPU6050 motion is {mo['acc_rms_g']:.2f} g RMS (limit {md.MOTION_HEAVY_G} g). "
                            "The adaptive filter cannot repair this much artifact, so no sensor verdict is given.")
        d["actions"].append("Sit down, rest the hand on a table and keep it still for ~10 seconds.")
        return None
    if mo["level"] == "Light":
        rel -= 15
        reasons.append("Light movement detected - adaptive filter is active, confidence slightly reduced.")
    bq = q.get("beat_quality_pct")
    if bq is not None and bq < 90:
        rel -= (90 - bq) * 0.8
        reasons.append(f"Beat-to-beat regularity is only {bq:.0f}% - possible mis-detected beats.")
    if hrv is None:
        d.update(status="HOLD STILL", headline="Not enough clean heartbeats yet",
                 reliability=max(rel - 50, 5))
        d["reasons"] += reasons + ["Fewer than 4 stable beats found in the window."]
        d["actions"].append("Press the finger more steadily on the sensor and wait a few seconds.")
        return None

    hr, rmssd = hrv["hr_bpm"], hrv["rmssd_ms"]
    weeks = profile.get("weeks")
    early = weeks is not None and weeks < PREECLAMPSIA_MIN_WEEKS

    # ---- vitals (pregnancy raises resting HR a little, so the limits are the usual ones) ----
    spo2 = res.get("spo2")
    if spo2 is not None and spo2 < 94:
        sev = max(sev, 1)
        reasons.append(f"SpO2 estimate {spo2:.1f}% is low - this formula is uncalibrated, so treat it as a "
                       "prompt to re-check with a certified pulse oximeter (breathlessness in late pregnancy "
                       "is a warning sign, so do not ignore a real symptom).")
        actions.append("Re-measure SpO2 with a certified pulse oximeter.")
    if mo["level"] == "Still":
        if hr > 130:
            sev = max(sev, 2)
            reasons.append(f"Resting heart rate {hr:.0f} bpm is very high while you are still.")
        elif hr > 100:
            sev = max(sev, 1)
            reasons.append(f"Resting heart rate {hr:.0f} bpm is above the usual range (it runs a little "
                           "higher in pregnancy, but >100 at rest deserves a re-check).")
        elif hr < 50:
            sev = max(sev, 1)
            reasons.append(f"Heart rate {hr:.0f} bpm is below 50.")

    # ---- Preeclampsia Screening Index ----
    psi = compute_psi(res, profile)
    d["psi_parts"] = psi["parts"]
    use = psi_smooth if psi_smooth is not None else psi["psi"]
    lvl = psi_level(use)
    d["psi"], d["psi_level"] = use, lvl
    if use is not None:
        pp = psi["parts"]
        detail = ", ".join(f"{k} {100 * v['score']:.0f}%" for k, v in pp.items())
        reasons.append(f"Preeclampsia Screening Index {use:.0f}/100 -> {lvl} (components: {detail}"
                       + (f"; risk factors add {CONTEXT_MAX_POINTS * psi['ctx']:.0f} pts" if psi["ctx"] else "")
                       + ").")
        if early:
            reasons.append(f"Gestational age {weeks:.0f} weeks: preeclampsia is diagnosed from 20 weeks, "
                           "so this index is informational only at this stage.")
        else:
            if lvl == "Elevated":
                sev = max(sev, 1)
                reasons.append("The pulse-wave pattern (early/strong reflected wave, low HRV, raised heart "
                               "rate) resembles the pattern reported with preeclampsia. It cannot tell you "
                               "your blood pressure.")
                actions.append("Measure your blood pressure now with a validated upper-arm cuff (seated, "
                               "rested 5 minutes) and enter it in the Pregnancy Profile tab.")
            elif lvl == "Moderate":
                reasons.append("Moderate pattern - can be caused by posture, anxiety, caffeine or sensor "
                               "contact; worth tracking over several days.")
                actions.append("Repeat this screen at the same time of day and compare, and keep your "
                               "routine BP checks.")
    else:
        rel -= 20
        reasons.append("Waveform features (dicrotic notch) not found - screening index undetermined "
                       "for this window.")
    if weeks is None:
        reasons.append("Gestational age not entered - preeclampsia screening is meaningful from 20 weeks.")

    # ---- GSR / autonomic state ----
    stress_pts = 0
    if g.get("has") and g.get("contact"):
        if g["arousal"] == "High":
            stress_pts += 2
        elif g["arousal"] == "Moderate":
            stress_pts += 1
        if hr > 90:
            stress_pts += 1
        if rmssd < 20:
            stress_pts += 1
        d["stress"] = "Low" if stress_pts <= 1 else ("Moderate" if stress_pts == 2 else "High")
        reasons.append(f"GSR: {g['scr_rate']:.1f} skin-conductance responses/min, tonic {g['level_us']:.1f} uS "
                       f"-> arousal {g['arousal']}. Combined stress estimate: {d['stress']}.")
        if d["stress"] == "High":
            actions.append("Try 2 minutes of slow breathing (about 6 breaths/min), then measure again.")
        if g["arousal"] != "Low" and lvl in ("Moderate", "Elevated"):
            rel -= 10
            reasons.append("High sympathetic arousal (anxiety, pain, a rushed arrival) narrows finger vessels "
                           "and can exaggerate the pulse-wave pattern. Re-test when calm and seated.")
    elif g.get("has"):
        reasons.append("GSR electrodes do not seem to touch skin - stress estimate skipped.")
    else:
        reasons.append("No GSR data - stress estimate skipped.")

    # ---- trend against earlier saved sessions ----
    prev = [r["psi"] for r in (history or []) if r.get("psi") is not None][-5:]
    if use is not None and len(prev) >= 2 and not early:
        base = float(np.mean(prev))
        if use - base >= HISTORY_RISE_POINTS:
            sev = max(sev, 1)
            reasons.append(f"The index is {use - base:.0f} points higher than your average over the last "
                           f"{len(prev)} saved sessions ({base:.0f}). A rising trend matters more than one value.")
            actions.append("Tell your doctor or midwife about this rising trend at your next contact.")

    d["reliability"] = float(np.clip(rel, 0, 100))
    d["reasons"] += reasons
    d["actions"] += actions
    return sev


def _clinical_part(profile):
    """BP + symptoms (things the sensors cannot see). Returns (level, headline, reasons, actions, fresh_bp)
    with level 0 none / 1 attention / 2 alert."""
    reasons, actions = [], []
    level, headline = 0, None
    weeks = profile.get("weeks")
    early = weeks is not None and weeks < PREECLAMPSIA_MIN_WEEKS

    bp, fresh, bp_cls = profile.get("bp"), False, None
    if bp:
        age_h = (time.time() - bp["ts"]) / 3600.0
        fresh = age_h <= BP_FRESH_HOURS
        when = time.strftime("%H:%M", time.localtime(bp["ts"]))
        bp_cls = classify_bp(bp["sys"], bp["dia"])
        txt = f"Cuff BP {bp['sys']:.0f}/{bp['dia']:.0f} mmHg (entered {when})"
        if not fresh:
            reasons.append(txt + f" is {age_h:.0f} h old - not used for alerts. Please measure again.")
        elif bp_cls == "severe":
            level, headline = 2, "Severe-range blood pressure - seek emergency care now"
            reasons.append(txt + " is in the SEVERE range (systolic >=160 or diastolic >=110). In pregnancy "
                           "this needs urgent treatment.")
            actions.append("Go to the nearest hospital / maternity unit or call emergency services now. "
                           "Do not wait for the sensors or for symptoms.")
        elif bp_cls == "hypertensive":
            level, headline = 2, "Raised blood pressure in pregnancy - contact your doctor today"
            reasons.append(txt + " is at or above 140/90, the threshold used for hypertension in pregnancy "
                           "and a key criterion for preeclampsia after 20 weeks."
                           + (" (Before 20 weeks this may be chronic hypertension - it still needs a doctor.)"
                              if early else ""))
            actions.append("Rest 15 minutes seated, re-measure; if it is still >=140/90 call your doctor or "
                           "maternity unit the same day (go straight in if you also feel unwell).")
        elif bp_cls == "borderline":
            level, headline = 1, "Blood pressure slightly high - re-check soon"
            reasons.append(txt + " is in the borderline range (130-139 / 80-89).")
            actions.append("Re-measure later today and mention it at your next antenatal visit.")
        else:
            reasons.append(txt + " is in the normal range. A normal reading does not rule preeclampsia out - "
                           "it can develop quickly, so keep checking and watch for symptoms.")

    syms = [k for k in profile.get("symptoms", ()) if k in SYMPTOMS]
    urgent = [k for k in syms if SYMPTOMS[k][1] == "urgent"]
    watch = [k for k in syms if SYMPTOMS[k][1] == "watch"]
    hyper = fresh and bp_cls in ("hypertensive", "severe")
    if urgent:
        level = 2
        reasons.append("You reported: " + ", ".join(symptom_labels(urgent)) + ". In pregnancy these can be "
                       "warning signs of preeclampsia and need prompt medical assessment whatever the "
                       "sensors show.")
        actions.append("Contact your doctor / maternity unit immediately or go to the nearest emergency "
                       "department. For a seizure, severe breathlessness or heavy bleeding call emergency "
                       "services now.")
        if bp_cls != "severe":
            headline = "Warning symptoms reported - seek medical help now"
    if watch:
        reasons.append("You reported: " + ", ".join(symptom_labels(watch)) + ". Common in pregnancy, but "
                       "they can also be early signs of preeclampsia.")
        actions.append("Call your doctor or midwife today to report these symptoms.")
        if level == 0:
            level, headline = 1, "Symptoms to report to your doctor today"
    if hyper and syms and bp_cls != "severe" and not urgent:
        level, headline = 2, "Raised BP plus symptoms - get medical assessment today"
        actions.insert(0, "Raised blood pressure together with symptoms can mean preeclampsia: get assessed "
                          "at a maternity unit today rather than waiting.")
    return level, headline, reasons, actions, fresh


def _decision_core(res, profile=None, psi_smooth=None, history=None):
    """Fuse sensors + user-entered clinical data into one transparent decision dict:
    status, headline, reasons[], actions[], reliability, stress, psi, psi_level, psi_parts."""
    profile = profile or new_profile()
    d = {"status": "WARMING UP", "headline": "Collecting data...", "reasons": [], "actions": [],
         "reliability": 0, "stress": "n/a", "psi": None, "psi_level": "n/a", "psi_parts": {},
         "symptoms": symptom_labels(profile.get("symptoms", ()))}

    sensor_sev = _sensor_part(res, profile, psi_smooth, history, d)
    clevel, chead, creasons, cactions, fresh_bp = _clinical_part(profile)

    gate_status, gate_head = d["status"], d["headline"]
    d["reasons"] = creasons + d["reasons"]
    d["actions"] = cactions + d["actions"]
    if not fresh_bp:
        d["reasons"].append("No recent cuff blood-pressure reading entered. This device screens for risk "
                            "PATTERNS only - it cannot measure blood pressure or protein in urine.")
        if d["psi_level"] in ("Moderate", "Elevated") and not any("Measure your blood pressure" in a
                                                                    for a in d["actions"]):
            d["actions"].append("Measure your blood pressure with a validated upper-arm cuff and enter it "
                                "in the Pregnancy Profile tab.")

    if sensor_sev is None:                                   # sensors gated
        if clevel == 2:
            d["status"], d["headline"] = "ALERT", chead
        elif clevel == 1:
            d["status"], d["headline"] = "ATTENTION", chead
        else:
            d["status"], d["headline"] = gate_status, gate_head
        return d

    sev = max(sensor_sev, clevel)
    sensor_heads = {0: "Sensor readings look reassuring (screening only)",
                    1: "Some readings deserve attention",
                    2: "Abnormal pattern - consider seeing a doctor"}
    d["status"] = ("GOOD", "ATTENTION", "ALERT")[sev]
    d["headline"] = chead if (clevel > 0 and clevel >= sensor_sev) else sensor_heads[sev]
    if sev == 0 and d["psi_level"] == "Moderate":
        d["headline"] = "Sensor pattern mildly unusual - keep tracking (screening only)"
    if sev == 0:
        d["actions"].append("No action needed from the sensors. Keep your routine BP checks and report any "
                            "warning symptoms (severe headache, visual changes, upper abdominal pain, "
                            "sudden swelling) straight away.")
    elif sensor_sev == 2 and clevel < 2:
        d["actions"].append("Rest, re-measure after a few minutes; if it persists, contact your doctor.")
    return d


# ---------------------------------------------------------------- outcome (YES / NO + chance)
OUTCOME_YES_AT = 50.0            # chance >= this  -> answer "YES"
OUTCOME_WATCH_AT = 20.0          # chance >= this  -> "NO" but flagged as "watch"


def estimate_outcome(decision, profile=None, psi_hint=None):
    """Turns everything we know into ONE teaching-grade answer: is preeclampsia likely, yes or no,
    and roughly how much chance. Additive points (constants are teaching values, NOT validated):
        baseline 4 + 0.30 x PSI (sensors, max 30) + cuff BP (normal -3, 130/80 +12, 140/90 +40,
        160/110 +55) + symptoms (urgent +18 each, max 30; watch +6 each, max 12; raised BP + any
        symptom +10) + risk factors (up to +12). Before 20 weeks the chance is capped at 5 %.
    The sensors alone can reach at most ~34 %: only a cuff BP / symptoms can push it to YES.
    Returns {answer: YES|NO|UNKNOWN, chance: float|None, level, confidence, basis[], note}."""
    profile = profile or new_profile()
    now = time.time()
    weeks = profile.get("weeks")
    bp = profile.get("bp")
    fresh = bool(bp and (now - bp["ts"]) <= BP_FRESH_HOURS * 3600.0)
    psi = decision.get("psi")
    if psi is None:
        psi = psi_hint            # sensors momentarily gated (motion): reuse the ~12 s smoothed PSI
    syms = [k for k in profile.get("symptoms", ()) if k in SYMPTOMS]
    risk = [k for k in profile.get("risk", ()) if k in RISK_FACTORS]

    out = {"answer": "UNKNOWN", "chance": None, "level": "n/a", "confidence": "none",
           "basis": [], "note": "Waiting for a valid sensor reading, a cuff BP or symptoms."}
    if psi is None and not fresh and not syms:
        return out

    pts, basis = 4.0, []
    if psi is not None:
        pts += 0.30 * psi
        basis.append(f"sensor PSI {psi:.0f}/100 (+{0.30 * psi:.0f})")
    if fresh:
        cls = classify_bp(bp["sys"], bp["dia"])
        add = {"severe": 55.0, "hypertensive": 40.0, "borderline": 12.0, "normal": -3.0}[cls]
        pts += add
        basis.append(f"cuff BP {bp['sys']:.0f}/{bp['dia']:.0f} ({cls}, {add:+.0f})")
    urgent = [k for k in syms if SYMPTOMS[k][1] == "urgent"]
    watch = [k for k in syms if SYMPTOMS[k][1] != "urgent"]
    if urgent or watch:
        sp = min(18.0 * len(urgent), 30.0) + min(6.0 * len(watch), 12.0)
        if fresh and classify_bp(bp["sys"], bp["dia"]) in ("hypertensive", "severe"):
            sp += 10.0
        pts += sp
        basis.append(f"{len(urgent) + len(watch)} symptom(s) (+{sp:.0f})")
    if risk:
        rp = 12.0 * context_score(profile)
        pts += rp
        basis.append(f"{len(risk)} risk factor(s) (+{rp:.0f})")

    chance = float(np.clip(pts, 1.0, 97.0))
    note = ""
    if urgent:
        chance = max(chance, 45.0)            # an urgent warning sign never reads as "low"
        note = "Urgent warning symptom reported - seek medical help now, whatever this estimate says. "
    if weeks is not None and weeks < PREECLAMPSIA_MIN_WEEKS:
        chance = min(chance, 5.0)
        note += (f"Only {weeks:.0f} weeks: preeclampsia is diagnosed from 20 weeks, so the chance is "
                "kept very low (urgent symptoms still need a doctor).")
    elif not fresh:
        note += "Sensor-only estimate - enter a cuff BP in the Pregnancy Profile for a far better answer."
    elif weeks is None:
        note += "Gestational age not entered."

    level = "High" if chance >= OUTCOME_YES_AT else ("Borderline" if chance >= OUTCOME_WATCH_AT else "Low")
    out.update(answer="YES" if chance >= OUTCOME_YES_AT else "NO", chance=chance, level=level,
               confidence="with cuff BP" if fresh else "sensor-only (low confidence)",
               basis=basis, note=note)
    return out


def make_decision(res, profile=None, psi_smooth=None, history=None):
    """Same as before (status, headline, reasons, actions, ...) plus d['outcome'] (see estimate_outcome)."""
    d = _decision_core(res, profile, psi_smooth, history)
    d["outcome"] = estimate_outcome(d, profile, psi_hint=psi_smooth)
    return d


# ---------------------------------------------------------------- AI context
def build_ai_context(res, decision, profile, trend_text="", simulated_channels=None, history=None):
    L = []
    p = profile or new_profile()
    L.append("PREGNANCY PROFILE (entered by the user, not measured by the sensors):")
    L.append(f"  gestational age: {p['weeks']:.0f} weeks" if p.get("weeks") is not None
             else "  gestational age: not entered")
    L.append("  risk factors: " + (", ".join(RISK_FACTORS[k][0] for k in sorted(p["risk"]))
                                   if p.get("risk") else "none entered"))
    bp = p.get("bp")
    if bp:
        L.append(f"  last cuff BP: {bp['sys']:.0f}/{bp['dia']:.0f} mmHg at "
                 f"{time.strftime('%H:%M', time.localtime(bp['ts']))} -> {classify_bp(bp['sys'], bp['dia'])}")
    else:
        L.append("  last cuff BP: none entered")
    L.append("  reported symptoms: " + (", ".join(symptom_labels(sorted(p["symptoms"])))
                                        if p.get("symptoms") else "none"))
    if decision.get("psi") is not None:
        L.append(f"Preeclampsia Screening Index (heuristic, sensor-based): {decision['psi']:.0f}/100 -> "
                 f"{decision['psi_level']}")
    hist = (history or [])[-5:]
    if hist:
        L.append("Earlier saved sessions: " + "; ".join(
            f"{r.get('date', '?')} PSI {r.get('psi', float('nan')):.0f}"
            + (f", BP {r['bp']}" if r.get("bp") else "") for r in hist))
    oc = decision.get("outcome")
    if oc and oc.get("chance") is not None:
        L.append(f"Program's screening answer 'preeclampsia likely?': {oc['answer']} "
                 f"(estimated chance {oc['chance']:.0f}%, {oc['level']}, {oc['confidence']}). "
                 "This is a heuristic screening estimate, not a diagnosis.")
    L.append(md.build_ai_context(res, decision, trend_text, simulated_channels))
    return "\n".join(L)
