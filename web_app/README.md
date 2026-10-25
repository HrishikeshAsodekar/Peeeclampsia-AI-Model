# TRL 4 Maternal Monitoring & Preeclampsia Telemetry Platform

A hospital-grade **TRL 4 (Laboratory Proof-of-Concept)** maternal hemodynamic monitoring and preeclampsia risk-screening telemetry system. Built with an attractive hospital monitoring UI (deep navy navigation, sage-green status accents, clear clinical escalation tiers), multi-channel 100 Hz oscilloscope displays, full 46-parameter CSV session recording, modular blood pressure integration, and a rigorous scientific audit of machine learning risk models.

---

## 1. Regulatory & Medical Safety Notice

> **IMPORTANT CLINICAL NOTICE:**  
> This software and associated instrumentation constitute an **experimental laboratory prototype (TRL 4)**. It is **NOT** cleared by the FDA or CE as a diagnostic medical device. It cannot diagnose or rule out preeclampsia, eclampsia, or gestational hypertension.
>
> - **Hypertensive Urgency Rule:** Cuff Blood Pressure **&ge; 160 mmHg systolic or &ge; 110 mmHg diastolic** immediately triggers an emergency assessment alert.
> - **Clinical Evaluation Rule:** Cuff Blood Pressure **&ge; 140 mmHg systolic or &ge; 90 mmHg diastolic** prompts immediate same-day obstetric evaluation.
> - **Red-Flag Symptoms Precedence:** Severe/persistent headache, visual disturbances (scotoma/flashes), epigastric/upper-right-quadrant abdominal pain, dyspnea, seizure, or reduced fetal movement **STRICTLY OVERRIDE** all statistical AI/ML risk scores.
> - **Signal Quality Gate:** Motion artifacts (&gt;0.12 g RMS), lack of finger contact, or sensor saturation display **"Unable to assess"**, **NEVER "Low Risk"**.
> - **Data Provenance:** Every metric is explicitly labeled as **MEASURED** (Sensors), **ENTERED** (Cuff BP / Symptoms), or **SIMULATED**.
> - **Sensor Limitations:** Optical PPG, single-lead ECG, galvanic skin response (GSR), or skin temperature **cannot alone diagnose preeclampsia**. Validated diagnosis requires calibrated arm sphygmomanometry and urinary protein/creatinine lab assays.

---

## 2. Hospital-Style UI/UX Redesign

Inspired by modern clinical monitoring dashboards (such as 21st.dev components), the interface incorporates:
1. **Collapsible Deep Navy Sidebar:** Collapses from 250px to a 68px icon rail to maximize screen space for high-density multi-channel waveforms.
2. **Ward & Bed Header:** Displays hospital ward context (`Ward 4B • Bed 02`) with patient avatar chip and 40-week gestational age progress bar (highlighting the &ge;20 week onset boundary).
3. **Clinical Color Architecture:**
   - Deep Navy Navigation: `#090D16`, `#0F172A`, `#1E293B`
   - Clean Hospital Panels: `#F8FAFC`, `#FFFFFF`, `#E2E8F0`
   - Sage / Emerald Accents: `#10B981` (Nominal / Reassuring)
   - Warning Amber: `#F59E0B` (Borderline / Attention)
   - Emergency Alert: `#EF4444` (Critical / Urgent Evaluation)
4. **Hospital Oscilloscope Waveforms:** High-contrast dark telemetry displays (`#090D16`) with calibrated medical gridlines matching standard physiological paper (0.04s / 0.1mV).
5. **Live Hospital Activity Feed:** Real-time event log tracking optical beat lock, blood pressure entries, safety escalations, and filter engagements.
6. **Subtle Liquid Metal Shimmer:** Elegant metallic badge in research details, strictly isolated from vital sign values and waveforms.

---

## 3. Signal Processing & Simulation Corrections

### Root Causes of Previous Distortion & Discontinuities:
1. **ECG Phase Skipping:** Synthetic ECG generation was previously advancing phase by the entire buffer length on every HTTP call rather than pacing sample-by-sample, causing extreme phase jumps and stutter.
2. **Buffer Compounding:** The client was appending redundant multi-second slices onto the drawing queue instead of streaming incremental samples.
3. **Dynamic Normalization Jitter:** Moving-window z-score normalization caused baseline shifting on every cycle.

### Corrections Implemented:
- **Synchronous Sample Engine:** Synchronized 100 Hz generation (`dt = 10 ms`) in `ContinuousSimulationThread`.
- **Physiological PTT Locking:** Lead-I ECG QRS complex is locked to cardiac cycle phase with realistic Pulse Transit Time (PTT ~ 200 ms) delay before the optical PPG upstroke.
- **6 Realistic Clinical & Artifact Scenarios:**
  1. `normal`: Healthy pregnancy (vasodilated, HR ~78 bpm, SDNN ~70ms, SPI ~18, calm GSR ~3.5 &mu;S).
  2. `borderline`: Moderate arterial reflection (HR ~84 bpm, SDNN ~45ms, SPI ~48, GSR ~5.5 &mu;S).
  3. `preeclampsia`: Elevated vascular stiffness pattern (HR ~92 bpm, SDNN ~22ms, SPI ~74, GSR ~9.8 &mu;S).
  4. `motion_artifact`: Hand tremor/motion (RMS &gt;0.15g &gt; 0.12g threshold, distorted PPG, NLMS filter active &rarr; `HOLD STILL / UNABLE TO ASSESS`).
  5. `missing_signal`: Finger removed from MAX30102 (IR &lt; 5,000 counts, open-circuit GSR &lt; 0.2 &mu;S &rarr; `NO FINGER / UNABLE TO ASSESS`).
  6. `invalid_readings`: Photodiode saturation (ADC clipped at 18-bit max 262,143 counts &rarr; `QUALITY GATE ALERT`).

---

## 4. Complete 46-Parameter CSV Session Recording

The platform features a live CSV recording dock with Start, Stop, live elapsed timer (`00:03:14`), live sample counter (`18,400 samples`), live preview modal, and instant export.

### All 46 Recorded CSV Columns & Physical Units:

| # | Column Name | Type / Units | Description |
|---|---|---|---|
| 1 | `timestamp_iso` | ISO 8601 UTC String | Millisecond-accurate timestamp (e.g. `2026-10-22T17:38:56.262Z`) |
| 2 | `timestamp_unix` | Float (Seconds) | Epoch timestamp |
| 3 | `elapsed_s` | Float (Seconds) | Time elapsed since recording start |
| 4 | `session_id` | String | Unique session ID (e.g. `REC_20261022_173856`) |
| 5 | `sample_id` | Integer | Monotonically increasing sample sequence counter |
| 6 | `source_mode` | String | `SIMULATION` or `HARDWARE` |
| 7 | `scenario_or_port` | String | Simulation scenario name or USB COM port |
| 8 | `raw_ir` | Integer (ADC counts) | MAX30102 18-bit Infrared photodiode counts |
| 9 | `raw_red` | Integer (ADC counts) | MAX30102 18-bit Red photodiode counts |
| 10 | `raw_gsr_adc` | Integer (ADC counts) | ESP32 GPIO34 12-bit ADC reading (0–4095) |
| 11 | `gsr_conductance_us` | Float (&mu;S) | Calibrated electrodermal skin conductance |
| 12 | `accel_x_g` | Float (g) | MPU6050 X-axis acceleration (&plusmn;2g range, 16384 LSB/g) |
| 13 | `accel_y_g` | Float (g) | MPU6050 Y-axis acceleration |
| 14 | `accel_z_g` | Float (g) | MPU6050 Z-axis acceleration |
| 15 | `gyro_x_dps` | Float (deg/s) | MPU6050 X-axis angular velocity (131 LSB/dps) |
| 16 | `gyro_y_dps` | Float (deg/s) | MPU6050 Y-axis angular velocity |
| 17 | `gyro_z_dps` | Float (deg/s) | MPU6050 Z-axis angular velocity |
| 18 | `synthetic_ecg_mv` | Float (mV) | Synchronized Lead-I ECG potential |
| 19 | `heart_rate_bpm` | Float (bpm) | Pulse rate derived from clean beats |
| 20 | `sdnn_ms` | Float (ms) | Standard deviation of NN intervals (autonomic HRV) |
| 21 | `rmssd_ms` | Float (ms) | Root mean square of successive differences |
| 22 | `pnn50_pct` | Float (%) | Percentage of successive intervals differing by &gt;50 ms |
| 23 | `spo2_pct` | Float (%) | Uncalibrated optical ratio-of-ratios estimate |
| 24 | `stiffness_spi` | Float (0–100) | Arterial Stiffness Proxy Index |
| 25 | `aix` | Float (ratio) | Augmentation Index proxy |
| 26 | `dicrotic_notch_pct` | Float (%) | Relative dicrotic notch timing in pulse cycle |
| 27 | `gsr_tonic_us` | Float (&mu;S) | Slow-moving tonic baseline skin conductance |
| 28 | `gsr_scr_rate` | Float (/min) | Skin Conductance Responses per minute |
| 29 | `gsr_arousal` | String | `Low`, `Moderate`, or `High` sympathetic tone |
| 30 | `motion_rms_g` | Float (g) | Dynamic acceleration root-mean-square |
| 31 | `motion_level` | String | `Still`, `Light`, or `Heavy` |
| 32 | `adaptive_filter_active` | Boolean | `True` when NLMS noise canceller is updating |
| 33 | `snr_db` | Float (dB) | Signal-to-noise ratio of pulse waveform |
| 34 | `beat_quality_pct` | Float (%) | Beat-to-beat regularity metric |
| 35 | `finger_detected` | Boolean | `True` when optical DC exceeds minimum threshold |
| 36 | `cuff_bp_systolic_mmhg` | Float (mmHg) | Validated arm cuff systolic reading (Empty if unmeasured) |
| 37 | `cuff_bp_diastolic_mmhg` | Float (mmHg) | Validated arm cuff diastolic reading (Empty if unmeasured) |
| 38 | `cuff_bp_source` | String | `MANUAL_ARM_CUFF`, `BLUETOOTH_CUFF`, or `SIMULATED` |
| 39 | `cuff_bp_age_hours` | Float (Hours) | Time elapsed since cuff blood pressure entry |
| 40 | `safety_status` | String | `GOOD`, `ATTENTION`, `CLINICAL_ALERT`, `EMERGENCY_ALERT`, `UNABLE_TO_ASSESS` |
| 41 | `safety_escalation_tier` | String | `GREEN`, `YELLOW`, `RED`, `CRITICAL` |
| 42 | `safety_headline` | String | Clinical decision headline text |
| 43 | `ai_predicted_risk` | String | `low risk`, `mid risk`, `high risk`, or `Unable to assess` |
| 44 | `ai_high_risk_prob_pct` | Float (%) | Calibrated probability of high-risk maternal state |
| 45 | `ai_uncertainty_level` | String | `Low`, `Moderate`, or `High` (based on missing variables) |
| 46 | `ai_model_version` | String | `RandomForest_UCI_v2` |

> **Missing Data Guarantee:** When parameters are not measured or currently unavailable (e.g., during sensor warm-up or when cuff BP is not entered), they are recorded as **empty fields / NaN**, **never silently zeroed**.

---

## 5. Modular Blood Pressure Architecture

The dedicated **Blood Pressure** page separates validated methods from future research estimators:
- **Method 1 (Active Reference):** Validated Upper-Arm Cuff (Manual / Bluetooth LE). Classifies according to ACOG criteria:
  - *Severe Hypertension:* &ge; 160/110 mmHg
  - *Gestational Hypertension:* &ge; 140/90 mmHg
  - *Borderline:* 130–139 / 80–89 mmHg
  - *Normotensive:* &lt; 130/80 mmHg
- **Method 2 (Proposed Wrist PTT Estimator):** Explores Pulse Transit Time ($\text{BP} = a \cdot \ln(\text{PTT}) + b$) from simultaneous ECG R-peak to optical PPG arrival. Discloses an estimated standard error of &plusmn;8.5 mmHg and explicitly requires individual calibration against an arm cuff.
- **Method 3 (Proposed Oscillometric Wrist Sensor):** Outlines requirements for coupling the Merit piezoresistive transducer with an active micro-pneumatic wrist cuff.

---

## 6. Rigorous AI Model Audit & Scientific Evaluation

### Dataset Audit Findings (UCI Maternal Health Risk Dataset):
- **Cohort Size:** 1,014 records collected by Ahmed et al. (2020) across rural health centers in Bangladesh.
- **Duplicate Analysis:** **562 records (55.4%) are duplicate feature vectors**, leaving **452 unique patients**.
- **Data Leakage Disclosure:** Evaluating standard train/test splits without deduplication leaks identical patient vectors into both sets, artificially inflating reported accuracy.
- **Clinical Scope:** Dataset contains general maternal vitals (Age, Systolic BP, Diastolic BP, Glucose, Temp, HR). **It DOES NOT contain direct preeclampsia diagnostic endpoints** (proteinuria, gestational age &ge;20 weeks, or organ biomarkers). The model predicts general maternal mortality/gestational risk, NOT a clinical preeclampsia diagnosis.

### Empirical Model Performance Comparison:

| Evaluation Benchmark | Sensitivity (High Risk) | Specificity | Precision | Calibration / Brier | Methodological Finding |
|---|---|---|---|---|---|
| **Standard Full Cohort (Random Forest)** | **90.9%** | **98.6%** | 96.2% | Brier: 0.0409 \| AUC: 0.891 | Optimistic due to duplicate vectors |
| **Deduplicated Cohort (Strict Patient Split)** | **69.6%** | **97.1%** | **88.9%** | Brier: 0.0832 \| F1: 0.640 | **True Leakage-Free Benchmark** |
| **Clinical Guideline BP Rule (&ge;140/90)** | **58.5%** | **82.5%** | 55.0% | Deterministic | Standard ACOG Threshold Reference |
| **Majority Class Baseline (Dummy)** | 0.0% | 100.0% | 0.0% | Accuracy: 51.6% | Zero-skill reference |

---

## 7. Automated Test Suite (32 Tests Passing)

Execute the test suite with:
```powershell
python -m unittest discover -s web_app/tests
```

### Verified Test Results:
```
Ran 32 tests in 4.782s
OK
```
- `test_safety_engine.py` (5 tests): ACOG/NICE BP rules (&ge;160/110, &ge;140/90), red-flag symptom override, "Unable to assess" gating, pre-20 week baseline.
- `test_ml_pipeline.py` (5 tests): Dataset loading, model metrics, deduplicated audit, prediction with full features, missing variable uncertainty.
- `test_hardware_and_sim.py` (6 tests): 100 Hz simulation, waveform chunk retrieval, missing signal scenario, motion artifact scenario, invalid readings scenario, hardware registry integrity.
- `test_recorder.py` (3 tests): 46-parameter CSV header completeness, start/stop recording sample collection, missing values preservation (no silent zeroes).
- `test_blood_pressure.py` (4 tests): Manual cuff ACOG classification, wrist PTT estimation model with standard error &plusmn;8.5 mmHg, PTT calibration, simulated BP labeling.
- `test_api_endpoints.py` (9 tests): Index route, status API with recorder, vitals API, profile update, symptom scanner negation handling, recorder lifecycle API, blood pressure API, mode scenario switcher across all 6 scenarios, printable report endpoint.

---

## 8. Startup Commands

```powershell
# 1. Open project directory
cd "C:\Users\admin\OneDrive\Desktop\Preclampsia AI training"

# 2. Run all 32 automated tests
python -m unittest discover -s web_app/tests

# 3. Start the Web Prototype
python web_app/server.py
```

Open your browser at: **`http://127.0.0.1:5000`**
