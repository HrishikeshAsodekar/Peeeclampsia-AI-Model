# Preeclampsia Screening Monitor - live multi-sensor + Qwen

Same hardware, same serial stream and same signal processing as the Vascular
Stiffness Monitor v5 - re-targeted at **preeclampsia** (new high blood pressure
after 20 weeks of pregnancy, often with protein in the urine or organ signs).

ESP32 streams **MAX30102 (PPG) + Grove GSR + MPU6050** over USB. The laptop app
plots everything live, cancels motion artifacts with the MPU6050, turns the
signals into a **Preeclampsia Screening Index (PSI)**, combines it with the
things a finger sensor cannot see (**cuff blood pressure, gestational age, risk
factors, symptoms** that you enter) and a local **Qwen** model (via Ollama)
explains the result. The GOOD / ATTENTION / ALERT decision is computed by code in
`preeclampsia_dsp.py`; the AI can explain it but never changes it.

It has **two data sources, selected in the app**: real ESP32 sensors, or
**DEMO (no hardware)** with three scenarios (Normal pregnancy / Borderline /
Preeclampsia-like). Both produce the identical row format
`millis,ir,red,gsr,ax,ay,az,gx,gy,gz`, so everything downstream is the same.

## Files (put all in ONE folder)

| File | Runs on | Status | Purpose |
|---|---|---|---|
| `preeclampsia_monitor.py` | laptop | **UPDATED** | the app - 3 tabs: (1) Live Signals + Features, (2) Decision & Log, (3) AI Chat + Pregnancy Profile |
| `mother_child_header.png` | laptop | **NEW** | header logo (mother & child, recoloured to the soft palette). `mother_child.png` is your original |
| `preeclampsia_dsp.py` | laptop | **UPDATED** | PSI, BP rules, symptom rules, decision engine, **YES/NO + chance estimator**, AI context |
| `sim_source_pe.py` | laptop | **NEW** | DEMO scenarios (normal / borderline / preeclampsia-like) |
| `esp32_preeclampsia.py` | ESP32 (save as `main.py`) | NEW (optional) | identical to `esp32_multisensor.py` except the built-in simulator profile names |
| `multisensor_dsp.py` | laptop | unchanged | motion cancellation (NLMS), GSR analysis, SpO2, beat pipeline |
| `stiffness_dsp.py` | laptop | unchanged | beat detection, HRV, waveform morphology, stiffness proxy |
| `sensor_hub.py` | laptop | unchanged | serial reader + CSV recording |
| `sim_source.py` | laptop | unchanged | base synthetic generator (re-used by `sim_source_pe.py`) |
| `ollama_client.py` | laptop | unchanged | Qwen auto-pick, streaming |
| `test_dsp.py` | laptop | NEW | headless self-test of the scenarios and decision rules |

`pip install -r requirements.txt` (pyserial, numpy, scipy, matplotlib). Tkinter ships with
Python on Windows/macOS; on Linux: `sudo apt install python3-tk`.

## Wiring (identical to the vascular project)
- MAX30102 and MPU6050 share I2C: SDA -> GPIO21, SCL -> GPIO22, VIN -> 3V3, GND -> GND
- Grove GSR: SIG -> GPIO34, VCC -> 3V3, GND -> GND
- Fix the MPU6050 to the same hand/finger as the MAX30102.
- **You can keep your existing `esp32_multisensor.py` firmware unchanged.** The new firmware file only renames the simulator profiles.

## Setup
1. **ESP32:** set `SIM_PPG / SIM_GSR / SIM_MPU` as before (True = fake data for that sensor only), save as `main.py`, close Thonny.
2. **Qwen:** `ollama pull qwen2.5:7b` (or `qwen3:8b`; `:3b` on low-RAM laptops).
3. **Run:** `python preeclampsia_monitor.py` -> pick the COM port -> **Connect**.
   No hardware? Pick **DEMO (no hardware)** and a **Demo scenario**, then Connect.
4. Wait ~12 s (warm-up). Open tab 3 (**AI Chat & Pregnancy Profile**) and enter weeks, risk factors and (most important) a **cuff BP**. Press **Explain live status** in the AI tab.
5. In DEMO mode, **Load demo example values** fills a matching profile (e.g. 35 weeks, BP 152/98 for the preeclampsia-like scenario) so you can show the whole decision chain.

## Layout (3 tabs)
- **Top of the window (always visible):** the **PREECLAMPSIA? YES / NO + estimated chance %** card, the decision banner (GOOD / ATTENTION / ALERT ...) and the vital tiles.
- **Tab 1 - Live Signals & Features:** left half = the four live graphs, right half = the extracted features list.
- **Tab 2 - Decision & Log:** why the program decided what it did, and the event log.
- **Tab 3 - AI Chat & Pregnancy Profile:** left = weeks, risk factors, symptoms, cuff BP, history; right = the Qwen chat.
- The old "DSP: FFT & Filter" tab was removed to keep only three tabs.

## The YES / NO + chance outcome
`estimate_outcome()` in `preeclampsia_dsp.py` adds teaching-grade points: baseline 4 + 0.30 x PSI (sensors, max 30) + cuff BP (normal -3, 130/80 +12, 140/90 +40, 160/110 +55) + symptoms (urgent +18 each, watch +6 each, raised BP + symptom +10) + risk factors (up to +12). Chance >= 50 % -> **YES**, 20-50 % -> NO but "Borderline", < 20 % -> NO. An urgent warning symptom floors it at 45 % (Borderline). Before 20 weeks it is capped at 5 %.
Sensors alone reach at most ~34 %, so **only a cuff BP / symptoms can produce YES** (the card says "sensor-only, low confidence" until a BP is entered). These numbers are NOT a validated probability and NOT a diagnosis.

## What is measured and what is entered

| Source | What | Used for |
|---|---|---|
| MAX30102 PPG | pulse waveform, HR, HRV, SpO2 (uncalibrated) | vascular proxy + autonomic part of the PSI |
| Grove GSR | skin conductance, SCR rate | sympathetic arousal, stress, reliability cross-check |
| MPU6050 | hand motion | adaptive noise cancellation, "HOLD STILL" gate |
| **You type** | cuff BP, weeks, risk factors, symptoms | the real clinical criteria - these drive ALERTs |

## How the decision works
1. **Gate:** no finger / heavy motion (>0.12 g RMS) / too few clean beats -> no sensor verdict, only advice to fix the measurement.
2. **PSI (0-100)** = vascular stiffness proxy 50 % + autonomic (low HRV, high resting HR) 30 % + GSR arousal 12 % + SpO2 8 %, plus up to +15 points for risk factors. `<35` Low, `35-60` Moderate, `>=60` Elevated. Averaged over ~12 s of valid windows.
3. **Sensors alone never raise an ALERT.** Elevated PSI -> ATTENTION + "measure your BP with a cuff". Resting HR >130 is the only sensor-only alert.
4. **Cuff BP:** >=160/110 -> ALERT (emergency care); >=140/90 -> ALERT (contact doctor today, re-check after 15 min); 130-139 / 80-89 -> ATTENTION. Readings older than 24 h are ignored.
5. **Symptoms:** urgent (severe headache, visual changes, upper-right abdominal pain, breathlessness, chest pain, seizure, fainting, reduced baby movements, bleeding) -> ALERT. "Watch" symptoms (swelling, mild headache, new nausea, sudden weight gain, less urine) -> ATTENTION; raised BP + any symptom -> ALERT. Symptoms typed in the AI chat are detected automatically (with simple negation handling: "no headache" is ignored).
6. **Before 20 weeks** the PSI is informational only (preeclampsia is diagnosed from 20 weeks). BP and urgent symptoms still alert.
7. **Cross-check:** high GSR arousal lowers confidence (anxiety/cold fingers distort the pulse shape).
8. **Trend:** *Save this session* once a day; a PSI 15+ points above your earlier sessions is flagged. Demo and real sessions are never mixed. History is stored in `pe_history.json`.

Severe-range BP or urgent symptoms produce an ALERT **even when the sensors are gated** (no finger, moving) - they do not depend on the sensors.

## Measurement protocol (put this in your report)
Seated, back supported, feet flat, hand resting at heart level on a table, 5 minutes of rest, no talking, no caffeine/smoking in the previous 30 min, same time every day. Lying flat late in pregnancy can lower BP (supine hypotension), so avoid it.

## Honest limitations (say these in your viva)
- **Educational heuristic, not a medical device.** A finger PPG cannot measure blood pressure or urine protein, which are the diagnostic criteria. The PSI only flags a *pattern* reported in the literature (higher vascular resistance / stiffness, reduced HRV, sympathetic over-activity). It is not validated against clinical data.
- In normal pregnancy arteries are vasodilated and resting HR is 10-15 bpm higher than usual; the thresholds were tuned on **simulated data** only (constants at the top of `preeclampsia_dsp.py`). Re-tune them on real recordings (use **Record CSV**).
- Weights and thresholds (PSI weights, 35/60 cut-offs, risk-factor points) are teaching values, not clinical scores.
- SpO2 is uncalibrated; GSR conductance is approximate (ESP32 ADC is non-linear) - use relative changes.
- Preeclampsia can start after delivery (up to ~6 weeks) and can worsen within hours; there is no postpartum mode and a normal reading never rules it out.
- Simulated channels are marked with an orange banner; demo "patients" are not real.
- The AI is instructed not to diagnose or name medication, but it is a small local model: treat it as an explainer only.

## Troubleshooting
- *Cannot open port*: Thonny still connected - close it.
- *"MAX30102 not found" / "MPU6050 not found"* (event log): check wiring, or set that sensor's `SIM_*` flag.
- *NO FINGER while a finger is on it*: raise `LED_CURRENT` (e.g. `0x3F`) in the firmware, or lower `FINGER_MIN_IR_DC` in `multisensor_dsp.py`.
- *GSR electrode contact doubtful*: moisten/press the electrodes; conductance below 0.5 uS is treated as open circuit.
- *Ollama not reachable*: run `ollama serve`, then **Check Ollama**.
- *Self-test*: `python test_dsp.py` prints PSI and status for the three scenarios and the BP/symptom rules.
