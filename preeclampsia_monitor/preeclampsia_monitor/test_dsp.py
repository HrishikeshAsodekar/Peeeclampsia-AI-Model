import time, numpy as np
import sensor_hub, sim_source_pe as sp, multisensor_dsp as md, preeclampsia_dsp as pd

def run(scn, secs=40, seed=3, stress=False):
    g = sp.PESimGenerator(scenario=scn, stress=stress, motion=False, seed=seed)
    rows = [g.next_sample() for _ in range(int(secs*100))]
    arr = np.array(rows, float)
    return {c: arr[:, i] for i, c in enumerate(sensor_hub.CHANNELS)}

for scn in ("normal","borderline","preeclampsia"):
    for seed in (1,2):
        res = md.analyze_window(run(scn, seed=seed))
        prof = pd.new_profile(); prof["weeks"]=34
        p = pd.compute_psi(res, prof)
        d = pd.make_decision(res, prof, psi_smooth=p["psi"])
        print(f"{scn:13s} seed{seed} HR {res['hrv']['hr_bpm']:.0f} SDNN {res['hrv']['sdnn_ms']:.0f} SPI {res['index']:.0f} "
              f"PSI {p['psi']:.0f} {p['level']:9s} -> {d['status']} | {d['headline']} | outcome {d['outcome']['answer']} {d['outcome']['chance']:.0f}%")

# clinical overlays on the PE-like scenario
res = md.analyze_window(run("preeclampsia"))
def dec(**kw):
    prof = pd.new_profile(); prof["weeks"]=kw.get("weeks",34)
    if "bp" in kw: prof["bp"]={"sys":kw["bp"][0],"dia":kw["bp"][1],"ts":time.time()-kw.get("age",0)}
    prof["symptoms"]=set(kw.get("sym",[])); prof["risk"]=set(kw.get("risk",[]))
    d = pd.make_decision(res, prof, history=kw.get("hist"))
    print(f"{str(kw):95s} -> {d['status']}: {d['headline']} | {d['outcome']['answer']} {d['outcome']['chance']:.0f}%")
    return d
dec()
dec(bp=(118,76))
dec(bp=(132,84))
dec(bp=(146,92))
dec(bp=(168,112))
dec(bp=(146,92), sym=["swelling"])
dec(sym=["vision"])
dec(sym=["swelling"])
dec(weeks=16)
dec(bp=(150,95), age=30*3600)
dec(risk=["first_pregnancy","prev_pe"])
dec(hist=[{"psi":20},{"psi":22},{"psi":18}])
print(pd.scan_symptom_text("I have a bad headache and blurry vision, no swelling"))
print(pd.scan_symptom_text("no headache but baby not moving much, also nausea"))
print(pd.scan_symptom_text("feeling fine, I don't have any chest pain"))
# gating
snap = run("preeclampsia"); snap["ir"][-300:] = 100.0
d = pd.make_decision(md.analyze_window(snap), pd.new_profile()); print("no finger ->", d["status"])
d = pd.make_decision(None, {"weeks":30,"risk":set(),"bp":{"sys":165,"dia":112,"ts":time.time()},"symptoms":set()}); print("no data but severe BP ->", d["status"], d["headline"])
print(pd.build_ai_context(res, pd.make_decision(res, pd.new_profile()), pd.new_profile())[:900])
