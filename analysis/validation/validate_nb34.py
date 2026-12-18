"""Validate NB3 and NB4 Kaggle outputs against raw logits / predictions and the official data files.

Usage: python validate_nb34.py <repo>/results/v2 <data_dir with test.csv, dev.csv, banhadex_test.json, v2_ids.csv>
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

KOUT, DATA = sys.argv[1], sys.argv[2]
problems = []


def check(cond, msg):
    if not cond:
        problems.append(msg)
    return cond


def read_log(path):
    log = json.load(open(path))
    return "".join(e["data"] for e in log if e["stream_name"] == "stdout")


# ───────────────────────────── NB3 ─────────────────────────────
print("########## NB3 ##########")
CAT = ["personal offence", "abusive/violence", "political", "gender", "religious", "origin", "body shaming"]
TGT = ["male", "female", "group", "organization", "country", "religious", "politics"]
raw = json.load(open(f"{DATA}/banhadex_test.json"))
YH, YC, YT = [], [], []
for it in raw:
    a = it["conversations"][1]["value"]
    mh = re.search(r"Hateful/Not Hateful:\s*(.+)", a)
    YH.append(1.0 if (mh and mh.group(1).strip() == "Hateful") else 0.0)
    c = np.zeros(7, np.float32); t = np.zeros(7, np.float32)
    mc = re.search(r"Hate Category:\s*(.+)", a)
    if mc:
        for tok in mc.group(1).split(","):
            k = tok.strip().lower(); k = {"personal offense": "personal offence"}.get(k, k)
            if k in CAT: c[CAT.index(k)] = 1
    mt = re.search(r"Target Group:\s*(.+)", a)
    if mt:
        for tok in mt.group(1).split(","):
            k = tok.strip().lower()
            if k in TGT: t[TGT.index(k)] = 1
    YC.append(c); YT.append(t)
YH, YC, YT = np.array(YH), np.array(YC), np.array(YT)
gtv = int(((YH == 0) & ((YC.sum(1) > 0) | (YT.sum(1) > 0))).sum())
print(f"BANHADEX test parsed: n={len(YH)}, hateful={int(YH.sum())}, ground-truth violations={gtv}")
check(gtv == 4, f"NB3: GT violations {gtv} != 4 reported in log")
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def score_ml(yh, yc, yt, ph, pc, pt):
    b = f1_score(yh, ph, average="macro", zero_division=0)
    cm = f1_score(yc, pc, average="macro", zero_division=0); ci = f1_score(yc, pc, average="micro", zero_division=0)
    tm = f1_score(yt, pt, average="macro", zero_division=0); ti = f1_score(yt, pt, average="micro", zero_division=0)
    v = (ph == 0) & ((pc.sum(1) > 0) | (pt.sum(1) > 0))
    ex = (yh == ph) & np.all(yc == pc, 1) & np.all(yt == pt, 1)
    return {"binary_macro_f1": b, "cat_macro_f1": cm, "cat_micro_f1": ci, "tgt_macro_f1": tm, "tgt_micro_f1": ti,
            "mean_macro_f1": (b + cm + tm) / 3, "joint_exact_match": ex.mean(), "violations": int(v.sum()), "cvr_pct": v.mean() * 100}


def legal(zh, zc, zt):
    ph, pc, pt = sig(zh), sig(zc), sig(zt); e = 1e-12
    lpn = np.log(np.clip(1 - ph, e, 1)) + np.log(np.clip(1 - pc, e, 1)).sum(1) + np.log(np.clip(1 - pt, e, 1)).sum(1)
    cs, ts = (pc >= .5).astype(int), (pt >= .5).astype(int)
    lph = (np.log(np.clip(ph, e, 1)) + (cs * np.log(np.clip(pc, e, 1)) + (1 - cs) * np.log(np.clip(1 - pc, e, 1))).sum(1)
           + (ts * np.log(np.clip(pt, e, 1)) + (1 - ts) * np.log(np.clip(1 - pt, e, 1))).sum(1))
    h = (lph >= lpn).astype(int)
    return h, np.where(h[:, None] == 1, cs, 0), np.where(h[:, None] == 1, ts, 0)


R3 = f"{KOUT}/nb3/results_nb3"
j3 = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{R3}/ml_*.json")}
n3 = sorted(glob.glob(f"{R3}/*_test_logits.npz"))
check(len(j3) == 9 and len(n3) == 9, f"NB3: expected 9 json/npz, got {len(j3)}/{len(n3)}")
worst3, lab3 = {"raw": 0.0, "repaired": 0.0, "legal_argmax": 0.0}, True
for p in n3:
    rid = os.path.basename(p).replace("_test_logits.npz", "")
    d = np.load(p)
    for k in ["zh", "zc", "zt"]:
        check(np.isfinite(d[k]).all(), f"NB3 {rid}: non-finite {k}")
    if not (np.array_equal(d["yh"], YH) and np.array_equal(d["yc"], YC) and np.array_equal(d["yt"], YT)):
        lab3 = False; problems.append(f"NB3 {rid}: saved labels do not match test.json")
    ph, pc, pt = (sig(d["zh"]) >= .5).astype(int), (sig(d["zc"]) >= .5).astype(int), (sig(d["zt"]) >= .5).astype(int)
    mr = score_ml(YH, YC, YT, ph, pc, pt)
    rc, rt = pc.copy(), pt.copy(); rc[ph == 0] = 0; rt[ph == 0] = 0
    mp = score_ml(YH, YC, YT, ph, rc, rt)
    ml = score_ml(YH, YC, YT, *legal(d["zh"], d["zc"], d["zt"]))
    for k, m in [("raw", mr), ("repaired", mp), ("legal_argmax", ml)]:
        worst3[k] = max(worst3[k], max(abs(m[c] - j3[rid][k][c]) for c in m))
print(f"labels in all 9 npz match test.json: {lab3}")
print("max |recomputed - JSON|:", {k: f"{v:.2e}" for k, v in worst3.items()})
for k, v in worst3.items():
    check(v < 1e-9, f"NB3 {k} metrics differ by {v:.2e}")
c3 = pd.read_csv(f"{R3}/banhadex_runs_nb3.csv")
check(len(c3) == 27, f"NB3 csv rows {len(c3)} != 27")
mx = max(abs(r[c] - j3[f"{r['mode']}_seed{r.seed}"][r.decoding][c]) for _, r in c3.iterrows() for c in ["mean_macro_f1", "joint_exact_match", "cvr_pct", "binary_macro_f1"])
print(f"banhadex_runs_nb3.csv vs JSON max diff: {mx:.2e}")
check(mx < 1e-12, "NB3 csv disagrees with JSON")
out3 = read_log(f"{KOUT}/nb3/nb3-banhateml.log")
nlog = 0
for rid, a, b, c in re.findall(r"=== BANHADEX (\S+) ===.*?-> raw MeanMac=([\d.]+), CVR=([\d.]+)%, Exact=([\d.]+)", out3, flags=re.S):
    J = j3[rid]["raw"]; nlog += 1
    check(abs(float(a) - J["mean_macro_f1"]) < 6e-5 and abs(float(b) - J["cvr_pct"]) < 6e-3 and abs(float(c) - J["joint_exact_match"]) < 6e-5, f"NB3 log {rid} disagrees")
print(f"log lines checked against JSON: {nlog}")
pl = json.load(open(f"{R3}/banhadex_plausibility_nb3.json"))
check(all(0 <= v <= 1 for m in pl.values() for a in m.values() for v in a.values()), "NB3 plausibility out of [0,1]")
print("plausibility json: values in [0,1]; not recomputable here (needs model + tokenizer)")

# ───────────────────────────── NB4 ─────────────────────────────
print("\n########## NB4 ##########")
TY = ["None", "Abusive", "Profane", "Political Hate", "Religious Hate", "Sexism"]
TG = ["None", "Individual", "Organization", "Community", "Society"]
SV = ["Little to None", "Mild", "Severe"]
test = pd.read_csv(f"{DATA}/test.csv", keep_default_na=False).set_index("id")
slice_ids = pd.read_csv(f"{DATA}/v2_ids.csv").id.astype(str).tolist()
R4 = f"{KOUT}/nb4/results_nb4"
summ = pd.read_csv(f"{R4}/llm_v2_summary.csv")
summ_json = json.load(open(f"{R4}/llm_v2_summary.json"))
check(len(summ) == 12 and len(summ_json) == 12, "NB4 summary should have 12 rows")


def parse(raw_text):
    m = re.search(r"\{[^{}]*\}", raw_text, flags=re.DOTALL)
    if not m:
        return False, False
    try:
        o = json.loads(m.group(0))
    except Exception:
        return False, False
    if not isinstance(o, dict):
        return True, False
    return True, (o.get("Type") in TY and o.get("Target") in TG and o.get("Severity") in SV)


preds = {}
worst4 = 0.0
for _, s in summ.iterrows():
    f = f"{R4}/predictions/{s.model}__{s['mode']}.csv"
    d = pd.read_csv(f, keep_default_na=False)
    preds[(s.model, s["mode"])] = d
    tag = f"{s.model}/{s['mode']}"
    check(len(d) == 1000 and d.id.astype(str).tolist() == slice_ids, f"NB4 {tag}: ids differ from the 1,000 slice")
    gt = test.loc[d.id.astype(str) if test.index.dtype == object else d.id]
    check((gt.type_of_hate.values == d.true_type.values).all() and (gt.target_of_hate.values == d.true_target.values).all()
          and (gt.severity_of_hate.values == d.true_sev.values).all(), f"NB4 {tag}: true labels differ from test.csv")
    check(d.pred_type.isin(TY).all() and d.pred_target.isin(TG).all() and d.pred_sev.isin(SV).all(), f"NB4 {tag}: out-of-set predicted label")
    yt = d.true_type.map(TY.index).values; yg = d.true_target.map(TG.index).values; ys = d.true_sev.map(SV.index).values
    pt = d.pred_type.map(TY.index).values; pg = d.pred_target.map(TG.index).values; ps = d.pred_sev.map(SV.index).values
    f1 = lambda a, b: f1_score(a, b, average="macro", zero_division=0)
    vj, vs = d.valid_json.astype(str).eq("True"), d.valid_schema.astype(str).eq("True")
    viol = (d.pred_type == "None") & ((d.pred_target != "None") | (d.pred_sev != "Little to None"))
    rec = {"valid_json_pct": vj.mean() * 100, "valid_schema_pct": vs.mean() * 100,
           "cvr_schema_valid_pct": viol[vs].sum() / max(vs.sum(), 1) * 100, "cvr_all_pct": viol.mean() * 100,
           "violations": int(viol.sum()), "official_1c": ((yt == pt).mean() + (yg == pg).mean() + (ys == ps).mean()) / 3,
           "avg_macro_f1": (f1(yt, pt) + f1(yg, pg) + f1(ys, ps)) / 3,
           "type_macro_f1": f1(yt, pt), "target_macro_f1": f1(yg, pg), "sev_macro_f1": f1(ys, ps)}
    worst4 = max(worst4, max(abs(rec[k] - s[k]) for k in rec))
    js = [x for x in summ_json if x["model"] == s.model and x["mode"] == s["mode"]][0]
    check(all(abs(js[k] - s[k]) < 1e-12 for k in rec), f"NB4 {tag}: summary csv vs json disagree")
    if s["mode"] == "L0_freeform":
        rp = [parse(x) for x in d.raw_output]
        mism = sum((a != b1) or (c != b2) for (a, c), b1, b2 in zip(rp, vj, vs))
        inv = d[~vs]
        fb = ((inv.pred_type == "None") & (inv.pred_target == "None") & (inv.pred_sev == "Little to None")).all()
        print(f"{tag}: re-parsed raw_output flag mismatches = {mism} (raw_output is cut at 200 chars); invalid rows = {len(inv)}, all fall back to None/None/Little = {fb}")
        check(fb, f"NB4 {tag}: invalid rows not using fallback tuple")
    else:
        check(vj.all() and vs.all(), f"NB4 {tag}: structured mode has invalid rows")
    if s["mode"].startswith("L2"):
        check(viol.sum() == 0, f"NB4 {tag}: logic grammar produced violations")
print(f"summary metrics max |recomputed - reported|: {worst4:.2e}")
check(worst4 < 1e-9, f"NB4 summary differs from recomputation by {worst4:.2e}")
# L1 vs L2a: identical prefix for Type, so Type must match row by row; where Type != None the rest must match too
for model in summ.model.unique():
    a, b = preds[(model, "L1_schema_cfg")], preds[(model, "L2a_logic_cfg_type_first")]
    same_t = (a.pred_type == b.pred_type).all()
    nn = a.pred_type != "None"
    same_rest = ((a.pred_target == b.pred_target) & (a.pred_sev == b.pred_sev))[nn].all()
    l1v = int(((a.pred_type == "None") & ((a.pred_target != "None") | (a.pred_sev != "Little to None"))).sum())
    print(f"{model}: L2a Type == L1 Type on all rows: {same_t}; rest identical where Type!=None: {same_rest}; L1 violations repaired by L2a: {l1v}")
    check(same_t and same_rest, f"NB4 {model}: L1/L2a decoding not deterministic")
out4 = read_log(f"{KOUT}/nb4/nb4-banhateml.log")
nlog = 0
for model, mode, sch, cvr, c1, mac in re.findall(r"-> (\S+) \| (\S+): Schema=([\d.]+)%, CVR=([\d.]+)%, 1C=([\d.]+), Mac=([\d.]+)", out4):
    s = summ[(summ.model == model) & (summ["mode"] == mode)].iloc[0]; nlog += 1
    check(abs(float(c1) - s.official_1c) < 6e-5 and abs(float(mac) - s.avg_macro_f1) < 6e-5 and abs(float(cvr) - s.cvr_schema_valid_pct) < 6e-3, f"NB4 log {model}/{mode} disagrees")
print(f"log lines checked against summary: {nlog}")

print("\n=========== PROBLEMS FOUND (NB3+NB4) ===========")
print("\n".join(problems) if problems else "none")
