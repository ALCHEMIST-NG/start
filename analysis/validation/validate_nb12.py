"""Validate NB1 and NB2 Kaggle outputs against raw logits and the official data files.

Usage: python validate_nb12.py <repo>/results/v2 <data_dir with test.csv, dev.csv, banhadex_test.json, v2_ids.csv>
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score

KOUT, DATA = sys.argv[1], sys.argv[2]
TYPE_LABELS = ["None", "Abusive", "Profane", "Political Hate", "Religious Hate", "Sexism"]
TARGET_LABELS = ["None", "Individual", "Organization", "Community", "Society"]
SEV_LABELS = ["Little to None", "Mild", "Severe"]
TYPE6_TO_5 = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3, 5: 4}
LEGAL = [(0, 0, 0)] + [(t, g, s) for t in range(1, 6) for g in range(5) for s in range(3)]
LT = np.array([x[0] for x in LEGAL]); LG = np.array([x[1] for x in LEGAL]); LS = np.array([x[2] for x in LEGAL])

problems = []


def check(cond, msg):
    if not cond:
        problems.append(msg)
    return cond


def labels_of(df):
    return (np.array([TYPE_LABELS.index(x) for x in df.type_of_hate]),
            np.array([TARGET_LABELS.index(x) for x in df.target_of_hate]),
            np.array([SEV_LABELS.index(x) for x in df.severity_of_hate]))


def softmax(z, T=1.0):
    x = z / T
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


def fit_T(z, y):
    def nll(T):
        s = z / T
        s = s - s.max(1, keepdims=True)
        lp = s - np.log(np.exp(s).sum(1, keepdims=True))
        return float(-lp[np.arange(len(y)), y].mean())
    return float(minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded").x)


def ece(p, y, n=15):
    conf, pred = p.max(1), p.argmax(1)
    acc = (pred == y).astype(float)
    b = np.linspace(0, 1, n + 1)
    out = 0.0
    for i in range(n):
        m = (conf > b[i]) & (conf <= b[i + 1]) if i > 0 else (conf >= b[i]) & (conf <= b[i + 1])
        if m.any():
            out += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(out)


def score(yt, yg, ys, pt, pg, ps):
    f = lambda a, b: float(f1_score(a, b, average="macro", zero_division=0))
    tm, gm, sm = f(yt, pt), f(yg, pg), f(ys, ps)
    ti, gi, si = (yt == pt).mean(), (yg == pg).mean(), (ys == ps).mean()
    viol = (pt == 0) & ((pg != 0) | (ps != 0))
    yt5, pt5 = np.vectorize(TYPE6_TO_5.get)(yt), np.vectorize(TYPE6_TO_5.get)(pt)
    t5m, t5i = f(yt5, pt5), (yt5 == pt5).mean()
    return {
        "type_macro_f1": tm, "target_macro_f1": gm, "sev_macro_f1": sm, "avg_macro_f1": (tm + gm + sm) / 3,
        "type_micro_f1": ti, "target_micro_f1": gi, "sev_micro_f1": si, "official_1c": (ti + gi + si) / 3,
        "joint_exact_match": float(((yt == pt) & (yg == pg) & (ys == ps)).mean()),
        "violations": int(viol.sum()), "cvr_pct": float(viol.mean() * 100),
        "avg_macro_f1_5cls": (t5m + gm + sm) / 3, "official_1c_5cls": (t5i + gi + si) / 3,
        "type_per_class_f1": list(f1_score(yt, pt, average=None, labels=range(6), zero_division=0)),
        "target_per_class_f1": list(f1_score(yg, pg, average=None, labels=range(5), zero_division=0)),
        "sev_per_class_f1": list(f1_score(ys, ps, average=None, labels=range(3), zero_division=0)),
    }


def legal_argmax(pt, pg, ps):
    lp = np.log(np.clip(pt, 1e-12, 1))[:, LT] + np.log(np.clip(pg, 1e-12, 1))[:, LG] + np.log(np.clip(ps, 1e-12, 1))[:, LS]
    b = lp.argmax(1)
    return LT[b], LG[b], LS[b]


def maxdiff(ref, new, keys=None):
    d = 0.0
    for k, v in new.items():
        if keys and k not in keys:
            continue
        if k not in ref:
            continue
        a, b = np.asarray(ref[k], float), np.asarray(v, float)
        d = max(d, float(np.abs(a - b).max()))
    return d


def read_log(path):
    log = json.load(open(path))
    return "".join(e["data"] for e in log if e["stream_name"] == "stdout")


test = pd.read_csv(f"{DATA}/test.csv", keep_default_na=False)
dev = pd.read_csv(f"{DATA}/dev.csv", keep_default_na=False)
TY, TG, TS = labels_of(test)
DY, DG, DS = labels_of(dev)
print(f"test.csv {len(test)} rows, dev.csv {len(dev)} rows")

# ───────────────────────────── NB1 ─────────────────────────────
print("\n########## NB1 ##########")
R1 = f"{KOUT}/nb1/results_nb1"
jsons = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{R1}/*.json")}
npzs = sorted(glob.glob(f"{R1}/npz/*.npz"))
check(len(jsons) == 18 and len(npzs) == 18, f"NB1: expected 18 json/npz, got {len(jsons)}/{len(npzs)}")
worst = {"raw": 0.0, "repaired": 0.0, "cal_legal_argmax": 0.0, "temps": 0.0, "ece": 0.0}
label_ok = True
for p in npzs:
    rid = os.path.basename(p)[:-4]
    d = np.load(p)
    J = jsons[rid]
    for k in ["test_lt", "test_lg", "test_ls", "dev_lt", "dev_lg", "dev_ls"]:
        check(np.isfinite(d[k]).all(), f"NB1 {rid}: non-finite values in {k}")
    check(d["test_lt"].shape == (10200, 6) and d["dev_lt"].shape == (5024, 6), f"NB1 {rid}: bad shapes")
    if not (np.array_equal(d["test_yt"], TY) and np.array_equal(d["test_yg"], TG) and np.array_equal(d["test_ys"], TS)
            and np.array_equal(d["dev_yt"], DY) and np.array_equal(d["dev_yg"], DG) and np.array_equal(d["dev_ys"], DS)):
        label_ok = False
        problems.append(f"NB1 {rid}: saved labels do not match test.csv/dev.csv order")
    Tt, Tg, Ts = fit_T(d["dev_lt"], DY), fit_T(d["dev_lg"], DG), fit_T(d["dev_ls"], DS)
    worst["temps"] = max(worst["temps"], abs(Tt - J["temperatures"]["type"]), abs(Tg - J["temperatures"]["target"]), abs(Ts - J["temperatures"]["sev"]))
    at, ag, as_ = d["test_lt"].argmax(1), d["test_lg"].argmax(1), d["test_ls"].argmax(1)
    m_raw = score(TY, TG, TS, at, ag, as_)
    worst["raw"] = max(worst["raw"], maxdiff(J["raw"], m_raw))
    e_raw = np.mean([ece(softmax(d["test_lt"]), TY), ece(softmax(d["test_lg"]), TG), ece(softmax(d["test_ls"]), TS)])
    pc = (softmax(d["test_lt"], Tt), softmax(d["test_lg"], Tg), softmax(d["test_ls"], Ts))
    e_cal = np.mean([ece(pc[0], TY), ece(pc[1], TG), ece(pc[2], TS)])
    worst["ece"] = max(worst["ece"], abs(e_raw - J["raw"]["ece_mean"]), abs(e_cal - J["raw"]["ece_cal"]))
    rg, rs = ag.copy(), as_.copy()
    rewrites = int(((at == 0) & ((ag != 0) | (as_ != 0))).sum())
    rg[at == 0] = 0; rs[at == 0] = 0
    m_rep = score(TY, TG, TS, at, rg, rs)
    worst["repaired"] = max(worst["repaired"], maxdiff(J["repaired"], m_rep))
    check(J["repaired"]["rewrites"] == rewrites, f"NB1 {rid}: rewrites {J['repaired']['rewrites']} != {rewrites}")
    m_j = score(TY, TG, TS, *legal_argmax(*pc))
    worst["cal_legal_argmax"] = max(worst["cal_legal_argmax"], maxdiff(J["cal_legal_argmax"], m_j))
    check(m_j["violations"] == 0, f"NB1 {rid}: legal argmax produced violations")
    # model selection: best_epoch must be argmax of 0.5*1C + 0.5*macro over history; early stop rule
    h = J["history"]
    sel = [0.5 * e["dev_official_1c"] + 0.5 * e["dev_macro"] for e in h]
    check(int(np.argmax(sel)) + 1 == J["best_epoch"], f"NB1 {rid}: best_epoch {J['best_epoch']} != argmax {int(np.argmax(sel))+1}")
    check(len(h) == 8 or len(h) - J["best_epoch"] == 3, f"NB1 {rid}: early-stop inconsistent (epochs {len(h)}, best {J['best_epoch']})")
print(f"labels in all 18 npz match test.csv & dev.csv order: {label_ok}")
print("max |recomputed - JSON|:", {k: f"{v:.2e}" for k, v in worst.items()})
for k in ["raw", "repaired", "cal_legal_argmax"]:
    check(worst[k] < 1e-9, f"NB1: {k} metrics differ from recomputation by {worst[k]:.2e}")
check(worst["temps"] < 1e-3, f"NB1: temperatures differ by {worst['temps']:.2e}")
check(worst["ece"] < 1e-6, f"NB1: ECE differs by {worst['ece']:.2e}")
print("epochs run / best epoch per run:", {r: f"{len(j['history'])}/{j['best_epoch']}" for r, j in sorted(jsons.items())})

# CSV vs JSON consistency
allruns = pd.read_csv(f"{R1}/all_runs_nb1.csv")
check(len(allruns) == 45, f"NB1 all_runs rows {len(allruns)} != 45")
mx = 0.0
for _, r in allruns.iterrows():
    J = jsons[f"{r.method}_seed{r.seed}"][r.decoding]
    for c in ["official_1c", "avg_macro_f1", "type_macro_f1", "target_macro_f1", "sev_macro_f1", "joint_exact_match", "cvr_pct", "official_1c_5cls", "avg_macro_f1_5cls"]:
        mx = max(mx, abs(r[c] - J[c]))
print(f"all_runs_nb1.csv vs JSON max diff: {mx:.2e}")
check(mx < 1e-12, "NB1 all_runs csv disagrees with JSON")
diag = pd.read_csv(f"{R1}/diagnostics_nb1.csv")
mx = max(abs(r[c] - jsons[r.run_id]["raw"][c]) for _, r in diag.iterrows() for c in ["official_1c", "avg_macro_f1", "cvr_pct"])
print(f"diagnostics_nb1.csv vs JSON max diff: {mx:.2e}")
check(mx < 1e-12, "NB1 diagnostics csv disagrees with JSON")
# t-tests recomputed
tt = pd.read_csv(f"{R1}/ttests_nb1.csv")
base = allruns[(allruns.method == "unconstrained") & (allruns.decoding == "raw")].sort_values("seed")
mx = 0.0
for _, r in tt.iterrows():
    cur = allruns[(allruns.method == r.method) & (allruns.decoding == r.decoding)].sort_values("seed")
    a, b = cur[r.metric].values, base[r.metric].values
    t, p = (0.0, 1.0) if np.allclose(a - b, 0) else stats.ttest_rel(a, b)
    mx = max(mx, abs(t - r.t_stat), abs(p - r.p_val), abs((a.mean() - b.mean()) - r.delta))
print(f"ttests_nb1.csv recomputed max diff: {mx:.2e}")
check(mx < 1e-9, "NB1 t-tests do not recompute")
# printed log lines for the 4 runs trained in the resume session
out = read_log(f"{KOUT}/nb1/nb1-resume.log")
for rid, body in re.findall(r"RUN: (\S+) \|.*?\n(.*?)(?=\n=+\nRUN:|\n=== NB1)", out, flags=re.S):
    m = re.search(r"TEST raw: 1C=([\d.]+), Mac=([\d.]+), Exact=([\d.]+), CVR=([\d.]+)%", body)
    J = jsons[rid]["raw"]
    # 1C/Mac/Exact are printed with 4 decimals, CVR with 2
    ok = m and all(abs(float(x) - y) <= tol for x, y, tol in zip(m.groups(), [J["official_1c"], J["avg_macro_f1"], J["joint_exact_match"], J["cvr_pct"]], [5.1e-5, 5.1e-5, 5.1e-5, 5.1e-3]))
    check(ok, f"NB1 log line for {rid} disagrees with JSON")
    print(f"log line {rid}: matches JSON = {bool(ok)}")

# ───────────────────────────── NB2 ─────────────────────────────
print("\n########## NB2 ##########")
R2 = f"{KOUT}/nb2/results_nb2"
j2 = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{R2}/*.json") if "eraser" not in p}
n2 = sorted(glob.glob(f"{R2}/*.npz"))
check(len(j2) == 16 and len(n2) == 16, f"NB2: expected 16 json/npz, got {len(j2)}/{len(n2)}")
worst2, label_ok2 = 0.0, True
for p in n2:
    rid = os.path.basename(p)[:-4]
    d = np.load(p)
    for k in ["test_lt", "test_lg", "test_ls"]:
        check(np.isfinite(d[k]).all(), f"NB2 {rid}: non-finite values in {k}")
    if not (np.array_equal(d["test_yt"], TY) and np.array_equal(d["test_yg"], TG) and np.array_equal(d["test_ys"], TS)):
        label_ok2 = False
        problems.append(f"NB2 {rid}: saved labels do not match test.csv order")
    m = score(TY, TG, TS, d["test_lt"].argmax(1), d["test_lg"].argmax(1), d["test_ls"].argmax(1))
    worst2 = max(worst2, maxdiff(j2[rid]["raw"], m))
    check(j2[rid]["cal_legal_argmax"]["violations"] == 0, f"NB2 {rid}: legal argmax has violations")
    # uncalibrated legal argmax as a bound check (calibrated version needs dev logits, which NB2 does not save)
    mu = score(TY, TG, TS, *legal_argmax(softmax(d["test_lt"]), softmax(d["test_lg"]), softmax(d["test_ls"])))
    gap = abs(mu["official_1c"] - j2[rid]["cal_legal_argmax"]["official_1c"])
    check(gap < 0.005, f"NB2 {rid}: cal_legal_argmax 1C differs from uncalibrated legal argmax by {gap:.4f}")
print(f"labels in all 16 npz match test.csv order: {label_ok2}")
print(f"raw metrics max |recomputed - JSON|: {worst2:.2e}")
check(worst2 < 1e-9, f"NB2 raw metrics differ by {worst2:.2e}")
abl = pd.read_csv(f"{R2}/ablations_nb2.csv")
name2id = {f"lambda={x}": f"abl_lam_{x}" for x in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]}
name2id.update({n: f"abl_{n}" for n in ["sched_constant_1.0", "severe_term_0v", "severe_term_2v"]})
mx = max(abs(r[c] - j2[name2id[r.ablation]]["raw"][c]) for _, r in abl.iterrows() for c in ["official_1c", "avg_macro_f1", "cvr_pct", "joint_exact_match"])
print(f"ablations_nb2.csv vs JSON max diff: {mx:.2e}")
check(mx < 1e-12, "NB2 ablations csv disagrees with JSON")
xl = pd.read_csv(f"{R2}/xlmr_runs_nb2.csv")
check(len(xl) == 12, f"NB2 xlmr rows {len(xl)} != 12")
mx = max(abs(r[c] - j2[f"xlmr_{r['mode']}_s{r.seed}"][r.decoding][c]) for _, r in xl.iterrows() for c in ["official_1c", "avg_macro_f1", "cvr_pct", "joint_exact_match"])
print(f"xlmr_runs_nb2.csv vs JSON max diff: {mx:.2e}")
check(mx < 1e-12, "NB2 xlmr csv disagrees with JSON")
# config fields
for rid, J in j2.items():
    if rid.startswith("xlmr"):
        check(J["encoder"] == "xlm-roberta-base", f"NB2 {rid}: encoder {J['encoder']}")
    else:
        check(J["encoder"] == "csebuetnlp/banglabert", f"NB2 {rid}: encoder {J['encoder']}")
# ERASER internal consistency
E = json.load(open(f"{R2}/eraser_v2_results.json"))
for m, heads in E.items():
    for h, attrs in heads.items():
        for a, v in attrs.items():
            comp = [v["comprehensiveness"][k] for k in ["0.05", "0.1", "0.2", "0.5"]]
            suff = [v["sufficiency"][k] for k in ["0.05", "0.1", "0.2", "0.5"]]
            check(abs(np.mean(comp) - v["aopc_comp"]) < 1e-12 and abs(np.mean(suff) - v["aopc_suff"]) < 1e-12, f"NB2 ERASER {m}/{h}/{a}: AOPC != mean")
            check(all(np.diff(comp) > 0), f"NB2 ERASER {m}/{h}/{a}: comprehensiveness not increasing with k {np.round(comp,4)}")
            check(all(np.diff(suff) < 0), f"NB2 ERASER {m}/{h}/{a}: sufficiency not decreasing with k {np.round(suff,4)}")
print("ERASER: AOPC = mean over k, comp rises & suff falls with k -> checked for all 12 entries")
out2 = read_log(f"{KOUT}/nb2/nb2-resume.log")
for rid, a, b, c, e in re.findall(r"Running (\S+) \(.*?\n\s+-> raw 1C=([\d.]+), Mac=([\d.]+), CVR=([\d.]+)% \| cal_jnt 1C=([\d.]+)", out2):
    J = j2[rid]
    ok = all(abs(float(x) - y) < 6e-5 for x, y in zip([a, b, e], [J["raw"]["official_1c"], J["raw"]["avg_macro_f1"], J["cal_legal_argmax"]["official_1c"]])) and abs(float(c) - J["raw"]["cvr_pct"]) < 6e-3
    check(ok, f"NB2 log line {rid} disagrees with JSON")
    print(f"log line {rid}: matches JSON = {ok}")

print("\n=========== PROBLEMS FOUND (NB1+NB2) ===========")
print("\n".join(problems) if problems else "none")
