"""Three follow-up analyses on the saved classifier outputs (results/classifiers/probs); no training.

  A. fault grouping : repeat the per-group analysis with the PVF-10 paper's own grouping
                      (repairable / irreparable, Wang et al. 2024) next to our three physical groups
  B. label budget   : at an unseen plant, how many labelled on-site images make the cut-off safe again?
  C. label-free fix : weighted conformal cut-off under covariate shift (Tibshirani et al. 2019): weights
                      from a domain classifier (calibration plants vs the new plant's UNLABELLED images)
                      on the classifier's log-probabilities; in the spirit of RiskPath-PV's weighted CRC

alpha = 0.05, 2% fault prevalence for "not skipped", 200 random draws where a draw is needed.
Usage: .venv/bin/python notebooks/05_gap_analyses.py      Output: results/gaps/
"""
import pathlib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROBS = ROOT / "results" / "classifiers" / "probs"; OUT = ROOT / "results" / "gaps"; OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["bottom dirt", "break", "debris cover", "healthy panel", "hot cell", "junction box heat", "shadow",
           "short circuit panel", "string short circuit", "substring open circuit"]
H = 3; ALPHA, PREV, TRIALS = 0.05, 0.02, 200
MODELS = ["mobilenetv3_small", "efficientnet_b0", "resnet50", "vit_small", "convnext_tiny"]
GROUPINGS = {
    "ours (3 physical groups)": {"soiling/shading": ["bottom dirt", "debris cover", "shadow"],
                                 "local hotspot": ["hot cell", "junction box heat", "break"],
                                 "circuit fault": ["short circuit panel", "string short circuit", "substring open circuit"]},
    "PVF-10 paper (2 groups)": {"repairable": ["bottom dirt", "debris cover", "shadow", "short circuit panel"],
                                "irreparable": ["substring open circuit", "string short circuit", "break", "junction box heat", "hot cell"]},
}
IDX = {gn: {g: [CLASSES.index(c) for c in mem] for g, mem in G.items()} for gn, G in GROUPINGS.items()}
pd.set_option("display.width", 250)

def clear_threshold(scores, alpha=ALPHA):     # largest t with (#{s < t} + 1) / (n + 1) <= alpha; clear when score < t
    s = np.sort(scores); k = int(np.floor(alpha * (len(s) + 1))) - 1
    return 0.0 if k < 0 else float(s[k])

def not_skipped(miss, hc): return PREV * (1 - miss) + (1 - PREV) * (1 - hc)

def gscores(P, idx): return np.stack([P[:, ix].sum(1) / (P[:, ix].sum(1) + P[:, H] + 1e-12) for ix in idx.values()], 1)

def cleared(Pc, yc, Pt, idx=None):
    if idx is None: return (1 - Pt[:, H]) < clear_threshold(1 - Pc[yc != H, H])
    S = gscores(Pc, idx); tk = np.array([clear_threshold(S[np.isin(yc, ix), j]) for j, ix in enumerate(idx.values())])
    return (gscores(Pt, idx) < tk).all(1)

def halves(photo, rng):
    ids = np.unique(photo); rng.shuffle(ids); return np.isin(photo, ids[: len(ids) // 2])

runs = []
for f in sorted(PROBS.glob("*.npz")):
    name, tag, seed = f.stem.split("__"); z = np.load(f)
    runs.append(dict(model=name, tag=tag, seed=int(seed[1:]), **{k: z[k] for k in z.files if k[:2] in ("P_", "y_", "ph")}))
photo_runs = [r for r in runs if r["tag"] == "photo"]; lopo_runs = [r for r in runs if r["tag"] != "photo"]
print(len(photo_runs), "similar-data runs,", len(lopo_runs), "unseen-plant runs\n")

# ------------------------------------------------------------------ A. grouping
rows = []
def group_eval(r, setting, draws):          # draws: list of (Pc, yc, Pt, yt)
    for gn, idx in IDX.items():
        for rule, use in [("one cut-off", None), ("one cut-off per group", idx)]:
            miss, hc, fm, fn = [], [], np.zeros(len(idx)), np.zeros(len(idx))
            for Pc, yc, Pt, yt in draws:
                c = cleared(Pc, yc, Pt, use); d = yt != H; miss.append(c[d].mean()); hc.append(c[~d].mean())
                for j, ix in enumerate(idx.values()):
                    sel = np.isin(yt, ix); fm[j] += c[sel].sum(); fn[j] += sel.sum()
            g = fm / np.maximum(fn, 1)
            rows.append(dict(model=r["model"], seed=r["seed"], setting=setting, grouping=gn, rule=rule, miss=np.mean(miss),
                             worst_group_miss=g.max(), not_skipped=not_skipped(np.mean(miss), np.mean(hc)),
                             **{f"miss::{k}": g[j] for j, k in enumerate(idx)}))
for r in photo_runs:
    rng = np.random.default_rng(r["seed"]); P, y, ph = r["P_pool"], r["y_pool"], r["photo_pool"]; D = []
    for _ in range(TRIALS):
        m = halves(ph, rng); D.append((P[m], y[m], P[~m], y[~m]))
    group_eval(r, "similar data", D)
for r in lopo_runs:
    rng = np.random.default_rng(r["seed"]); P, y, ph = r["P_test"], r["y_test"], r["photo_test"]; D = []
    for _ in range(TRIALS):
        m = halves(ph, rng); D.append((P[m], y[m], P[~m], y[~m]))
    group_eval(r, "unseen plant, recalibrated on site", D)
    group_eval(r, "unseen plant", [(r["P_pool"], r["y_pool"], P, y)])
A = pd.DataFrame(rows); A.to_csv(OUT / "grouping_by_run.csv", index=False)
print("=== A. fault grouping (mean over classifiers, seeds, plants; %) ===")
for gn in IDX:
    cols = ["miss", "worst_group_miss", "not_skipped"] + [f"miss::{k}" for k in IDX[gn]]
    t = A[A.grouping == gn].groupby(["setting", "rule"], sort=False)[cols].mean() * 100
    print(gn); print(t.round(1).to_string(), "\n")
t = A[(A.setting == "similar data") & (A.grouping == "PVF-10 paper (2 groups)")].groupby(["rule", "model"], sort=False)[
    ["miss", "miss::repairable", "miss::irreparable", "not_skipped"]].mean() * 100
print("PVF-10 paper grouping, similar data, per classifier"); print(t.round(1).to_string(), "\n")

# ------------------------------------------------------------------ B. label budget
rows = []
for r in lopo_runs:
    rng = np.random.default_rng(100 + r["seed"]); P, y, ph = r["P_test"], r["y_test"], r["photo_test"]
    ids = np.unique(ph); sizes = pd.Series(ph).value_counts()
    c = cleared(r["P_pool"], r["y_pool"], P); d = y != H
    rows.append(dict(model=r["model"], plant=r["tag"][5:], seed=r["seed"], labels=0, faulty_labels=0.0, miss=c[d].mean(),
                     not_skipped=not_skipped(c[d].mean(), c[~d].mean()), unsafe_draws=float(c[d].mean() > ALPHA), no_cutoff=0.0))
    for m in [50, 100, 200, 400]:
        if m > 0.6 * len(y): continue
        ms, hs, nf, none = [], [], [], 0
        for _ in range(TRIALS):
            rng.shuffle(ids); k = int(np.searchsorted(np.cumsum(sizes[ids].to_numpy()), m)) + 1     # whole photos until >= m images
            lab = np.isin(ph, ids[:k]); t = clear_threshold(1 - P[lab & d, H]); none += t == 0.0
            c = (1 - P[~lab, H]) < t; dd = d[~lab]; ms.append(c[dd].mean()); hs.append(c[~dd].mean()); nf.append((lab & d).sum())
        rows.append(dict(model=r["model"], plant=r["tag"][5:], seed=r["seed"], labels=m, faulty_labels=np.mean(nf), miss=np.mean(ms),
                         not_skipped=not_skipped(np.mean(ms), np.mean(hs)), unsafe_draws=np.mean(np.array(ms) > ALPHA), no_cutoff=none / TRIALS))
B = pd.DataFrame(rows); B.to_csv(OUT / "label_budget_by_run.csv", index=False)
print("=== B. label budget at the unseen plant (one cut-off; %; mean over classifiers, seeds, plants) ===")
t = B.groupby("labels").agg(plants=("plant", "nunique"), faulty_labels=("faulty_labels", "mean"), miss=("miss", "mean"),
                            not_skipped=("not_skipped", "mean"), draws_above_5pct=("unsafe_draws", "mean"), no_cutoff_possible=("no_cutoff", "mean"))
t[["miss", "not_skipped", "draws_above_5pct", "no_cutoff_possible"]] *= 100; print(t.round(1).to_string(), "\n")
print("faults skipped (%) by plant and labels"); print((B.groupby(["plant", "labels"]).miss.mean().unstack() * 100).round(1).to_string())
print("faults skipped (%) by classifier and labels"); print((B.groupby(["model", "labels"]).miss.mean().unstack().reindex(MODELS) * 100).round(1).to_string(), "\n")

# ------------------------------------------------------------------ C. label-free weighted cut-off
def weights(Pc, Pt):
    X = np.log(np.vstack([Pc, Pt]) + 1e-6); X = (X - X.mean(0)) / (X.std(0) + 1e-9); dom = np.r_[np.zeros(len(Pc)), np.ones(len(Pt))]
    p = np.zeros(len(X))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, dom):
        p[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], dom[tr]).predict_proba(X[te])[:, 1]
    p = np.clip(p, 1e-3, 1 - 1e-3); w = p / (1 - p) * len(Pc) / len(Pt)
    return w[: len(Pc)], w[len(Pc):], roc_auc_score(dom, p)

def weighted_clear(sc, wc, st, wt):          # clear x when (weight of faulty calibration scores <= s(x), plus w(x)) / (total + w(x)) <= alpha
    o = np.argsort(sc); s = sc[o]; cw = np.concatenate([[0.0], np.cumsum(wc[o])])
    below = cw[np.searchsorted(s, st, side="right")]
    return (below + wt) / (cw[-1] + wt) <= ALPHA

rows = []
for r in lopo_runs:
    Pc, yc, Pt, yt = r["P_pool"], r["y_pool"], r["P_test"], r["y_test"]; d = yt != H; dc = yc != H
    wc, wt, a = weights(Pc, Pt)
    for rule, c in [("plain cut-off", cleared(Pc, yc, Pt)),
                    ("weighted, label-free", weighted_clear(1 - Pc[dc, H], wc[dc], 1 - Pt[:, H], wt)),
                    ("weighted, check with equal weights", weighted_clear(1 - Pc[dc, H], np.ones(dc.sum()), 1 - Pt[:, H], np.ones(len(Pt))))]:
        rows.append(dict(model=r["model"], plant=r["tag"][5:], seed=r["seed"], rule=rule, miss=c[d].mean(), healthy_cleared=c[~d].mean(),
                         not_skipped=not_skipped(c[d].mean(), c[~d].mean()), domain_auc=a,
                         eff_n=wc[dc].sum() ** 2 / (wc[dc] ** 2).sum(), n_cal_faulty=int(dc.sum())))
C = pd.DataFrame(rows); C.to_csv(OUT / "weighted_by_run.csv", index=False)
print("=== C. label-free weighted cut-off at the unseen plant (%) ===")
t = C.groupby("rule", sort=False).agg(miss=("miss", "mean"), not_skipped=("not_skipped", "mean"), domain_auc=("domain_auc", "mean"), eff_n=("eff_n", "mean"))
t[["miss", "not_skipped"]] *= 100; print(t.round(2).to_string(), "\n")
pm = C.groupby(["rule", "plant", "model"], sort=False).miss.mean().unstack()[MODELS] * 100
for rule in ["plain cut-off", "weighted, label-free"]:
    print(rule, "| faults skipped (%) by plant"); print(pm.loc[rule].round(1).to_string()); print("plants above 5%:", (pm.loc[rule] > 5).sum().to_dict(), "\n")
print("by classifier"); print((C.groupby(["rule", "model"], sort=False)[["miss", "not_skipped"]].mean() * 100).round(1).unstack(0).reindex(MODELS).to_string())
