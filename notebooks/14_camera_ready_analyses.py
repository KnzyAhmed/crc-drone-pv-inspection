"""Analyses asked for by the ICCA'26 reviewer. No training; reads saved probabilities and result CSVs.

    .venv/bin/python notebooks/14_camera_ready_analyses.py   -> results/camera_ready/*.txt, *.csv

A. Workload at other fault rates (Eq. 1) for each setting, and the labelling cost of ~38 faulty examples.
B. Weighted cut-off when the unlabelled images of the new plant have a realistic fault rate.
C. Confidence intervals: plant bootstrap for unseen-plant numbers, spread of single calibrations on similar data.
"""
import pathlib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROBS = ROOT / "results" / "classifiers" / "probs"; OUT = ROOT / "results" / "camera_ready"; OUT.mkdir(parents=True, exist_ok=True)
H, ALPHA = 3, 0.05
MODELS = ["mobilenetv3_small", "efficientnet_b0", "resnet50", "vit_small", "convnext_tiny"]
RHOS = [0.005, 0.01, 0.02, 0.05, 0.10]
log = open(OUT / "analyses.txt", "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
def W(fnr, tnr, rho): return rho * (1 - fnr) + (1 - rho) * (1 - tnr)
def thr(scores):
    s = np.sort(scores); k = int(np.floor(ALPHA * (len(s) + 1))) - 1
    return 0.0 if k < 0 else float(s[k])

# ------------------------------------------------------------------ A. workload at other fault rates
runs = pd.read_csv(ROOT / "results/classifiers/crc_by_run.csv")
sim = runs[(runs.test == "similar data") & (runs.method == "pooled")].groupby("model")[["miss", "healthy_cleared"]].mean().mean()
uns = pd.read_csv(ROOT / "results/review/unseen_fullpool_by_run.csv").groupby(["model", "plant"])[["fnr", "tnr"]].mean().groupby("model").mean().mean()
lb = pd.read_csv(ROOT / "results/gaps/label_budget_by_run.csv"); lb = lb[lb.labels == 50]
f50 = lb.miss.mean(); ns50 = lb.not_skipped.mean(); t50 = 1 - (ns50 - 0.02 * (1 - f50)) / 0.98      # TNR recovered from W at rho = 2%
base = pd.read_csv(ROOT / "results/review/baseline_by_model.csv", index_col=0)
rows = []
for name, f, t in [("similar data, CRC", sim.miss, sim.healthy_cleared), ("unseen plant, CRC", uns.fnr, uns.tnr),
                   ("unseen plant, recalibrated (50 labels)", f50, t50)]:
    rows.append(dict(setting=name, FNR=100 * f, TNR=100 * t, **{f"W at {100 * r:g}%": 100 * W(f, t, r) for r in RHOS}))
A = pd.DataFrame(rows).set_index("setting"); A.to_csv(OUT / "workload_by_fault_rate.csv")
say("=== A. projected workload W (%) at other fault rates (mean of five classifiers) ===\n", A.round(1).to_string())
say("\nlabelling cost of 38 faulty examples: " + ", ".join(f"{100 * r:g}% faults -> {38 / r:,.0f} panels" for r in RHOS))

# ------------------------------------------------------------------ B. weighted cut-off at a realistic fault rate of the new plant
def fit_weights(Pc, Pu, Pall):
    """Domain classifier: calibration images (0) vs unlabelled images of the new plant (1); weights for Pc and Pall."""
    X = np.log(np.vstack([Pc, Pu]) + 1e-6); mu, sd = X.mean(0), X.std(0) + 1e-9
    dom = np.r_[np.zeros(len(Pc)), np.ones(len(Pu))]
    lr = LogisticRegression(C=1.0, max_iter=2000).fit((X - mu) / sd, dom)
    p = lambda P: np.clip(lr.predict_proba((np.log(P + 1e-6) - mu) / sd)[:, 1], 1e-3, 1 - 1e-3)
    k = len(Pc) / len(Pu); pc, pa = p(Pc), p(Pall)
    return pc / (1 - pc) * k, pa / (1 - pa) * k

def weighted_clear(sc, wc, st, wt):
    o = np.argsort(sc); s = sc[o]; cw = np.concatenate([[0.0], np.cumsum(wc[o])])
    return (cw[np.searchsorted(s, st, side="right")] + wt) / (cw[-1] + wt) <= ALPHA

rows = []
for f in sorted(PROBS.glob("*lopo*.npz")):
    name, tag, seed = f.stem.split("__"); z = np.load(f)
    Pc, yc, Pt, yt = z["P_pool"], z["y_pool"], z["P_test"], z["y_test"]; dc, dt = yc != H, yt != H
    rng = np.random.default_rng(int(seed[1:]))
    for rho in [0.02, 0.10, None]:                      # None = the plant's own fault rate (57-83%)
        for rep in range(5 if rho else 1):
            if rho is None: Pu = Pt
            else:                                       # all healthy images plus enough faulty ones for a fault rate of rho
                nh = (~dt).sum(); nf = max(1, int(round(rho / (1 - rho) * nh)))
                Pu = np.vstack([Pt[~dt], Pt[dt][rng.choice(dt.sum(), nf, replace=False)]])
            wc, wa = fit_weights(Pc, Pu, Pt)
            c = weighted_clear(1 - Pc[dc, H], wc[dc], 1 - Pt[:, H], wa)
            rows.append(dict(model=name, plant=tag[5:], seed=int(seed[1:]), pool_fault_rate="own" if rho is None else f"{100 * rho:g}%",
                             rep=rep, fnr=c[dt].mean(), tnr=c[~dt].mean()))
Bdf = pd.DataFrame(rows); Bdf.to_csv(OUT / "weighted_realistic_by_run.csv", index=False)
pp = Bdf.groupby(["pool_fault_rate", "model", "plant"])[["fnr", "tnr"]].mean()
tab = pd.DataFrame({"FNR": 100 * pp.fnr.groupby(["pool_fault_rate", "model"]).mean().groupby("pool_fault_rate").mean(),
                    "plants above 5% (mean of classifiers)": (pp.fnr > ALPHA).groupby(["pool_fault_rate", "model"]).sum().groupby("pool_fault_rate").mean(),
                    "W at 2%": 100 * W(pp.fnr, pp.tnr, 0.02).groupby(["pool_fault_rate", "model"]).mean().groupby("pool_fault_rate").mean()})
say("\n=== B. weighted cut-off by fault rate of the unlabelled new-plant images used to fit the weights ===\n", tab.round(1).to_string())
say("by classifier (FNR %):\n", (100 * pp.fnr.groupby(["pool_fault_rate", "model"]).mean().unstack("model")[MODELS]).round(1).to_string())

# ------------------------------------------------------------------ C. confidence intervals
rng = np.random.default_rng(0)
def boot(per_plant, n=10000):
    v = np.asarray(per_plant); m = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])
U = pd.read_csv(ROOT / "results/review/unseen_fullpool_by_run.csv").groupby(["model", "plant"]).fnr.mean() * 100
rows = []
for m in MODELS:
    lo, hi = boot(U.loc[m]); rows.append(dict(model=m, unseen_FNR=U.loc[m].mean(), lo=lo, hi=hi))
lo, hi = boot(U.groupby("plant").mean()); rows.append(dict(model="mean of five", unseen_FNR=U.groupby("plant").mean().mean(), lo=lo, hi=hi))
R50 = lb.groupby(["model", "plant"]).miss.mean() * 100
for m in MODELS + ["mean of five"]:
    v = R50.groupby("plant").mean() if m == "mean of five" else R50.loc[m]
    lo, hi = boot(v); rows[[r["model"] for r in rows].index(m)].update(recal_FNR=v.mean(), recal_lo=lo, recal_hi=hi)
C = pd.DataFrame(rows).set_index("model"); C.to_csv(OUT / "confidence_intervals.csv")
say("\n=== C. plant-bootstrap 95% intervals (8 plants), FNR % ===\n", C.round(1).to_string())
# spread of single calibrations on similar data (from the per-draw file of 07_review_checks if present)
say("\nsimilar data, single calibrations: see results/review/checks.txt (47% of draws above 5%, 90th percentile 6.7%)")
log.close()
