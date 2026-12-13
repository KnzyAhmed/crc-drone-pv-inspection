"""Numbers for Dr. Mona's second review. No training; reads saved probabilities and result CSVs.

    .venv/bin/python notebooks/11_table_one_version.py   -> results/review/unseen_fullpool_by_run.csv, table_one_version.txt

A. Unseen-plant FNR, TNR, workload and accuracy per run, calibrated on ALL calibration photographs
   (one version for every unseen-plant number in the paper).
B. On-site recalibration with a 50-image budget, per classifier (from results/gaps/label_budget_by_run.csv).
C. Per-group rule with severity-based targets (different alpha per fault group), similar data.
"""
import pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent.parent
PROBS = ROOT / "results" / "classifiers" / "probs"; OUT = ROOT / "results" / "review"
H, PREV, ALPHA, TRIALS = 3, 0.02, 0.05, 200
MODELS = ["mobilenetv3_small", "efficientnet_b0", "resnet50", "vit_small", "convnext_tiny"]
CLASSES = ["bottom dirt", "break", "debris cover", "healthy panel", "hot cell", "junction box heat", "shadow",
           "short circuit panel", "string short circuit", "substring open circuit"]
GROUPS = {"soiling/shading": ["bottom dirt", "debris cover", "shadow"], "local hotspot": ["hot cell", "junction box heat", "break"],
          "circuit fault": ["short circuit panel", "string short circuit", "substring open circuit"]}
IDX = {g: [CLASSES.index(c) for c in m] for g, m in GROUPS.items()}
log = open(OUT / "table_one_version.txt", "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
def thr(scores, alpha=ALPHA):
    s = np.sort(scores); k = int(np.floor(alpha * (len(s) + 1))) - 1
    return 0.0 if k < 0 else float(s[k])
def W(fnr, tnr): return PREV * (1 - fnr) + (1 - PREV) * (1 - tnr)

runs = []
for f in sorted(PROBS.glob("*.npz")):
    name, tag, seed = f.stem.split("__"); z = np.load(f)
    runs.append(dict(model=name, tag=tag, seed=int(seed[1:]), **{k: z[k] for k in z.files if k[:2] in ("P_", "y_", "ph")}))

# ---------------------------------------------------------------- A
rows = []
for r in [r for r in runs if r["tag"] != "photo"]:
    P, y = r["P_test"], r["y_test"]; d = y != H
    c = (1 - P[:, H]) < thr(1 - r["P_pool"][r["y_pool"] != H, H])
    rows.append(dict(model=r["model"], seed=r["seed"], plant=r["tag"][5:], acc=(P.argmax(1) == y).mean(), fnr=c[d].mean(), tnr=c[~d].mean()))
A = pd.DataFrame(rows); A.to_csv(OUT / "unseen_fullpool_by_run.csv", index=False)
pp = A.groupby(["model", "plant"])[["acc", "fnr", "tnr"]].mean()
m = pp.groupby("model").mean().loc[MODELS]
T = pd.DataFrame({"acc": 100 * m.acc, "fnr": 100 * m.fnr, "W": 100 * W(m.fnr, m.tnr), "above": (pp.fnr > ALPHA).groupby("model").sum().loc[MODELS]})
say("=== A. unseen plant, all calibration photographs (%) ===\n", T.round(1).to_string(), "\nmean:", T.mean().round(1).to_dict())
per_plant = (100 * pp.fnr.unstack("model")[MODELS]); per_plant["mean"] = per_plant.mean(1)
say(per_plant.round(1).sort_values("mean").to_string())

# ---------------------------------------------------------------- B
b = pd.read_csv(ROOT / "results/gaps/label_budget_by_run.csv"); b = b[b.labels == 50]
bm = b.groupby(["model", "plant"])[["miss", "not_skipped", "faulty_labels", "unsafe_draws"]].mean().groupby("model").mean().loc[MODELS]
say("\n=== B. on-site recalibration, 50-image budget (8 plants; %) ===\n", (bm.assign(miss=100 * bm.miss, not_skipped=100 * bm.not_skipped, unsafe_draws=100 * bm.unsafe_draws)).round(1).to_string(),
    "\nmean FNR %.1f  W %.1f  faulty labels %.0f" % (100 * bm.miss.mean(), 100 * bm.not_skipped.mean(), bm.faulty_labels.mean()))

# ---------------------------------------------------------------- C
def gscores(P): return np.stack([P[:, ix].sum(1) / (P[:, ix].sum(1) + P[:, H] + 1e-12) for ix in IDX.values()], 1)
def halves(photo, rng):
    ids = np.unique(photo); rng.shuffle(ids); return np.isin(photo, ids[: len(ids) // 2])
TARGETS = {"equal 5/5/5": [0.05, 0.05, 0.05], "severity 10/5/2": [0.10, 0.05, 0.02]}
rows = []
for r in [r for r in runs if r["tag"] == "photo"]:
    rng = np.random.default_rng(r["seed"]); P, y, ph = r["P_pool"], r["y_pool"], r["photo_pool"]; S = gscores(P)
    for _ in range(TRIALS):
        mk = halves(ph, rng)
        for name, al in TARGETS.items():
            tk = np.array([thr(S[mk][np.isin(y[mk], ix), j], al[j]) for j, ix in enumerate(IDX.values())])
            c = (S[~mk] < tk).all(1); yt = y[~mk]
            row = dict(model=r["model"], targets=name, tnr=c[yt == H].mean(), fnr=c[yt != H].mean())
            for j, (g, ix) in enumerate(IDX.items()): row[g] = c[np.isin(yt, ix)].mean()
            rows.append(row)
C = pd.DataFrame(rows).groupby(["targets", "model"]).mean().groupby("targets").mean()
C["W"] = W(C.fnr, C.tnr)
say("\n=== C. per-group rule with different targets per group, similar data (%; mean of classifiers) ===\n", (100 * C).round(1).to_string())
log.close()
