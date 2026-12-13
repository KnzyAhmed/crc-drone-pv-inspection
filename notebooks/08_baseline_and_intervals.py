"""Numbers added after the independent review. No training; reads the saved probabilities.

    .venv/bin/python notebooks/08_baseline_and_intervals.py   -> results/review/baseline.txt, baseline_by_model.csv

A. Baseline with no calibration: clear an image when the classifier's top class is "healthy".
B. Plant-bootstrap interval, median and seed range for the unseen-plant FNR (one cut-off, alpha 5%, full calibration set).
C. Share of single on-site recalibrations (half of the plant) above 5%.
"""
import pathlib, numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROBS = ROOT / "results" / "classifiers" / "probs"; OUT = ROOT / "results" / "review"; OUT.mkdir(parents=True, exist_ok=True)
H, PREV, ALPHA, TRIALS = 3, 0.02, 0.05, 200
MODELS = ["mobilenetv3_small", "efficientnet_b0", "resnet50", "vit_small", "convnext_tiny"]
log = open(OUT / "baseline.txt", "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")

def W(fnr, tnr): return PREV * (1 - fnr) + (1 - PREV) * (1 - tnr)
def thr(scores):
    s = np.sort(scores); k = int(np.floor(ALPHA * (len(s) + 1))) - 1
    return 0.0 if k < 0 else float(s[k])
def halves(photo, rng):
    ids = np.unique(photo); rng.shuffle(ids); return np.isin(photo, ids[: len(ids) // 2])

runs = []
for f in sorted(PROBS.glob("*.npz")):
    name, tag, seed = f.stem.split("__"); z = np.load(f)
    runs.append(dict(model=name, tag=tag, seed=int(seed[1:]), **{k: z[k] for k in z.files if k[:2] in ("P_", "y_", "ph")}))
photo = [r for r in runs if r["tag"] == "photo"]; lopo = [r for r in runs if r["tag"] != "photo"]

# ---------------------------------------------------------------- A. baseline
rows = []
for r in photo:
    P, y = r["P_pool"], r["y_pool"]; c = P.argmax(1) == H; d = y != H
    rows.append(dict(setting="similar", model=r["model"], seed=r["seed"], plant="-", fnr=c[d].mean(), tnr=c[~d].mean()))
for r in lopo:
    P, y = r["P_test"], r["y_test"]; c = P.argmax(1) == H; d = y != H
    rows.append(dict(setting="unseen", model=r["model"], seed=r["seed"], plant=r["tag"][5:], fnr=c[d].mean(), tnr=c[~d].mean()))
B = pd.DataFrame(rows)
sim = B[B.setting == "similar"].groupby("model")[["fnr", "tnr"]].mean()
pl = B[B.setting == "unseen"].groupby(["model", "plant"])[["fnr", "tnr"]].mean()
un = pl.groupby("model").mean()
above = (pl.fnr > ALPHA).groupby("model").sum()
T = pd.DataFrame({"sim_fnr": 100 * sim.fnr, "sim_W": 100 * W(sim.fnr, sim.tnr), "unseen_fnr": 100 * un.fnr,
                  "unseen_W": 100 * W(un.fnr, un.tnr), "plants_above": above}).loc[MODELS]
T.to_csv(OUT / "baseline_by_model.csv")
say("=== A. baseline: clear when the top class is healthy (%) ===\n", T.round(1).to_string())
say("mean of classifiers:", T.mean().round(1).to_dict(), "| plants above 5%:", f"{int(T.plants_above.min())}-{int(T.plants_above.max())} of 8")

# ---------------------------------------------------------------- B. unseen-plant FNR spread
rows = []
for r in lopo:
    c = (1 - r["P_test"][:, H]) < thr(1 - r["P_pool"][r["y_pool"] != H, H]); d = r["y_test"] != H
    rows.append(dict(model=r["model"], seed=r["seed"], plant=r["tag"][5:], fnr=c[d].mean()))
L = pd.DataFrame(rows)
per_plant = 100 * L.groupby("plant").fnr.mean()                      # mean over classifiers and seeds
rng = np.random.default_rng(0)
boot = [per_plant.sample(len(per_plant), replace=True, random_state=int(rng.integers(1 << 31))).mean() for _ in range(10000)]
say("\n=== B. unseen-plant FNR, one cut-off, alpha 5% ===")
say("per plant (mean of classifiers and seeds):\n", per_plant.round(1).to_string())
say(f"mean over plants {per_plant.mean():.1f} | median plant {per_plant.median():.1f} | "
    f"plant-bootstrap 95% interval {np.percentile(boot, 2.5):.0f}-{np.percentile(boot, 97.5):.0f}")
seed = 100 * L.groupby(["model", "seed", "plant"]).fnr.mean().groupby(["model", "seed"]).mean().unstack("seed").loc[MODELS]
say("mean over plants by classifier and seed:\n", seed.round(1).to_string())
say(f"range over classifiers and seeds: {seed.values.min():.1f}-{seed.values.max():.1f}")

# ---------------------------------------------------------------- C. on-site recalibration (half of the plant), single draws
rows = []
for r in lopo:
    rng = np.random.default_rng(r["seed"]); P, y, ph = r["P_test"], r["y_test"], r["photo_test"]
    for _ in range(TRIALS):
        m = halves(ph, rng); c = (1 - P[~m, H]) < thr(1 - P[m][y[m] != H, H]); d = y[~m] != H
        rows.append(dict(model=r["model"], plant=r["tag"][5:], fnr=c[d].mean()))
C = pd.DataFrame(rows)
say("\n=== C. on-site recalibration on half of the plant ===")
say(f"mean FNR {100 * C.groupby(['model', 'plant']).fnr.mean().mean():.1f} | share of single draws above 5%: {100 * (C.fnr > ALPHA).mean():.0f}%")
say("FNR by plant (%):\n", (100 * C.groupby("plant").fnr.mean()).round(1).to_string())
log.close()
