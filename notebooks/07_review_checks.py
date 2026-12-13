"""Extra numbers asked for in the pre-submission review. No training; reads the saved probabilities.

    .venv/bin/python notebooks/07_review_checks.py      -> results/review/checks.txt

A. Faults skipped at targets of 2%, 5% and 10% (one cut-off): similar data and unseen plant.
B. Spread across single calibrations on similar data: share of draws above target, 90th percentile.
C. Plant sizes: images and faulty images per plant.
D. Unseen plant: mean over plants (used in the paper) versus all faulty images pooled.
"""
import pathlib, numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROBS = ROOT / "results" / "classifiers" / "probs"; OUT = ROOT / "results" / "review"; OUT.mkdir(parents=True, exist_ok=True)
H, PREV, TRIALS = 3, 0.02, 200
ALPHAS = [0.02, 0.05, 0.10]
MODELS = ["mobilenetv3_small", "efficientnet_b0", "resnet50", "vit_small", "convnext_tiny"]
log = open(OUT / "checks.txt", "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")

def clear_threshold(scores, alpha):
    s = np.sort(scores); k = int(np.floor(alpha * (len(s) + 1))) - 1
    return 0.0 if k < 0 else float(s[k])

def evaluate(Pc, yc, Pt, yt, alpha):
    c = (1 - Pt[:, H]) < clear_threshold(1 - Pc[yc != H, H], alpha); d = yt != H
    return c[d].mean(), c[~d].mean(), c[d].sum(), d.sum()

def halves(photo, rng):
    ids = np.unique(photo); rng.shuffle(ids); return np.isin(photo, ids[: len(ids) // 2])

runs = []
for f in sorted(PROBS.glob("*.npz")):
    name, tag, seed = f.stem.split("__"); z = np.load(f)
    runs.append(dict(model=name, tag=tag, seed=int(seed[1:]), **{k: z[k] for k in z.files if k[:2] in ("P_", "y_", "ph")}))
photo = [r for r in runs if r["tag"] == "photo"]; lopo = [r for r in runs if r["tag"] != "photo"]

rows, draws = [], []
for a in ALPHAS:
    for r in photo:
        rng = np.random.default_rng(r["seed"]); P, y, ph = r["P_pool"], r["y_pool"], r["photo_pool"]
        for _ in range(TRIALS):
            m = halves(ph, rng); miss, hc, _, _ = evaluate(P[m], y[m], P[~m], y[~m], a)
            draws.append(dict(alpha=a, model=r["model"], seed=r["seed"], miss=miss, hc=hc))
    for r in lopo:
        miss, hc, k, n = evaluate(r["P_pool"], r["y_pool"], r["P_test"], r["y_test"], a)
        rows.append(dict(alpha=a, model=r["model"], seed=r["seed"], plant=r["tag"][5:], miss=miss, hc=hc, missed=k, faulty=n,
                         images=len(r["y_test"])))
D = pd.DataFrame(draws); L = pd.DataFrame(rows)
D["ns"] = PREV * (1 - D.miss) + (1 - PREV) * (1 - D.hc); L["ns"] = PREV * (1 - L.miss) + (1 - PREV) * (1 - L.hc)

say("=== A. targets of 2%, 5%, 10% (one cut-off; %; mean over classifiers) ===")
sim = D.groupby(["alpha", "model"])[["miss", "ns"]].mean().groupby("alpha").mean() * 100
lp = L.groupby(["alpha", "model", "plant"])[["miss", "ns"]].mean().reset_index()
un = lp.groupby(["alpha", "model"])[["miss", "ns"]].mean().groupby("alpha").mean() * 100
above = lp.assign(a=lp.miss > lp.alpha).groupby(["alpha", "model"]).a.sum().unstack("model")[MODELS]
say(pd.concat({"similar data": sim, "unseen plant": un}, axis=1).round(1).to_string())
say("\nunseen plant, faults skipped by classifier (%)\n",
    (lp.groupby(["alpha", "model"]).miss.mean().unstack("model")[MODELS] * 100).round(1).to_string())
say("\nplants above target (of 8)\n", above.to_string())

say("\n=== B. similar data, spread over single calibrations (alpha 5%) ===")
d5 = D[D.alpha == 0.05]
b = d5.groupby("model").miss.agg(mean="mean", share_above=lambda s: (s > 0.05).mean(), p90=lambda s: s.quantile(0.9),
                                 worst="max").loc[MODELS] * 100
say(b.round(1).to_string()); say("all classifiers:", b.mean().round(1).to_dict())

say("\n=== C. plant sizes ===")
sz = L[L.alpha == 0.05].groupby("plant")[["images", "faulty"]].first()
sz["faulty_share_%"] = (100 * sz.faulty / sz.images).round(0); say(sz.to_string()); say("total", sz[["images", "faulty"]].sum().to_dict())

say("\n=== D. unseen plant at 5%: mean over plants vs all faulty images pooled (%) ===")
l5 = L[L.alpha == 0.05]
macro = l5.groupby(["model", "plant"]).miss.mean().groupby("model").mean() * 100
micro = l5.groupby("model").apply(lambda g: g.missed.sum() / g.faulty.sum()) * 100
say(pd.DataFrame({"mean over plants": macro, "pooled over images": micro}).loc[MODELS].round(1).to_string())
log.close()
