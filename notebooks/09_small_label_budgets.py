"""How few labelled images restore the target at a new plant? No training; reads saved probabilities.

    .venv/bin/python notebooks/09_small_label_budgets.py   -> results/review/small_budgets.txt

Budgets below 50 images, sampled two ways: whole photographs (as an inspector works) and single images at random.
"""
import pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent.parent
PROBS = ROOT / "results" / "classifiers" / "probs"; OUT = ROOT / "results" / "review"
H, ALPHA, TRIALS, PREV = 3, 0.05, 200, 0.02
BUDGETS = [20, 25, 30, 40, 50]
def thr(scores):
    s = np.sort(scores); k = int(np.floor(ALPHA * (len(s) + 1))) - 1
    return 0.0 if k < 0 else float(s[k])
rows = []
for f in sorted(PROBS.glob("*lopo*.npz")):
    name, tag, seed = f.stem.split("__"); z = np.load(f); P, y, ph = z["P_test"], z["y_test"], z["photo_test"]
    s = 1 - P[:, H]; d = y != H; ids = np.unique(ph); rng = np.random.default_rng(int(seed[1:]))
    for m in BUDGETS:
        for mode in ("whole photographs", "single images"):
            for _ in range(TRIALS):
                if mode == "single images":
                    cal = np.zeros(len(y), bool); cal[rng.choice(len(y), m, replace=False)] = True
                else:
                    cal = np.zeros(len(y), bool)
                    for p in rng.permutation(ids):
                        cal |= ph == p
                        if cal.sum() >= m: break
                n = (cal & d).sum(); c = s[~cal] < thr(s[cal & d]); dt = d[~cal]
                rows.append(dict(model=name, plant=tag[5:], labels=m, mode=mode, images=cal.sum(), faulty=n,
                                 fnr=c[dt].mean(), tnr=c[~dt].mean(), nothing_cleared=n < 19))
D = pd.DataFrame(rows)
g = D.groupby(["mode", "labels", "plant"]).agg(images=("images", "mean"), faulty=("faulty", "mean"), fnr=("fnr", "mean"),
                                                tnr=("tnr", "mean"), above=("fnr", lambda v: (v > ALPHA).mean()),
                                                nothing=("nothing_cleared", "mean")).reset_index()
t = g.groupby(["mode", "labels"]).agg(images=("images", "mean"), faulty=("faulty", "mean"), fnr=("fnr", "mean"), tnr=("tnr", "mean"),
                                       worst_plant=("fnr", "max"), above=("above", "mean"), nothing=("nothing", "mean"))
t["W"] = PREV * (1 - t.fnr) + (1 - PREV) * (1 - t.tnr)
for c in ["fnr", "tnr", "worst_plant", "above", "nothing", "W"]: t[c] *= 100
out = "mean over the 8 held-out plants (%, alpha 5%). 'nothing' = share of calibrations with fewer than 19 faulty images (no image can be cleared).\n" + t.round(1).to_string()
print(out); (OUT / "small_budgets.txt").write_text(out + "\n")
