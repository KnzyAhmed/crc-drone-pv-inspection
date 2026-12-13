"""Second dataset pair: does it matter that some Schaefer fault classes have no counterpart in InfraredSolarModules?

    .venv/bin/python notebooks/12_second_dataset_unmatched.py   -> results/review/second_dataset_unmatched.txt

Reads the saved probabilities of 02_second_dataset.py (three seeds). The cut-off is set on all faulty images of the
InfraredSolarModules calibration pool; the Schaefer array is then evaluated with all 840 faulty images and again
without the 36 short-circuit images (classes "Short Circuit" and "Short-Circuit Substring").
"""
import pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent.parent
D = ROOT / "results" / "second_dataset"; OUT = ROOT / "results" / "review"
def thr(scores, alpha):
    s = np.sort(scores); k = int(np.floor(alpha * (len(s) + 1))) - 1
    return 0.0 if k < 0 else float(s[k])
rows = []
for seed in (0, 1, 2):
    ism = pd.read_csv(D / f"seed{seed}_ism_pool.csv"); sch = pd.read_csv(D / f"seed{seed}_schaefer.csv")
    cal = 1 - ism.loc[ism.label != "No-Anomaly", "p_No-Anomaly"].to_numpy()
    s = 1 - sch["p_No-Anomaly"].to_numpy(); faulty = (sch.label != "Normal").to_numpy()
    short = sch.label.str.contains("Short").to_numpy()
    for a in (0.02, 0.05, 0.10):
        c = s < thr(cal, a)
        rows.append(dict(seed=seed, alpha=a, fnr_all=c[faulty].mean(), fnr_without=c[faulty & ~short].mean(), tnr=c[~faulty].mean(),
                         n_faulty=faulty.sum(), n_short=(faulty & short).sum()))
R = pd.DataFrame(rows)
T = (100 * R.groupby("alpha")[["fnr_all", "fnr_without", "tnr"]].mean()).round(1)
out = (f"Schaefer array: {int(R.n_faulty.iloc[0])} faulty images, of which {int(R.n_short.iloc[0])} short-circuit (no counterpart in training)\n"
       "FNR with all faulty images, FNR without the short-circuit images, TNR (%, mean of three seeds)\n" + T.to_string()
       + "\n\nclasses in the Schaefer set: " + str(pd.read_csv(D / "seed0_schaefer.csv").label.value_counts().to_dict()) + "\n")
print(out); (OUT / "second_dataset_unmatched.txt").write_text(out)
