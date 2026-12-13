"""Figures and tables for the paper. Reads the result CSVs only; trains nothing.

    .venv/bin/python notebooks/06_paper_figures.py

Writes paper/figures/*.pdf|png and paper/tables/*.tex|md.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

ALPHA = 5.0
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1a1a1a", "#6b6b6b", "#dddddd"
COL = 3.5  # IEEE single-column width, inches

MODELS = ["mobilenetv3_small", "efficientnet_b0", "resnet50", "vit_small", "convnext_tiny"]
MODEL_NAME = {"mobilenetv3_small": "MobileNetV3-S", "efficientnet_b0": "EfficientNet-B0",
              "resnet50": "ResNet-50", "vit_small": "ViT-Small", "convnext_tiny": "ConvNeXt-Tiny"}
PLANT_NAME = {"guangdong-fishery": "Guangdong fishery", "guangdong-rooftop-1": "Guangdong rooftop 1",
              "guangdong-rooftop-2": "Guangdong rooftop 2", "guangdong-rooftop-3": "Guangdong rooftop 3",
              "guangdong-rooftop-4": "Guangdong rooftop 4", "henan-agri-pv": "Henan agri-PV",
              "hubei-agri-pv": "Hubei agri-PV", "qinghai-centralized": "Qinghai centralized"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf")


runs = pd.read_csv(ROOT / "results/classifiers/crc_by_run.csv")
grp = pd.read_csv(ROOT / "results/gaps/grouping_by_run.csv")
bud = pd.read_csv(ROOT / "results/gaps/label_budget_by_run.csv")
wei = pd.read_csv(ROOT / "results/gaps/weighted_by_run.csv")
pct = lambda s: 100 * s

# ---------------------------------------------------------------- Table I
def cell(test, method, col):
    d = runs[(runs.test == test) & (runs.method == method)]
    if test != "similar data":            # mean over seeds and plants
        d = d.groupby(["model", "plant"])[col].mean().reset_index()
    return pct(d.groupby("model")[col].mean())

# one version of every unseen-plant number: calibrated on all calibration photographs (11_table_one_version.py)
unseen = pd.read_csv(ROOT / "results/review/unseen_fullpool_by_run.csv")
per_plant = pct(unseen.groupby(["model", "plant"]).fnr.mean()).unstack("model")[MODELS]
above = (per_plant > ALPHA).sum()

t1 = pd.DataFrame({
    "acc": cell("similar data", "pooled", "acc"),
    "miss": cell("similar data", "pooled", "miss"),
    "soil": cell("similar data", "pooled", "miss::soiling/shading"),
    "ns1": cell("similar data", "pooled", "not_skipped"),
    "nsg": cell("similar data", "per-family", "not_skipped"),
    "acc_u": cell("unseen plant", "pooled", "acc"),
    "miss_u": cell("unseen plant", "pooled", "miss"),
    "above": above,
    "miss_r": cell("unseen plant, recalibrated on site", "pooled", "miss"),
    "ns_r": cell("unseen plant, recalibrated on site", "pooled", "not_skipped"),
}).loc[MODELS]

rows = [f"{MODEL_NAME[m]} & " + " & ".join(
        f"{int(r[c])}/8" if c == "above" else f"{r[c]:.1f}" for c in t1.columns) + r" \\"
        for m, r in t1.iterrows()]
(TAB / "table1_classifiers.tex").write_text(r"""\begin{table*}[t]
\caption{Conformal risk control at $\alpha=5\%$ with five classifiers on PVF-10 (all values in \%).
``Not skipped'' is the share of images left for a person at a 2\% fault rate.}
\label{tab:classifiers}
\centering
\begin{tabular}{l ccccc ccc cc}
\hline
 & \multicolumn{5}{c}{Similar data} & \multicolumn{3}{c}{Unseen plant} & \multicolumn{2}{c}{Unseen plant, recalibrated on site} \\
Classifier & Acc. & Faults skipped & Soiling/shading skipped & Not skipped & Not skipped (per group)
 & Acc. & Faults skipped & Plants $>5\%$ & Faults skipped & Not skipped \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table*}
""")
head = ["Classifier", "Acc. similar", "Faults skipped similar", "Soiling/shading skipped", "Not skipped",
        "Not skipped (per group)", "Acc. unseen", "Faults skipped unseen", "Plants >5%",
        "Faults skipped recal.", "Not skipped recal."]
md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
md += ["| " + MODEL_NAME[m] + " | " + " | ".join(
       f"{int(r[c])}/8" if c == "above" else f"{r[c]:.1f}" for c in t1.columns) + " |" for m, r in t1.iterrows()]
(TAB / "table1_classifiers.md").write_text("\n".join(md) + "\n")
print(t1.round(1).to_string())

# ---------------------------------------------------------------- Table II
g = grp[grp.setting == "similar data"]
def grow(grouping, rule, cols):
    d = g[(g.grouping == grouping) & (g.rule == rule)]
    d = pct(d.groupby("model")[cols + ["miss", "not_skipped"]].mean()).mean()
    return d
G3, G2 = "ours (3 physical groups)", "PVF-10 paper (2 groups)"
c3 = ["miss::soiling/shading", "miss::local hotspot", "miss::circuit fault"]
c2 = ["miss::repairable", "miss::irreparable"]
lines, mdl = [], ["| Grouping | Rule | Faults skipped per group | Overall | Not skipped |", "|---|---|---|---|---|"]
for label, G, cols, names in [("PVF-10 authors' (2 groups)", G2, c2, ["Repairable", "Irreparable"]),
                              ("Physical (3 groups)", G3, c3, ["Soiling/shading", "Local hotspot", "Circuit fault"])]:
    for rule in ["one cut-off", "one cut-off per group"]:
        d = grow(G, rule, cols)
        per = ", ".join(f"{n} {d[c]:.1f}" for n, c in zip(names, cols))
        lines.append(f"{label} & {rule.capitalize()} & {per} & {d['miss']:.1f} & {d['not_skipped']:.1f} \\\\")
        mdl.append(f"| {label} | {rule} | {per} | {d['miss']:.1f} | {d['not_skipped']:.1f} |")
(TAB / "table2_groups.tex").write_text(r"""\begin{table}[t]
\caption{Faults skipped per fault group on similar data at $\alpha=5\%$ (\%, mean over five classifiers).}
\label{tab:groups}
\centering
\begin{tabular}{p{1.5cm} p{1.3cm} p{2.6cm} c c}
\hline
Grouping & Rule & Faults skipped per group & Overall & Not skipped \\
\hline
""" + "\n".join(lines) + r"""
\hline
\end{tabular}
\end{table}
""")
(TAB / "table2_groups.md").write_text("\n".join(mdl) + "\n")
print("\n".join(mdl))

# ---------------------------------------------------------------- Fig. 1: per plant
order = per_plant.mean(axis=1).sort_values().index
fig, ax = plt.subplots(figsize=(COL, 1.45))
y = range(len(order))
means = per_plant.loc[order].mean(axis=1)
ax.barh(y, means, height=0.55, color=BLUE, zorder=2, label="Mean of five classifiers")
for i, p in enumerate(order):
    ax.scatter(per_plant.loc[p], [i] * len(MODELS), s=9, color=INK, zorder=3, linewidths=0,
               label="Individual classifier" if i == 0 else None)
ax.axvline(ALPHA, color=INK, lw=0.9, ls="--", zorder=4)
ax.text(ALPHA + 0.8, len(order) - 0.45, "5% target", fontsize=7, va="bottom", ha="left")
# faulty images per plant, from results/review/checks.txt (07_review_checks.py)
FAULTY = {"guangdong-fishery": 449, "guangdong-rooftop-1": 379, "guangdong-rooftop-2": 622, "guangdong-rooftop-3": 527,
          "guangdong-rooftop-4": 372, "henan-agri-pv": 107, "hubei-agri-pv": 271, "qinghai-centralized": 1330}
ax.set_yticks(list(y), [f"{PLANT_NAME[p]} ({FAULTY[p]:,})" for p in order])
ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.set_xlabel("Faults cleared at the held-out plant (FNR, %)")
ax.set_xlim(0, 60)
ax.set_ylim(-0.6, len(order) - 0.1)
ax.xaxis.grid(True, color=GRID, lw=0.5, zorder=0)
ax.legend(loc="lower right", frameon=False, handletextpad=0.4, borderaxespad=0.2)
save(fig, "fig1_unseen_plants")
print(per_plant.loc[order].round(1).assign(mean=means.round(1)).to_string())

# ---------------------------------------------------------------- Fig. 2: label budget
# Not every plant has enough images for every budget, so a curve over "all available plants"
# changes its plant mix along the x-axis. The figure keeps one fixed set of plants: those that
# have every budget up to MAX_BUDGET.
MAX_BUDGET = 200
b = bud.groupby(["labels", "model", "plant"])[["miss", "not_skipped", "faulty_labels"]].mean().reset_index()
print("\nlabel budget, all available plants (plant mix changes!)\n",
      pct(b.groupby("labels")[["miss", "not_skipped"]].mean()).round(1)
      .assign(plants=b.groupby("labels").plant.nunique()).to_string())
bb = b[b.labels <= MAX_BUDGET]
full = bb.groupby("plant").labels.nunique()
fixed = sorted(full[full == bb.labels.nunique()].index)
bm = pct(bb[bb.plant.isin(fixed)].groupby("labels")[["miss", "not_skipped"]].mean())
fl = bb[bb.plant.isin(fixed)].groupby("labels").faulty_labels.mean()
w = wei.groupby(["rule", "model", "plant"])[["miss", "not_skipped"]].mean().reset_index()
wm = pct(w[w.plant.isin(fixed)].groupby("rule")[["miss", "not_skipped"]].mean()).loc["weighted, label-free"]
print(f"label budget, fixed set of {len(fixed)} plants: {fixed}\n", bm.round(1).assign(faulty=fl.round(0)).to_string())
print("label-free weighted, same plants:", wm.round(1).to_dict())
for mb in (400,):
    b4 = b[b.labels <= mb]; f4 = b4.groupby("plant").labels.nunique(); f4 = f4[f4 == b4.labels.nunique()].index
    print(f"fixed set with every budget to {mb}: {sorted(f4)}\n",
          pct(b4[b4.plant.isin(f4)].groupby("labels")[["miss", "not_skipped"]].mean()).round(1).to_string())
bm.round(2).assign(faulty_labels=fl.round(1)).to_csv(TAB / "fig2_label_budget_values.csv")

xs = [float(v) for v in bm.index]          # true label counts: the axis is linear
# One method only (on-site recalibration). The weighted cut-off uses no labels, so it does not belong on this axis;
# its numbers are given in the text.
fig, axes = plt.subplots(1, 2, figsize=(COL, 1.45))
for ax, col, ylab in [(axes[0], "miss", "Faulty panels cleared (%)"), (axes[1], "not_skipped", "Images a person reviews (%)")]:
    ax.plot(xs, bm[col], color=BLUE, lw=1.4, marker="o", ms=4, zorder=3)
    ax.set_ylabel(ylab, fontsize=7.5)
    ax.set_xlabel("Images labelled at new plant", fontsize=7.5)
    ax.set_xticks(xs, [str(v) for v in bm.index]); ax.set_xlim(-12, 212)
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_ylim(0, 40 if col == "not_skipped" else 24)
axes[0].axhline(ALPHA, color=INK, lw=0.9, ls="--", zorder=2)
axes[0].text(xs[-1], ALPHA + 0.9, "5% target", fontsize=7, ha="right")
fig.subplots_adjust(wspace=0.48)
save(fig, "fig2_label_budget")

# ---------------------------------------------------------------- Fig. 3: accuracy vs workload
fig, ax = plt.subplots(figsize=(COL, 2.2))
ax.scatter(t1.acc, t1.nsg, s=26, marker="s", color=ORANGE, zorder=3, label="One cut-off per group")
ax.scatter(t1.acc, t1.ns1, s=26, marker="o", color=BLUE, zorder=3, label="One cut-off")
off = {"mobilenetv3_small": (-6, -3, "right"), "resnet50": (4, 5, "left"), "vit_small": (0, -10, "center"),
       "efficientnet_b0": (0, 6, "center"), "convnext_tiny": (0, 6, "center")}
for m, r in t1.iterrows():
    dx, dy, ha = off[m]
    ax.annotate(MODEL_NAME[m], (r.acc, r.nsg), xytext=(dx, dy), textcoords="offset points",
                ha=ha, fontsize=6.5, color=INK)
ax.set_xlabel("Classifier accuracy, 10 classes (%)")
ax.set_ylabel("Images left for review (%)")
ax.set_xlim(88.8, 92.5)
ax.set_ylim(0, 23)
ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
ax.legend(loc="center right", frameon=False, handletextpad=0.3, borderaxespad=0.2, bbox_to_anchor=(1.0, 0.45))
save(fig, "fig3_accuracy_workload")
