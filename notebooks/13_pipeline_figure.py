"""Pipeline figure for the paper (Fig. 1), following Knzy's layout, wrapped into two rows so it reads at column width.

Row 1 (left to right): drone image -> one image per panel -> three example panels -> classifier
Row 2 (right to left): defect score -> cut-off -> cleared / sent to a person

    .venv/bin/python notebooks/13_pipeline_figure.py   -> paper/figures/fig0_pipeline.png / .pdf
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/raw/PVF-10/PVF_10_110x60/train"           # 60 x 110 crops, no black borders
EX = [("Healthy", D / "10healthy panel/DJI_20230222131409_0599_T_000016.png"),
      ("Hot cell", D / "05hot cell/DJI_20230222131145_0537_T_000006.png"),
      ("Soiling", D / "01bottom dirt/DJI_20230222130345_0306_T_000003.png")]
INK, EDGE, YELLOW, YEDGE = "#1a1a1a", "#3a3a3a", "#fff4c2", "#e0b400"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix"})

W, H = 3.5, 2.12                                   # inches; one IEEE column
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100 * H / W); ax.axis("off")
FS = 7.2


def box(cx, cy, w, h, text, fc="white", ec=EDGE, rounded=0.6, fs=FS, bold=False):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={rounded}",
                                fc=fc, ec=ec, lw=0.8))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.1,
            fontweight="bold" if bold else "normal")


def arrow(p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=0.75, color=EDGE, shrinkA=0, shrinkB=0))


# ---------------- row 1 -------------------------------------------------
R1 = 44.8                                          # vertical centre of row 1
box(9, R1, 15, 9, "Drone\nimage")
arrow((16.5, R1), (20.0, R1))
box(28, R1, 16, 9, "One image\nper panel")
TH_W, TH_H, GAP = 4.8, 7.4, 3.8                    # thumbnail size; the gap leaves room for a caption under each
ys = [R1 + TH_H + GAP, R1, R1 - TH_H - GAP]         # centres of the three thumbnails
TX = 48.0                                          # thumbnail centre x
for (name, path), y in zip(EX, ys):
    arrow((36.0, R1), (TX - TH_W / 2 - 0.5, y))
    a = fig.add_axes([(TX - TH_W / 2) / 100, (y - TH_H / 2) / (100 * H / W), TH_W / 100, TH_H / (100 * H / W)])
    a.imshow(Image.open(path).convert("RGB"), aspect="auto"); a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_color(EDGE); s_.set_linewidth(0.5)
    # the label is a caption of the image, not an input to the classifier
    ax.text(TX, y - TH_H / 2 - 0.6, name, ha="center", va="top", fontsize=6.2, color=INK, style="italic")
    arrow((TX + TH_W / 2 + 0.5, y), (71.0, R1 + (y - R1) * 0.30))
box(81, R1, 19, 9, "Classifier")

# ---------------- row 2 (right to left) ---------------------------------
R2 = 13.5
arrow((81, R1 - 4.6), (81, R2 + 4.6))
box(81, R2, 19, 9, "Defect\nscore s(x)")
arrow((71.3, R2), (66.0, R2))
DX, DW, DH = 56.0, 19.0, 15.0                      # diamond
ax.add_patch(Polygon([(DX - DW / 2, R2), (DX, R2 + DH / 2), (DX + DW / 2, R2), (DX, R2 - DH / 2)],
                     closed=True, fc="white", ec=EDGE, lw=0.8))
ax.text(DX, R2, r"Cut-off $\hat{\lambda}$", ha="center", va="center", fontsize=FS, color=INK, fontweight="bold")
# outcomes
box(13, R2 + 8.8, 22, 7.6, "Cleared", rounded=3.6)
box(13, R2 - 8.8, 22, 7.6, "Sent to a person", rounded=3.6)
arrow((DX - DW / 2 - 0.3, R2 + 0.8), (24.4, R2 + 8.0))
arrow((DX - DW / 2 - 0.3, R2 - 0.8), (24.4, R2 - 8.0))
ax.text(35.5, R2 + 7.6, r"low score, $s(x) < \hat{\lambda}$", ha="center", va="bottom", fontsize=6.3, color=INK, style="italic")
ax.text(35.5, R2 - 7.6, r"high score, $s(x) \geq \hat{\lambda}$", ha="center", va="top", fontsize=6.3, color=INK, style="italic")

for ext in ("png", "pdf"):
    fig.savefig(ROOT / f"paper/figures/fig0_pipeline.{ext}", dpi=300)
print("wrote paper/figures/fig0_pipeline.png")
