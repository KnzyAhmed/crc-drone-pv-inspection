"""Builds 01_pvf10_crc.ipynb from the cells below. Edit here, then run:
    python notebooks/build_notebook.py
"""
import json, pathlib

CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

md(r"""
# Guaranteed-miss-rate review of drone thermal inspection images (PVF-10)

**Question.** A drone inspection produces thousands of thermal crops of solar panels. Which ones can be
auto-cleared without a human look, while *guaranteeing* that at most a fraction $\alpha$ of real
defects are auto-cleared? Does that guarantee hold for every fault type, and does it survive
unseen plants?

**Pipeline.**
1. Index PVF-10, handling its traps (class numbers differ between train and test folders; the official
   split shares drone photos between train and test; a few images are stored twice).
2. Three splits: the **official** one, one **grouped by drone photo**, and a **plant shift** (key `season`:
   train and calibrate on the Feb–May 2023 flights = 4 Guangdong rooftop plants, the Guangdong fishery
   plant and the Henan plant; test on the Nov 2023 flights = two unseen plants in Hubei and Qinghai, a
   different PV type mix and a different camera, DJI M30T instead of H20T).
3. For each of several seeds, fine-tune an EfficientNet-B0 per split and save every image's class
   probabilities. Training resumes from saved scores if interrupted.
4. Route each image to **auto-clear / human review / auto-flag** with two calibration methods:
   - **Pooled**: one defect score $s = 1 - p(\text{healthy})$ and one threshold $t$ such that the
     expected share of *all* defects with $s < t$ is $\le \alpha$.
   - **Per-type (Mondrian)**: for each fault type $k$, a score $s_k = p_k / (p_k + p_\text{healthy})$ and
     a threshold $t_k$ calibrated on type-$k$ defects only. An image is auto-cleared only if
     $s_k < t_k$ for *every* $k$, so each fault type's expected miss rate is $\le \alpha$.
   - **Per-family**: the same rule over three fault families grouped by physical mechanism
     (soiling/shading, local hotspot, circuit fault), so each family has enough calibration examples.
     The grouping was chosen after the per-type results; treat it as physically motivated, not pre-registered.
   - **Macro Mondrian** (Combes, Coeurjolly & Dervillé, arXiv:2610.35035): one threshold, but each
     calibration defect counts with weight $(1/G)/p_g$ ($p_g$ = its group's share of training defects),
     so rare groups count more. Guarantees the *average over groups* of the group miss rates is
     $\le \alpha$ (not every group). Run over families (`macro-family`) and over types (`macro-type`).
   - Both auto-flag when $s \ge u$, with $u$ set so at most $\beta$ of healthy panels are flagged.
5. Measure realised miss rate (overall and per fault type) and human workload, averaged over random
   calibration/test re-splits and then over seeds.

**About the guarantee.** With the 0/1 loss "this defect was auto-cleared", Conformal Risk Control
(Angelopoulos et al., ICLR 2024) reduces to split conformal calibration on the defect images:
$t$ is the largest score with $(\#\{\text{cal defects with } s<t\}+1)/(n+1) \le \alpha$. The per-type
version is the class-conditional (Mondrian) variant of the same rule. The guarantee is on average over
calibration draws and assumes calibration and test images are exchangeable; the plant-shift (`season`) split tests that.
A per-type guarantee at level $\alpha$ needs at least $1/\alpha - 1$ calibration examples of that type
(99 for $\alpha = 0.01$); with fewer, the method auto-clears nothing.

Set `SMOKE = True` for a quick pipeline test. The full run is about 18 minutes per seed on an Apple M1
Pro and less on a Colab T4.
""")

code(r"""
# ---- configuration ----
SMOKE = False            # True: tiny subset, 1 epoch, 2 seeds, few trials (pipeline test only)
SEEDS = [0, 1, 2, 3, 4]  # each seed re-draws the grouped splits and re-trains the models
IMG_VARIANT = "PVF_10_112x112"   # the 112x112 padded crops shipped with PVF-10
RES = 224                # model input size (upsampled from 112)
EPOCHS = 8
BATCH = 64
LR = 3e-4
ALPHAS = [0.01, 0.02, 0.05, 0.10]   # target miss rates
BETA = 0.05              # allowed false-alarm rate in the auto-flag bucket
N_TRIALS = 200           # random calibration/test re-splits per seed and split
PREVALENCES = [0.02, 0.05]          # realistic defect rates for the workload estimate
SHIFT_TEST_PREFIX = "202311"        # season-shift split: these dates are the unseen test season
LOPO_SEEDS = [0, 1, 2]   # seeds that also run leave-one-plant-out (8 extra models per seed)
RUN_NAME = "seeds"       # results/<RUN_NAME>/

if SMOKE:
    SEEDS, LOPO_SEEDS, EPOCHS, N_TRIALS, RES, RUN_NAME = [0, 1], [0], 1, 20, 112, "smoke"
""")

md("## 1. Environment and data")

code(r"""
import os, sys, re, json, hashlib, zipfile, pathlib, subprocess, urllib.request, time
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "pyproj"], check=True)

import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from PIL import Image
import matplotlib.pyplot as plt

PROJECT = pathlib.Path("/content/drone-inspection-crc") if IN_COLAB else pathlib.Path.cwd()
if PROJECT.name == "notebooks":
    PROJECT = PROJECT.parent
RAW = PROJECT / "data" / "raw"
RESULTS = PROJECT / "results" / RUN_NAME
RESULTS.mkdir(parents=True, exist_ok=True)

DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available() else "cpu")
print("project:", PROJECT, "| device:", DEVICE, "| torch", torch.__version__, "| timm", timm.__version__)
""")

code(r"""
# Download PVF-10 from the authors' GitHub (Git LFS) if it is not already here, and verify it.
ZIP_URL = "https://media.githubusercontent.com/media/wangbobby1026/PVF-Dataset/master/PVF-10.zip"
ZIP_SHA256 = "5bbedd95fd99b98198fcea84017c9243af8d4e8aeef307a3bd77200919195189"
DATA = RAW / "PVF-10" / IMG_VARIANT

if not DATA.exists():
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / "PVF-10.zip"
    if not zpath.exists():
        print("downloading PVF-10 (165 MB)...")
        urllib.request.urlretrieve(ZIP_URL, zpath)
    h = hashlib.sha256(zpath.read_bytes()).hexdigest()
    assert h == ZIP_SHA256, f"checksum mismatch: {h}"
    with zipfile.ZipFile(zpath) as z:
        assert not any(n.startswith("/") or ".." in n.split("/") for n in z.namelist())
        z.extractall(RAW)
print("data:", DATA, DATA.exists())
""")

md(r"""
## 2. Index the dataset

File names look like `DJI_20231114142957_0509_T_000018.png`: capture date and time, the drone's photo
number, `T` for thermal, then the panel's index within that photo. Everything before the last `_`
identifies one drone photo; several panels are cropped from each.

**Trap 1.** The class folders are numbered differently in `train/` and `test/` (only `10healthy panel`
matches). Labels here come from the folder name with its two-digit prefix removed.

**Trap 2.** The three image-size copies in PVF-10 do not share one train/test assignment: the 112x112
copy puts 994 images on the other side compared with the original and 110x60 copies (labels agree).
The `official` split below is the 112x112 copy's.
""")

code(r"""
FNAME = re.compile(r"^(DJI_(\d{8})(\d{6})_(\d{4})_T)_(\d+)\.\w+$")
rows = []
for split in ["train", "test"]:
    for cdir in sorted((DATA / split).iterdir()):
        if not cdir.is_dir():
            continue
        label = cdir.name[2:].strip().lower()          # drop the inconsistent 2-digit prefix
        for f in sorted(cdir.iterdir()):
            if f.name.startswith("."):                  # .DS_Store etc.
                continue
            m = FNAME.match(f.name)
            assert m, f"unexpected file name {f}"
            rows.append(dict(path=str(f), official=split, label=label,
                             photo=m.group(1), date=m.group(2), panel=int(m.group(5)),
                             md5=hashlib.md5(f.read_bytes()).hexdigest()))
df = pd.DataFrame(rows)
CLASSES = sorted(df.label.unique())
HEALTHY = "healthy panel"
assert HEALTHY in CLASSES and len(CLASSES) == 10, CLASSES
HEALTHY_IDX = CLASSES.index(HEALTHY)
FAULTS = [c for c in CLASSES if c != HEALTHY]
df["y"] = df.label.map({c: i for i, c in enumerate(CLASSES)})
df["defect"] = (df.label != HEALTHY).astype(int)

print(f"{len(df)} images, {df.photo.nunique()} drone photos, {df.date.nunique()} capture dates")
display(pd.crosstab(df.label, df.official, margins=True))
""")

md(r"""
### Which plant is each image from?
PVF-10 does not ship plant labels, but the original-size crops (`PVF_10_Ori/*.tif`) are GeoTIFFs: each
stores its map position (CGCS2000 / 3-degree Gauss-Kruger, central meridian 114°E). Converted to
latitude/longitude, the 5,579 crops fall into exactly **8 sites** at least 4 km apart, each under 1.3 km
across, matching the paper's 8 plants (its Table I). Provinces come from the coordinates; the four
Guangdong rooftop plants cannot be told apart by name, so they are numbered by flight date. Sensor and
plant type are from Table I.
""")

code(r"""
from pyproj import Transformer
PLANTS = {   # site centre (lat, lon) found in the data -> (province, PV type, sensor) from Table I
    "Guangdong rooftop 1 (02-22)": ((23.361, 113.126), "Guangdong", "rooftop", "H20T"),
    "Guangdong rooftop 2 (02-23)": ((23.381, 113.091), "Guangdong", "rooftop", "H20T"),
    "Guangdong rooftop 3 (02-27)": ((23.341, 113.200), "Guangdong", "rooftop", "H20T"),
    "Guangdong rooftop 4 (02-28)": ((23.225, 113.562), "Guangdong", "rooftop", "H20T"),
    "Guangdong fishery (Wencun)":  ((21.787, 112.519), "Guangdong", "fishery", "H20T"),
    "Henan agri-PV (Taiqian)":     ((35.947, 115.752), "Henan", "agricultural", "H20T"),
    "Hubei agri-PV (Huanggang)":   ((30.612, 115.048), "Hubei", "agricultural", "M30T"),
    "Qinghai centralized (Hongqi)": ((36.040, 100.275), "Qinghai", "centralized", "M30T"),
}
ORI = RAW / "PVF-10" / "PVF_10_Ori"
xy = {}
for f in ORI.rglob("*.tif"):
    t = Image.open(f).tag_v2
    assert "CM 114E" in t[34737], f
    xy[f.stem] = (t[33922][3], t[33922][4])
to_ll = Transformer.from_proj("+proj=tmerc +lat_0=0 +lon_0=114 +k=1 +x_0=500000 +y_0=0 +ellps=GRS80 +units=m",
                              "EPSG:4326", always_xy=True)
stems = df.path.map(lambda p: pathlib.Path(p).stem)
lon, lat = to_ll.transform(*np.array([xy[s] for s in stems]).T)
names = list(PLANTS); C = np.radians([PLANTS[n][0] for n in names])
la, lo = np.radians(lat)[:, None], np.radians(lon)[:, None]
km = 2 * 6371 * np.arcsin(np.sqrt(np.sin((la - C[:, 0]) / 2) ** 2 + np.cos(la) * np.cos(C[:, 0]) * np.sin((lo - C[:, 1]) / 2) ** 2))
assert km.min(1).max() < 3, "an image is more than 3 km from every known site"
df["plant"] = [names[i] for i in km.argmin(1)]
df["sensor"] = df.plant.map(lambda n: PLANTS[n][3])
assert df.groupby("date").plant.nunique().max() == 1      # every flight date is one plant
display(df.groupby("plant", sort=False).agg(images=("path", "size"), dates=("date", lambda s: ", ".join(sorted(set(s)))),
                                            defect_share=("defect", "mean")).round(3))
display(pd.crosstab(df.plant, df.label))
""")

md(r"""
**Trap 3.** The official test set shares drone photos with the training set, and a few images are stored
twice under different panel numbers. Counted here; duplicates are dropped before any grouped split.
""")

code(r"""
tr_photos = set(df[df.official == "train"].photo)
te = df[df.official == "test"]
shared = te.photo.isin(tr_photos)
print(f"official test images whose drone photo also has crops in train: {shared.sum()} / {len(te)}"
      f" ({shared.mean():.1%})")

dup = df[df.duplicated("md5", keep=False)].sort_values("md5")
print(f"byte-identical images: {len(dup)} files in {dup.md5.nunique()} groups; "
      f"groups spanning train and test: {(dup.groupby('md5').official.nunique() > 1).sum()}; "
      f"groups with conflicting labels: {(dup.groupby('md5').label.nunique() > 1).sum()}")

dfu = df.drop_duplicates("md5", keep="first").reset_index(drop=True)   # used by grouped splits
print("plants in the season split: train/calibrate =", sorted(dfu[~dfu.date.str.startswith(SHIFT_TEST_PREFIX)].plant.unique()),
      "| test =", sorted(dfu[dfu.date.str.startswith(SHIFT_TEST_PREFIX)].plant.unique()))
print("after de-duplication:", len(dfu), "images")
display(dfu.groupby("date").agg(images=("path", "size"), photos=("photo", "nunique"),
                                defect_share=("defect", "mean")).T)
""")

md("## 3. Splits")

code(r"""
def group_split(frame, frac, rng, key="photo"):
    # Split rows of `frame` so that no `key` group is on both sides; ~frac of groups go to side A.
    g = np.array(sorted(frame[key].unique()), dtype=object)
    rng.shuffle(g)
    a = set(g[: int(round(frac * len(g)))])
    m = frame[key].isin(a).to_numpy()
    return frame[m], frame[~m]

def make_splits(seed):
    rng = np.random.default_rng(seed)
    S = {}
    # (a) official: train on official train; calibration + test pool = official test (leaky)
    S["official"] = dict(train=df[df.official == "train"], pool=df[df.official == "test"], test=None)
    # (b) grouped by drone photo: 60% of photos train, 40% pool
    tr, pool = group_split(dfu, 0.6, rng)
    S["photo"] = dict(train=tr, pool=pool, test=None)
    # (c) plant shift (key 'season'): Feb-May 2023 flights (6 plants) train (70%) and calibrate (30%);
    #     test on the Nov 2023 flights = the Hubei and Qinghai plants, never seen in training
    spring = dfu[~dfu.date.str.startswith(SHIFT_TEST_PREFIX)]
    autumn = dfu[dfu.date.str.startswith(SHIFT_TEST_PREFIX)]
    tr, cal = group_split(spring, 0.7, rng)
    S["season"] = dict(train=tr, pool=cal, test=autumn)
    # (d) leave-one-plant-out: train (70%) and calibrate (30%) on 7 plants, test on the eighth
    if seed in LOPO_SEEDS:
        rng2 = np.random.default_rng(1000 + seed)       # separate stream: (a)-(c) stay unchanged
        for plant in PLANTS:
            rest = dfu[dfu.plant != plant]
            tr, cal = group_split(rest, 0.7, rng2)
            S[LOPO_KEY[plant]] = dict(train=tr, pool=cal, test=dfu[dfu.plant == plant])
    return S

LOPO_KEY = {pl: "lopo-" + re.sub(r"[^a-z0-9]+", "-", pl.lower()).strip("-") for pl in PLANTS}

for name, s in make_splits(SEEDS[0]).items():
    parts = {k: v for k, v in s.items() if v is not None}
    print(name, {k: (len(v), int(v.defect.sum())) for k, v in parts.items()}, "(images, defects)")
    for k, v in parts.items():
        print(f"   {k:5s} per-type counts:", v[v.defect == 1].label.value_counts().reindex(FAULTS).fillna(0).astype(int).tolist())
print("fault order:", FAULTS)
""")

md("## 4. Model and training (per seed, resumable)")

code(r"""
_cache = {}
def load_images(paths):
    # uint8 tensor N x 3 x 112 x 112, cached by path
    out = []
    for p in paths:
        if p not in _cache:
            im = Image.open(p).convert("RGB").resize((112, 112))
            _cache[p] = torch.from_numpy(np.array(im)).permute(2, 0, 1)
        out.append(_cache[p])
    return torch.stack(out)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def prep(xb, train):
    x = xb.float().div(255)
    if train:
        if torch.rand(1) < 0.5: x = x.flip(3)
        if torch.rand(1) < 0.5: x = x.flip(2)
    x = F.interpolate(x, size=RES, mode="bilinear", align_corners=False)
    return ((x - MEAN) / STD).to(DEVICE)

def train_model(train_df, seed):
    torch.manual_seed(seed)
    X = load_images(train_df.path.tolist()); Y = torch.tensor(train_df.y.to_numpy())
    counts = np.bincount(train_df.y, minlength=len(CLASSES)).astype(float)
    w = 1 / np.sqrt(np.maximum(counts, 1)); w = w / w.mean()           # sqrt-inverse-frequency weights
    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=len(CLASSES)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * int(np.ceil(len(X) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE))
    g = torch.Generator().manual_seed(seed)
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(len(X), generator=g); tot = 0.0; t0 = time.time()
        for i in range(0, len(X), BATCH):
            idx = perm[i:i + BATCH]
            loss = lossf(model(prep(X[idx], True)), Y[idx].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        print(f"    epoch {ep + 1}/{EPOCHS}  loss {tot / len(X):.3f}  ({time.time() - t0:.0f}s)")
    return model

@torch.no_grad()
def predict(model, frame):
    model.eval(); X = load_images(frame.path.tolist()); P = []
    for i in range(0, len(X), 256):
        P.append(model(prep(X[i:i + 256], False)).float().softmax(1).cpu())
    return torch.cat(P).numpy()

def score_path(seed, name, part):
    return RESULTS / f"seed{seed}" / f"scores_{name}_{part}.csv"
""")

code(r"""
for seed in SEEDS:
    (RESULTS / f"seed{seed}").mkdir(exist_ok=True)
    splits = make_splits(seed)
    for name, s in splits.items():
        parts = [p for p in ["pool", "test"] if s[p] is not None]
        if all(score_path(seed, name, p).exists() for p in parts):
            print(f"seed {seed} / {name}: scores exist, skipping"); continue
        train_df = s["train"].sample(min(600, len(s["train"])), random_state=seed) if SMOKE else s["train"]
        print(f"seed {seed} / {name}: training on {len(train_df)} images")
        model = train_model(train_df, seed)
        for p in parts:
            fr = s[p].drop(columns=["md5"]).copy()
            P = predict(model, fr)
            for j, c in enumerate(CLASSES): fr[f"p_{c}"] = P[:, j]
            fr.to_csv(score_path(seed, name, p), index=False)
        del model
        if DEVICE == "cuda": torch.cuda.empty_cache()
""")

md("## 5. Load scores; plain accuracy")

code(r"""
PCOLS = [f"p_{c}" for c in CLASSES]
def load(seed, name):
    out = {}
    for p in ["pool", "test"]:
        f = score_path(seed, name, p)
        if f.exists():
            fr = pd.read_csv(f, dtype={"date": str})
            P = fr[PCOLS].to_numpy()
            out[p] = dict(frame=fr, P=P, y=fr.y.to_numpy(), defect=fr.defect.to_numpy() == 1,
                          photo=pd.factorize(fr.photo)[0])
    return out

SC = {(seed, name): load(seed, name) for seed in SEEDS for name in make_splits(seed)}

def eval_part(d):
    return d["test"] if "test" in d else d["pool"]

acc = []
for (seed, name), d in SC.items():
    e = eval_part(d); pred = e["P"].argmax(1)
    acc.append(dict(seed=seed, split=name, accuracy_10class=(pred == e["y"]).mean(),
                    accuracy_defect_vs_healthy=((pred != HEALTHY_IDX) == e["defect"]).mean(),
                    argmax_miss_rate=((pred == HEALTHY_IDX) & e["defect"]).sum() / e["defect"].sum()))
acc = pd.DataFrame(acc); acc.to_csv(RESULTS / "accuracy_by_seed.csv", index=False)
acc_s = acc.groupby("split", sort=False).agg(["mean", "std"]).drop(columns="seed")
acc_s.to_csv(RESULTS / "accuracy_summary.csv"); display(acc_s.round(4))
""")

md("## 6. Calibration: pooled vs per-type (Mondrian)")

code(r"""
def clear_threshold(scores, alpha):
    # Largest t with (#{s < t} + 1) / (n + 1) <= alpha.  Auto-clear when score < t.
    # Returns 0.0 (clear nothing; scores are >= 0) when n is too small for alpha.
    s = np.sort(scores); n = len(s)
    k = int(np.floor(alpha * (n + 1))) - 1
    return 0.0 if k < 0 else float(s[k])

def flag_threshold(healthy_scores, beta):
    # Smallest u with (#{s >= u} + 1) / (m + 1) <= beta over healthy calibration scores.
    s = np.sort(healthy_scores)[::-1]; m = len(s)
    k = int(np.floor(beta * (m + 1))) - 1
    return np.inf if k < 0 else float(np.nextafter(s[k], np.inf))

FAULT_IDX = [CLASSES.index(c) for c in FAULTS]
# Fault families, grouped by physical mechanism (chosen by us, not taken from the PVF-10 paper):
FAMILIES = {
    "soiling/shading": ["bottom dirt", "debris cover", "shadow"],                       # external, removable
    "local hotspot": ["hot cell", "junction box heat", "break"],                         # one cell / box / crack
    "circuit fault": ["short circuit panel", "string short circuit", "substring open circuit"],  # bypass / string level
}
assert sorted(sum(FAMILIES.values(), [])) == sorted(FAULTS)
GROUPINGS = {"per-type": {f: [f] for f in FAULTS}, "per-family": FAMILIES}
METHODS = ["pooled", "macro-family", "macro-type", "per-family", "per-type"]

def pooled_score(P):  return 1 - P[:, HEALTHY_IDX]
def group_scores(P, groups):   # N x G: p_G / (p_G + p_healthy), p_G = summed probability of the group's types
    ph = P[:, HEALTHY_IDX]
    cols = [P[:, [CLASSES.index(c) for c in members]].sum(1) for members in groups.values()]
    pg = np.stack(cols, 1)
    return pg / (pg + ph[:, None] + 1e-12)

def macro_clear_threshold(scores, groups_of, train_freq, alpha):
    # Macro Mondrian CRC (Combes, Coeurjolly & Derville 2026, Prop. 2) with the miss loss and uniform
    # group weights w = 1/G.  Each calibration defect i in group g gets weight w / p_g (p_g = share of
    # group g among TRAINING defects); B = max_g w / p_g.  Largest t with
    #   (sum of weights of cal defects with s < t + B) / (n + 1) <= alpha.
    # Guarantee: the average over groups of each group's expected miss rate is <= alpha.
    G = len(train_freq); B = max(1 / G / p for p in train_freq.values())
    order = np.argsort(scores, kind="stable"); s = scores[order]
    wts = np.array([1 / G / train_freq[g] for g in np.asarray(groups_of)[order]])
    n = len(s); cum = np.concatenate([[0.0], np.cumsum(wts)])     # cum[k] = weight of the k lowest
    ok = np.nonzero((cum + B) / (n + 1) <= alpha)[0]
    if len(ok) == 0: return 0.0                                     # cannot certify anything: clear nothing
    k = ok.max()
    return float(np.nextafter(s[-1], np.inf)) if k == n else float(s[k])   # exactly k cal defects below t

def group_of_label(y_idx, groups):
    lookup = {CLASSES.index(c): g for g, members in groups.items() for c in members}
    return np.array([lookup[i] for i in y_idx])

def calibrate(cal, alpha, method, train_freq=None):
    s = pooled_score(cal["P"]); d = cal["defect"]
    u = flag_threshold(s[~d], BETA)
    if method == "pooled":
        return dict(t=clear_threshold(s[d], alpha), u=u)
    if method.startswith("macro-"):
        groups = GROUPINGS["per-" + method.split("-")[1]]
        return dict(t=macro_clear_threshold(s[d], group_of_label(cal["y"][d], groups), train_freq[method], alpha), u=u)
    groups = GROUPINGS[method]
    S = group_scores(cal["P"], groups)
    tk = np.array([clear_threshold(S[np.isin(cal["y"], [CLASSES.index(c) for c in members]), j], alpha)
                   for j, members in enumerate(groups.values())])
    return dict(tk=tk, u=u, method=method)

def route(part, th):
    s = pooled_score(part["P"])
    if "t" in th:
        clear = s < th["t"]
    else:
        clear = (group_scores(part["P"], GROUPINGS[th["method"]]) < th["tk"]).all(1)
    flag = ~clear & (s >= th["u"])
    return np.where(clear, 0, np.where(flag, 2, 1))          # 0 clear, 1 review, 2 flag

def trial_metrics(part, r):
    d = part["defect"]; y = part["y"]
    m = dict(miss=(r[d] == 0).mean(), healthy_clear=(r[~d] == 0).mean(),
             healthy_false_flag=(r[~d] == 2).mean(), review_share=(r == 1).mean())
    rv_d, rv_h = (r[d] == 1).mean(), (r[~d] == 1).mean()
    for pi in PREVALENCES:
        m[f"review@{pi:.0%}"] = pi * rv_d + (1 - pi) * rv_h
    for j, ci in enumerate(FAULT_IDX):          # per-type misses as (count, n) so they can be pooled
        sel = y == ci
        m[f"miss_n::{FAULTS[j]}"] = int((r[sel] == 0).sum()); m[f"n::{FAULTS[j]}"] = int(sel.sum())
    return m

def subset(part, mask):
    return dict(P=part["P"][mask], y=part["y"][mask], defect=part["defect"][mask], photo=part["photo"][mask])

def photo_half(part, rng):
    ids = np.unique(part["photo"]); rng.shuffle(ids)
    m = np.isin(part["photo"], ids[: len(ids) // 2])
    return subset(part, m), subset(part, ~m)
""")

md(r"""
**Trials.** For `official` and `photo`, each trial splits the pool 50/50 by drone photo into calibration
and test. For `season` (the plant shift), calibration is a random half (by photo) of the Feb–May calibration set
and the test set is all of Nov 2023 (the two unseen plants); the **oracle** row calibrates on half of
the new plants' images instead (on-site calibration). Every trial evaluates all methods on the same
calibration/test draw.
""")

code(r"""
records = []
t0 = time.time()
def train_group_freq(seed, name):
    # share of each family / type among the TRAINING defects of this split (the p_g of Macro Mondrian)
    tr = make_splits(seed)[name]["train"]; tr = tr[tr.defect == 1]
    out = {}
    for method in ["macro-family", "macro-type"]:
        groups = GROUPINGS["per-" + method.split("-")[1]]
        g = group_of_label(tr.y.to_numpy(), groups)
        out[method] = {k: max((g == k).mean(), 1 / (len(g) + 1)) for k in groups}   # floor avoids 1/0
    return out

for (seed, name), d in SC.items():
    freq = train_group_freq(seed, name)
    rows_ = [(name, False)] + ([(name, True)] if "test" in d else [])
    for _, oracle in rows_:
        label = name + (" (oracle cal)" if oracle else "")
        for a in ALPHAS:
            rng = np.random.default_rng(10_000 * seed + int(a * 1e4) + (7 if oracle else 0))
            for trial in range(N_TRIALS):
                if "test" not in d:
                    cal, tst = photo_half(d["pool"], rng)
                elif oracle:
                    cal, tst = photo_half(d["test"], rng)
                else:
                    cal, _ = photo_half(d["pool"], rng); tst = d["test"]
                for method in METHODS:
                    th = calibrate(cal, a, method, freq)
                    m = trial_metrics(tst, route(tst, th))
                    m.update(seed=seed, split=label, alpha=a, method=method, trial=trial)
                    records.append(m)
T = pd.DataFrame(records)
print(f"{len(T)} trial rows in {time.time() - t0:.0f}s")
""")

code(r"""
# Per-seed means over trials, then mean and std over seeds.
TYPE_COLS = [c for c in T.columns if c.startswith("miss_n::")]
def per_seed(g):
    out = g[["miss", "healthy_clear", "healthy_false_flag", "review_share"] +
            [f"review@{pi:.0%}" for pi in PREVALENCES]].mean()
    out["trials_over_alpha"] = (g.miss > g.name[2]).mean()        # g.name = (split, method, alpha, seed)
    per_type = {f: g[f"miss_n::{f}"].sum() / max(g[f"n::{f}"].sum(), 1) for f in FAULTS}
    out["worst_type_miss"] = max(per_type.values())
    out["worst_type"] = max(per_type, key=per_type.get)
    for f, v in per_type.items(): out[f"type_miss::{f}"] = v
    per_fam = {fam: sum(g[f"miss_n::{f}"].sum() for f in mem) / max(sum(g[f"n::{f}"].sum() for f in mem), 1)
               for fam, mem in FAMILIES.items()}
    out["worst_family_miss"] = max(per_fam.values())
    out["macro_family_miss"] = np.mean(list(per_fam.values()))    # what macro-family guarantees (<= alpha)
    out["macro_type_miss"] = np.mean(list(per_type.values()))     # what macro-type guarantees (<= alpha)
    for fam, v in per_fam.items(): out[f"family_miss::{fam}"] = v
    return out

keys = ["split", "method", "alpha", "seed"]
S = T.groupby(keys, sort=False).apply(per_seed, include_groups=False).reset_index()
S.to_csv(RESULTS / "crc_by_seed.csv", index=False)

num = [c for c in S.columns if c not in keys + ["worst_type"]]
summary = S.groupby(["split", "method", "alpha"], sort=False)[num].agg(["mean", "std"])
summary.columns = [f"{a}_{b}" for a, b in summary.columns]
summary.to_csv(RESULTS / "crc_summary.csv")
show = ["miss_mean", "miss_std", "macro_family_miss_mean", "worst_family_miss_mean", "worst_type_miss_mean", "review@2%_mean", "healthy_clear_mean",
        "trials_over_alpha_mean"]
display(summary[show].round(4))
""")

md(r"""
**Reading the table.** `miss` is the share of all defects auto-cleared (target: $\le \alpha$ on average);
`worst_type_miss` is the miss rate of the worst fault type, pooled over trials. `review@2%` reweights the
same routing to a plant where 2% of panels are faulty (PVF-10 itself is ~73% faulty because it was
curated); `healthy_clear` is the share of healthy panels nobody has to look at. Means and standard
deviations are over seeds.
""")

code(r"""
fig, axes = plt.subplots(1, 4, figsize=(21, 4.4))
styles = {"pooled": "-", "macro-family": (0, (1, 1)), "per-family": "-.", "macro-type": (0, (3, 1, 1, 1, 1, 1)), "per-type": "--"}
PLOT_METHODS = ["pooled", "macro-family", "per-family"]   # all five are in the tables
colors = dict(zip([x for x in summary.index.get_level_values(0).unique() if not x.startswith("lopo-")], plt.rcParams["axes.prop_cycle"].by_key()["color"]))
for (split, method), g in summary.groupby(level=[0, 1], sort=False):
    if method not in PLOT_METHODS or split.startswith("lopo-"): continue
    al = g.index.get_level_values(2)
    kw = dict(ls=styles[method], marker="o", color=colors[split], label=f"{split} · {method}")
    axes[0].errorbar(al, g.miss_mean, yerr=g.miss_std, capsize=3, **kw)
    axes[1].plot(al, g.worst_family_miss_mean, **kw)
    axes[2].plot(al, g.worst_type_miss_mean, **kw)
    axes[3].plot(al, g["review@2%_mean"], **kw)
for ax in axes[:3]:
    ax.plot(ALPHAS, ALPHAS, "k:", lw=1, label="target α")
axes[0].set(title="Overall miss rate", xlabel="target α", ylabel="share of defects auto-cleared")
axes[1].set(title="Worst fault family's miss rate", xlabel="target α", ylabel="miss rate")
axes[2].set(title="Worst fault type's miss rate", xlabel="target α", ylabel="miss rate")
axes[3].set(title="Human workload at 2% defect rate", xlabel="target α", ylabel="share sent to review")
for ax in axes: ax.grid(alpha=.3); ax.set_xscale("log")
axes[3].legend(fontsize=6, loc="upper right", ncol=2)
plt.tight_layout(); plt.savefig(RESULTS / "crc_curves.png", dpi=150); plt.show()
""")

md(r"""
## 6b. Leave-one-plant-out
Each plant in turn is held out: the model is trained and the thresholds calibrated on the other seven
plants, then tested on the held-out one. `shift` rows calibrate on the seven seen plants; `on-site` rows
calibrate on half of the held-out plant's own images (classifier unchanged). α = 0.05, mean over
`LOPO_SEEDS`.
""")

code(r"""
A = 0.05
key2plant = {v: k for k, v in LOPO_KEY.items()}
rows_l = []
for plant, key in LOPO_KEY.items():
    r = dict(plant=plant, images=int((dfu.plant == plant).sum()), defects=int(dfu[dfu.plant == plant].defect.sum()))
    a_ = acc[acc.split == key]
    r["accuracy_10class"] = a_.accuracy_10class.mean(); r["accuracy_defect_vs_healthy"] = a_.accuracy_defect_vs_healthy.mean()
    for tag, split in [("shift", key), ("on-site", key + " (oracle cal)")]:
        for method in ["pooled", "per-family"]:
            g = S[(S.split == split) & (S.alpha == A) & (S.method == method)]
            r[f"miss | {method} | {tag}"] = g.miss.mean()
            r[f"worst family | {method} | {tag}"] = g.worst_family_miss.mean()
            r[f"review@2% | {method} | {tag}"] = g["review@2%"].mean()
    rows_l.append(r)
lopo = pd.DataFrame(rows_l).set_index("plant")
lopo.to_csv(RESULTS / "lopo_alpha05.csv"); display(lopo.round(3).T)

fig, ax = plt.subplots(figsize=(11, 4)); x = np.arange(len(lopo)); w = 0.2
for i, col in enumerate(["miss | pooled | shift", "miss | per-family | shift", "miss | pooled | on-site", "miss | per-family | on-site"]):
    ax.bar(x + (i - 1.5) * w, lopo[col], w, label=col.replace("miss | ", ""))
ax.axhline(A, color="k", ls=":", lw=1, label="target α")
ax.set_xticks(x); ax.set_xticklabels([p.split(" (")[0].replace("Guangdong ", "GD ") + "\n(" + p.split(" (")[1] for p in lopo.index], fontsize=7)
ax.set(ylabel="share of defects auto-cleared", title="Leave-one-plant-out: miss rate on the unseen plant (α = 0.05)")
ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(RESULTS / "lopo_miss.png", dpi=150); plt.show()
""")

md("## 7. Which faults slip through? (α = 0.05, mean over seeds)")

code(r"""
pt = S[S.alpha == 0.05].groupby(["split", "method"], sort=False)[[f"type_miss::{f}" for f in FAULTS]].mean().T
pt.index = [i.split("::")[1] for i in pt.index]
pt.to_csv(RESULTS / "per_type_miss_alpha05.csv"); display(pt.round(3))

pf = S[S.alpha == 0.05].groupby(["split", "method"], sort=False)[[f"family_miss::{f}" for f in FAMILIES]].mean().T
pf.index = [i.split("::")[1] for i in pf.index]
pf.to_csv(RESULTS / "per_family_miss_alpha05.csv"); display(pf.round(3))

n_eval = pd.DataFrame({name: pd.Series(eval_part(SC[(SEEDS[0], name)])["y"]).map(dict(enumerate(CLASSES))).value_counts()
                       for name in ["official", "photo", "season"]}).reindex(FAULTS).fillna(0).astype(int)
print("evaluation-set counts per fault type (seed 0):"); display(n_eval)
""")

code(r"""
cfg = dict(SMOKE=SMOKE, SEEDS=SEEDS, LOPO_SEEDS=LOPO_SEEDS, IMG_VARIANT=IMG_VARIANT, RES=RES, EPOCHS=EPOCHS, BATCH=BATCH, LR=LR,
           ALPHAS=ALPHAS, BETA=BETA, N_TRIALS=N_TRIALS, PREVALENCES=PREVALENCES,
           SHIFT_TEST_PREFIX=SHIFT_TEST_PREFIX, device=DEVICE, torch=torch.__version__, timm=timm.__version__)
(RESULTS / "config.json").write_text(json.dumps(cfg, indent=2))
print("results written to", RESULTS)
""")


def build(out):
    nb = {"cells": [], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                    "language_info": {"name": "python"}, "accelerator": "GPU",
                                    "colab": {"provenance": []}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"c{i:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    out.write_text(json.dumps(nb, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    build(pathlib.Path(__file__).with_name("01_pvf10_crc.ipynb"))
