"""Does the choice of image classifier change what CRC delivers on PVF-10?

Everything except the classifier is fixed: images, splits, the CRC rule, alpha = 0.05, the three fault groups.

Decisions fixed before running
  classifiers : MobileNetV3-Small, EfficientNet-B0, ResNet-50, ConvNeXt-Tiny, ViT-Small (ImageNet weights, timm)
  settings    : each classifier gets the same menu of four, chosen on a VALIDATION slice (10% of the training
                photos of seed 0's photo split), never on calibration or test images:
                  ours     lr 3e-4, wd 1e-4, flips, sqrt-inverse-frequency class weights   (the notebook recipe)
                  ext-1e-4 lr 1e-4, wd 1e-2, flips + random zoom/shift, no class weights  (replication-style)
                  ext-3e-4 lr 3e-4, same extras
                  ext-1e-3 lr 1e-3, same extras
                chosen by validation 10-class accuracy; frozen for every later run of that classifier
  stage photo : 60% of drone photos train, 40% pool (split 50/50 by photo into calibration/test, 200 draws); seeds 0-2
  stage lopo  : each of 8 plants held out; 70/30 train/calibration on the other seven; seeds 0-1
  CRC         : pooled cut-off and one cut-off per fault group; "not skipped" at 2% fault prevalence

Usage
  .venv/bin/python notebooks/04_classifier_comparison.py train --stage photo     # tuning + photo split
  .venv/bin/python notebooks/04_classifier_comparison.py train --stage lopo
  .venv/bin/python notebooks/04_classifier_comparison.py analyse
  add --smoke for a tiny end-to-end check (writes to results/classifiers_smoke)
Resumable: finished models are skipped.
"""
import argparse, re, hashlib, pathlib, time, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["train", "analyse"])
ap.add_argument("--stage", choices=["photo", "lopo"], default="photo")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--models", default="")
A = ap.parse_args()

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw" / "PVF-10" / "PVF_10_112x112"
OUT = ROOT / "results" / ("classifiers_smoke" if A.smoke else "classifiers"); (OUT / "probs").mkdir(parents=True, exist_ok=True)
MODELS = {"mobilenetv3_small": "mobilenetv3_small_100", "efficientnet_b0": "efficientnet_b0", "resnet50": "resnet50",
          "convnext_tiny": "convnext_tiny", "vit_small": "vit_small_patch16_224"}
if A.models: MODELS = {k: MODELS[k] for k in A.models.split(",")}
SETTINGS = {"ours": dict(lr=3e-4, wd=1e-4, affine=False, cw=True), "ext-1e-4": dict(lr=1e-4, wd=1e-2, affine=True, cw=False),
            "ext-3e-4": dict(lr=3e-4, wd=1e-2, affine=True, cw=False), "ext-1e-3": dict(lr=1e-3, wd=1e-2, affine=True, cw=False)}
RES, EPOCHS, BATCH = 224, (1 if A.smoke else 8), 64
PHOTO_SEEDS, LOPO_SEEDS = ([0] if A.smoke else [0, 1, 2]), ([0] if A.smoke else [0, 1])
ALPHA, BETA, TRIALS, PREV = 0.05, 0.05, (20 if A.smoke else 200), 0.02
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

def plant_of(date):   # every flight date is one plant (checked in the notebook from GeoTIFF coordinates)
    if date in ("20230222", "20230223", "20230227", "20230228"):
        return "Guangdong rooftop %d" % (["20230222", "20230223", "20230227", "20230228"].index(date) + 1)
    if date[:6] in ("202303", "202304"): return "Guangdong fishery"
    if date[:6] == "202305": return "Henan agri-PV"
    if date in ("20231110", "20231121"): return "Hubei agri-PV"
    if date in ("20231114", "20231116"): return "Qinghai centralized"
    raise ValueError(date)

FNAME = re.compile(r"^(DJI_(\d{8})(\d{6})_(\d{4})_T)_(\d+)\.\w+$")
rows = []
for split in ["train", "test"]:
    for cdir in sorted((DATA / split).iterdir()):
        if not cdir.is_dir(): continue
        label = cdir.name[2:].strip().lower()
        for f in sorted(cdir.iterdir()):
            if f.name.startswith("."): continue
            m = FNAME.match(f.name); assert m, f
            rows.append(dict(path=str(f), label=label, photo=m.group(1), plant=plant_of(m.group(2)),
                             md5=hashlib.md5(f.read_bytes()).hexdigest()))
df = pd.DataFrame(rows).drop_duplicates("md5").reset_index(drop=True)
CLASSES = sorted(df.label.unique()); df["y"] = df.label.map(CLASSES.index)
H = CLASSES.index("healthy panel"); PLANTS = sorted(df.plant.unique())
FAMILIES = {"soiling/shading": ["bottom dirt", "debris cover", "shadow"],
            "local hotspot": ["hot cell", "junction box heat", "break"],
            "circuit fault": ["short circuit panel", "string short circuit", "substring open circuit"]}
FAM_IDX = {g: [CLASSES.index(c) for c in mem] for g, mem in FAMILIES.items()}
assert len(PLANTS) == 8 and sorted(sum(FAMILIES.values(), []) + ["healthy panel"]) == CLASSES

def group_split(frame, frac, rng):
    g = np.array(sorted(frame.photo.unique()), dtype=object); rng.shuffle(g)
    m = frame.photo.isin(set(g[: int(round(frac * len(g)))])).to_numpy()
    return frame[m], frame[~m]

def photo_split(seed):
    return group_split(df, 0.6, np.random.default_rng(seed))            # train, pool

def lopo_split(seed, plant):
    rng = np.random.default_rng(1000 + seed + 100 * PLANTS.index(plant))
    tr, cal = group_split(df[df.plant != plant], 0.7, rng)
    return tr, cal, df[df.plant == plant]

# ---------------------------------------------------------------- training
_cache = {}
def load_images(paths):
    out = []
    for p in paths:
        if p not in _cache:
            _cache[p] = torch.from_numpy(np.array(Image.open(p).convert("RGB").resize((112, 112)))).permute(2, 0, 1)
        out.append(_cache[p])
    return torch.stack(out)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def prep(xb, train, affine=False):
    x = xb.float().div(255)
    if train:
        if torch.rand(1) < 0.5: x = x.flip(3)
        if torch.rand(1) < 0.5: x = x.flip(2)
        if affine:                                   # per-image random zoom (0.85-1.15) and shift (+-10%)
            n = len(x); th = torch.zeros(n, 2, 3); s = 1 + (torch.rand(n) - 0.5) * 0.3
            th[:, 0, 0] = s; th[:, 1, 1] = s; th[:, :, 2] = (torch.rand(n, 2) - 0.5) * 0.2
            x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    x = F.interpolate(x, size=RES, mode="bilinear", align_corners=False)
    return ((x - MEAN) / STD).to(DEVICE)

def train_model(arch, cfg, train_df, seed):
    torch.manual_seed(seed)
    X = load_images(train_df.path.tolist()); Y = torch.tensor(train_df.y.to_numpy())
    model = timm.create_model(arch, pretrained=True, num_classes=len(CLASSES)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=EPOCHS * int(np.ceil(len(X) / BATCH)))
    w = None
    if cfg["cw"]:
        c = np.bincount(train_df.y, minlength=len(CLASSES)).astype(float); w = 1 / np.sqrt(np.maximum(c, 1))
        w = torch.tensor(w / w.mean(), dtype=torch.float32, device=DEVICE)
    lossf = nn.CrossEntropyLoss(weight=w); g = torch.Generator().manual_seed(seed)
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), BATCH):
            idx = perm[i:i + BATCH]
            if len(idx) < 2: continue                # batch-norm cannot train on a single image
            loss = lossf(model(prep(X[idx], True, cfg["affine"])), Y[idx].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model

@torch.no_grad()
def predict(model, frame):
    model.eval(); X = load_images(frame.path.tolist())
    return torch.cat([model(prep(X[i:i + 128], False)).float().softmax(1).cpu() for i in range(0, len(X), 128)]).numpy()

def sub(frame): return frame.sample(min(300, len(frame)), random_state=0) if A.smoke else frame

def tune(name, arch):
    f = OUT / "tuning.csv"
    T = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["model", "setting"])
    tr, _ = photo_split(0)
    fit, val = group_split(tr, 0.9, np.random.default_rng(777))          # validation = 10% of TRAINING photos
    for sname, cfg in SETTINGS.items():
        if ((T.model == name) & (T.setting == sname)).any(): continue
        t0 = time.time(); m = train_model(arch, cfg, sub(fit), 0); P = predict(m, val); del m
        r = dict(model=name, setting=sname, n_fit=len(fit), n_val=len(val), val_acc=float((P.argmax(1) == val.y.to_numpy()).mean()),
                 seconds=round(time.time() - t0))
        print("tune", r, flush=True)
        T = pd.concat([T, pd.DataFrame([r])], ignore_index=True); T.to_csv(f, index=False)
    t = T[T.model == name]
    return t.loc[t.val_acc.astype(float).idxmax(), "setting"]            # ties: first in menu order

def run(name, arch, sname, tag, seed, tr, parts):
    f = OUT / "probs" / f"{name}__{tag}__s{seed}.npz"
    if f.exists(): return
    t0 = time.time(); m = train_model(arch, SETTINGS[sname], sub(tr), seed); save = {}
    for pn, fr in parts.items():
        save[f"P_{pn}"] = predict(m, fr); save[f"y_{pn}"] = fr.y.to_numpy(); save[f"photo_{pn}"] = fr.photo.to_numpy().astype(str)
    del m; np.savez_compressed(f, setting=sname, n_train=len(tr), **save)
    e = save["P_test"] if "P_test" in save else save["P_pool"]; y = save["y_test"] if "P_test" in save else save["y_pool"]
    print(f"done {name} {tag} seed {seed} [{sname}] acc {float((e.argmax(1) == y).mean()):.3f} ({time.time() - t0:.0f}s)", flush=True)

if A.cmd == "train":
    print(f"{len(df)} images, {df.photo.nunique()} photos, device {DEVICE}, stage {A.stage}", flush=True)
    for name, arch in MODELS.items():
        best = tune(name, arch); print(f"== {name}: chosen setting {best}", flush=True)
        if A.stage == "photo":
            for seed in PHOTO_SEEDS:
                tr, pool = photo_split(seed); run(name, arch, best, "photo", seed, tr, dict(pool=pool))
        else:
            for seed in LOPO_SEEDS:
                for plant in PLANTS:
                    tr, cal, te = lopo_split(seed, plant)
                    run(name, arch, best, "lopo-" + re.sub(r"[^a-z0-9]+", "-", plant.lower()), seed, tr, dict(pool=cal, test=te))
    print("ALL DONE", flush=True)

# ---------------------------------------------------------------- analysis
def clear_threshold(scores, alpha):       # largest t with (#{s < t} + 1) / (n + 1) <= alpha; clear when score < t
    s = np.sort(scores); k = int(np.floor(alpha * (len(s) + 1))) - 1
    return 0.0 if k < 0 else float(s[k])

def gscores(P):
    return np.stack([P[:, ix].sum(1) / (P[:, ix].sum(1) + P[:, H] + 1e-12) for ix in FAM_IDX.values()], 1)

def cleared(cal, te, method):
    Pc, yc = cal; Pt, _ = te; d = yc != H
    if method == "pooled": return (1 - Pt[:, H]) < clear_threshold(1 - Pc[d, H], ALPHA)
    S = gscores(Pc); tk = np.array([clear_threshold(S[np.isin(yc, ix), j], ALPHA) for j, ix in enumerate(FAM_IDX.values())])
    return (gscores(Pt) < tk).all(1)

def halves(P, y, photo, rng):
    ids = np.unique(photo); rng.shuffle(ids); m = np.isin(photo, ids[: len(ids) // 2])
    return (P[m], y[m]), (P[~m], y[~m])

def auc(s, d):
    r = pd.Series(s).rank().to_numpy(); n1 = d.sum(); n0 = (~d).sum()
    return (r[d].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def summarise(pairs):                     # pairs: list of (cal, test) draws -> metrics per method
    out = {}
    for method in ["pooled", "per-family"]:
        miss, hc, fm, fn = [], [], np.zeros(3), np.zeros(3)
        for cal, te in pairs:
            c = cleared(cal, te, method); y = te[1]; d = y != H
            miss.append(c[d].mean()); hc.append(c[~d].mean())
            for j, ix in enumerate(FAM_IDX.values()):
                sel = np.isin(y, ix); fm[j] += c[sel].sum(); fn[j] += sel.sum()
        miss, hc = float(np.mean(miss)), float(np.mean(hc))
        out[method] = dict(miss=miss, healthy_cleared=hc, not_skipped=PREV * (1 - miss) + (1 - PREV) * (1 - hc),
                           worst_family_miss=float((fm / np.maximum(fn, 1)).max()),
                           **{f"miss::{g}": float(fm[j] / max(fn[j], 1)) for j, g in enumerate(FAM_IDX)})
    return out

if A.cmd == "analyse":
    rows = []
    for f in sorted((OUT / "probs").glob("*.npz")):
        name, tag, seed = f.stem.split("__"); seed = int(seed[1:]); z = np.load(f, allow_pickle=False)
        rng = np.random.default_rng(seed)
        Pp, yp, php = z["P_pool"], z["y_pool"], z["photo_pool"]
        base = dict(model=name, setting=str(z["setting"]), seed=seed)
        if tag == "photo":
            res = summarise([halves(Pp, yp, php, rng) for _ in range(TRIALS)])
            extra = dict(acc=float((Pp.argmax(1) == yp).mean()), auc=float(auc(1 - Pp[:, H], yp != H)))
            for method, r in res.items(): rows.append(dict(base, test="similar data", plant="", method=method, **extra, **r))
        else:
            Pt, yt, pht = z["P_test"], z["y_test"], z["photo_test"]
            extra = dict(acc=float((Pt.argmax(1) == yt).mean()), auc=float(auc(1 - Pt[:, H], yt != H)))
            shift = summarise([(halves(Pp, yp, php, rng)[0], (Pt, yt)) for _ in range(TRIALS)])
            site = summarise([halves(Pt, yt, pht, rng) for _ in range(TRIALS)])
            for tname, res in [("unseen plant", shift), ("unseen plant, recalibrated on site", site)]:
                for method, r in res.items(): rows.append(dict(base, test=tname, plant=tag[5:], method=method, **extra, **r))
    R = pd.DataFrame(rows); R.to_csv(OUT / "crc_by_run.csv", index=False)
    num = ["acc", "auc", "miss", "worst_family_miss", "not_skipped", "healthy_cleared"] + [f"miss::{g}" for g in FAM_IDX]
    order = [m for m in MODELS if m in set(R.model)]
    per_seed = R.groupby(["model", "setting", "test", "method", "seed"], sort=False)[num].mean().reset_index()   # mean over plants
    S = per_seed.groupby(["test", "method", "model", "setting"], sort=False)[num].agg(["mean", "std"])
    S.to_csv(OUT / "crc_summary.csv")
    pd.set_option("display.width", 250)
    if (OUT / "tuning.csv").exists(): print(pd.read_csv(OUT / "tuning.csv").pivot(index="model", columns="setting", values="val_acc").reindex(order).round(4).to_string(), "\n")
    M = per_seed.groupby(["test", "method", "model"], sort=False)[num].mean()
    for (t, me), g in M.groupby(level=[0, 1], sort=False):
        print(f"== {t} | {me} (mean over seeds" + (" and plants)" if t != "similar data" else ")"))
        print((g.droplevel([0, 1]).reindex(order).dropna(how="all") * 100).round(1).to_string(), "\n")
    if (R.test == "unseen plant").any():
        P = R[(R.test == "unseen plant") & (R.method == "pooled")].groupby(["plant", "model"]).miss.mean().unstack().reindex(columns=order).dropna(axis=1, how="all")
        print("== unseen plant | pooled | faults skipped per plant (%)"); print((P * 100).round(1).to_string())
        print("plants above 5%:", (P > 0.05).sum().to_dict())
