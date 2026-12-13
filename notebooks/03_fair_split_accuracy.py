"""Fair test of what the shared-photo leak costs in accuracy on PVF-10.

The notebook compares the official split (5,025 training images) with a 60/40 photo-grouped split
(~3,300 training images), so part of that accuracy drop is simply less training data. Here both arms
train on ~90% and test on ~10%, with the same recipe and seed; the only difference is whether crops
from one drone photo may sit on both sides.

  random  : 90/10 at the crop level, stratified by class (how the PVF-10 paper built its split)
  grouped : 90/10 at the drone-photo level (no photo on both sides)

Usage: .venv/bin/python notebooks/03_fair_split_accuracy.py
Output: results/fair_split/accuracy.csv  (resumable: finished rows are skipped)
"""
import re, hashlib, pathlib, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw" / "PVF-10" / "PVF_10_112x112"
OUT = ROOT / "results" / "fair_split"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
RES, EPOCHS, BATCH, LR = 224, 8, 64, 3e-4          # same recipe as the notebook
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

FNAME = re.compile(r"^(DJI_(\d{8})(\d{6})_(\d{4})_T)_(\d+)\.\w+$")
rows = []
for split in ["train", "test"]:
    for cdir in sorted((DATA / split).iterdir()):
        if not cdir.is_dir(): continue
        label = cdir.name[2:].strip().lower()
        for f in sorted(cdir.iterdir()):
            if f.name.startswith("."): continue
            m = FNAME.match(f.name); assert m, f
            rows.append(dict(path=str(f), label=label, photo=m.group(1),
                             md5=hashlib.md5(f.read_bytes()).hexdigest()))
df = pd.DataFrame(rows).drop_duplicates("md5").reset_index(drop=True)
CLASSES = sorted(df.label.unique()); df["y"] = df.label.map(CLASSES.index)
print(f"{len(df)} images, {df.photo.nunique()} photos, {len(CLASSES)} classes, device {DEVICE}", flush=True)

_cache = {}
def load_images(paths):
    out = []
    for p in paths:
        if p not in _cache:
            _cache[p] = torch.from_numpy(np.array(Image.open(p).convert("RGB").resize((112, 112)))).permute(2, 0, 1)
        out.append(_cache[p])
    return torch.stack(out)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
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
    w = 1 / np.sqrt(np.maximum(counts, 1)); w = w / w.mean()
    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=len(CLASSES)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * int(np.ceil(len(X) / BATCH)))
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE))
    g = torch.Generator().manual_seed(seed)
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), BATCH):
            idx = perm[i:i + BATCH]
            loss = lossf(model(prep(X[idx], True)), Y[idx].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model

@torch.no_grad()
def predict(model, frame):
    model.eval(); X = load_images(frame.path.tolist())
    return torch.cat([model(prep(X[i:i + 256], False)).float().softmax(1).cpu() for i in range(0, len(X), 256)]).numpy()

def make(seed, arm):
    rng = np.random.default_rng(2000 + seed)
    test = np.zeros(len(df), bool)
    if arm == "random":
        for c in range(len(CLASSES)):
            idx = np.flatnonzero(df.y.to_numpy() == c); rng.shuffle(idx)
            test[idx[: int(round(0.1 * len(idx)))]] = True
    else:
        ph = np.array(sorted(df.photo.unique()), dtype=object); rng.shuffle(ph)
        # take photos until ~10% of images are in test, so both arms have the same test size
        target, n, chosen = 0.1 * len(df), 0, set()
        sizes = df.photo.value_counts()
        for p in ph:
            if n >= target: break
            chosen.add(p); n += sizes[p]
        test = df.photo.isin(chosen).to_numpy()
    return df[~test], df[test]

f_out = OUT / "accuracy.csv"
done = pd.read_csv(f_out) if f_out.exists() else pd.DataFrame(columns=["seed", "arm"])
for seed in SEEDS:
    for arm in ["random", "grouped"]:
        if ((done.seed == seed) & (done.arm == arm)).any(): continue
        tr, te = make(seed, arm)
        shared = te.photo.isin(set(tr.photo)).mean()
        t0 = time.time(); model = train_model(tr, seed); P = predict(model, te)
        pred = P.argmax(1); y = te.y.to_numpy(); h = CLASSES.index("healthy panel")
        r = dict(seed=seed, arm=arm, n_train=len(tr), n_test=len(te), test_sharing_photo_with_train=round(float(shared), 4),
                 acc_10class=float((pred == y).mean()), acc_defect_vs_healthy=float(((pred != h) == (y != h)).mean()),
                 macro_recall=float(np.mean([(pred[y == c] == c).mean() for c in range(len(CLASSES)) if (y == c).any()])))
        print(r, f"({time.time() - t0:.0f}s)", flush=True)
        done = pd.concat([done, pd.DataFrame([r])], ignore_index=True); done.to_csv(f_out, index=False)
        del model

A = pd.read_csv(f_out)
print("\n== mean / std over seeds ==")
print(A.groupby("arm")[["n_train", "n_test", "test_sharing_photo_with_train", "acc_10class", "acc_defect_vs_healthy", "macro_recall"]].agg(["mean", "std"]).round(4).T.to_string())
p = A.pivot(index="seed", columns="arm", values="acc_10class"); d = p["random"] - p["grouped"]
print("\npaired drop (random - grouped), 10-class accuracy, per seed:", d.round(4).tolist(), "| mean", round(d.mean(), 4), "sd", round(d.std(), 4))
