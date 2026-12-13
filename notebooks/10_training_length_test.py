"""Does longer training, or more training data, explain why our accuracy is below published PVF-10 numbers?

    .venv/bin/python notebooks/10_training_length_test.py      -> results/training_length/accuracy.csv, summary.txt

2 x 2 design with MobileNetV3-Small (its tuned setting, as in the paper), photograph-level splits:
    training data: 60% of photographs (the paper's main setting) or 90% (as in the PVF-10 paper)
    training length: 8 epochs (the paper) or 30 epochs
For each seed, all four arms are tested on the same 10% of photographs, never used for training.
Resumable: finished arms are skipped.
"""
import re, hashlib, pathlib, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw" / "PVF-10" / "PVF_10_112x112"
OUT = ROOT / "results" / "training_length"; OUT.mkdir(parents=True, exist_ok=True)
ARCH, CFG = "mobilenetv3_small_100", dict(lr=1e-3, wd=1e-2)          # setting D in the paper's Table I
RES, BATCH, SEEDS = 224, 64, [0, 1, 2]
ARMS = [(0.6, 8), (0.9, 8), (0.6, 30), (0.9, 30)]                      # (share of photographs used for training, epochs)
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
            rows.append(dict(path=str(f), label=label, photo=m.group(1), md5=hashlib.md5(f.read_bytes()).hexdigest()))
df = pd.DataFrame(rows).drop_duplicates("md5").reset_index(drop=True)
CLASSES = sorted(df.label.unique()); df["y"] = df.label.map(CLASSES.index)
print(len(df), "images,", df.photo.nunique(), "photographs, device", DEVICE, flush=True)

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
        n = len(x); th = torch.zeros(n, 2, 3); s = 1 + (torch.rand(n) - 0.5) * 0.3     # zoom 0.85-1.15, shift +-10%
        th[:, 0, 0] = s; th[:, 1, 1] = s; th[:, :, 2] = (torch.rand(n, 2) - 0.5) * 0.2
        x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    x = F.interpolate(x, size=RES, mode="bilinear", align_corners=False)
    return ((x - MEAN) / STD).to(DEVICE)

def train_and_test(train_df, test_df, epochs, seed):
    torch.manual_seed(seed)
    X = load_images(train_df.path.tolist()); Y = torch.tensor(train_df.y.to_numpy())
    model = timm.create_model(ARCH, pretrained=True, num_classes=len(CLASSES)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG["lr"], total_steps=epochs * int(np.ceil(len(X) / BATCH)))
    lossf = nn.CrossEntropyLoss(); g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), BATCH):
            idx = perm[i:i + BATCH]
            if len(idx) < 2: continue
            loss = lossf(model(prep(X[idx], True)), Y[idx].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval(); Xt = load_images(test_df.path.tolist())
    with torch.no_grad():
        pred = torch.cat([model(prep(Xt[i:i + 128], False)).argmax(1).cpu() for i in range(0, len(Xt), 128)]).numpy()
    return float((pred == test_df.y.to_numpy()).mean())

f = OUT / "accuracy.csv"
R = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["seed", "train_share", "epochs"])
for seed in SEEDS:
    photos = np.array(sorted(df.photo.unique()), dtype=object); np.random.default_rng(100 + seed).shuffle(photos)
    n = len(photos); test_p = set(photos[: int(round(0.1 * n))]); rest = photos[int(round(0.1 * n)):]
    test_df = df[df.photo.isin(test_p)]
    for share, epochs in ARMS:
        if ((R.seed == seed) & (R.train_share == share) & (R.epochs == epochs)).any(): continue
        train_p = set(rest[: int(round(share * n))])                     # the 60% set is nested in the 90% set
        train_df = df[df.photo.isin(train_p)]
        assert not (train_p & test_p)
        t0 = time.time(); acc = train_and_test(train_df, test_df, epochs, seed)
        r = dict(seed=seed, train_share=share, epochs=epochs, n_train=len(train_df), n_test=len(test_df), acc=acc, seconds=round(time.time() - t0))
        R = pd.concat([R, pd.DataFrame([r])], ignore_index=True); R.to_csv(f, index=False)
        print(r, flush=True)

R["acc"] = 100 * R.acc.astype(float)
T = R.pivot_table(index="train_share", columns="epochs", values="acc", aggfunc=["mean", "min", "max"]).round(1)
per_seed = R.pivot_table(index="seed", columns=["train_share", "epochs"], values="acc").round(1)
out = ("10-class accuracy (%), MobileNetV3-Small, photograph-level split, same test photographs for all arms of a seed\n\n"
       + T.to_string() + "\n\nper seed\n" + per_seed.to_string() + "\n")
print(out); (OUT / "summary.txt").write_text(out)
