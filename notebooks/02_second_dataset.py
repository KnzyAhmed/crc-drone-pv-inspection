"""Second-dataset experiment: InfraredSolarModules (ISM) -> Schaefer sUAS array.

Train and calibrate on ISM (20,000 module crops from many unidentified sites), then test the same
cut-off on the Schaefer set (3,675 crops from one array flown by a different team): an identified
unseen site. Also repeats the similar-data and fault-group tests on ISM itself.

Usage:  .venv/bin/python notebooks/02_second_dataset.py train [--smoke]
        .venv/bin/python notebooks/02_second_dataset.py analyse [--smoke]

Fixed BEFORE any result was seen (2026-12-05):
- defect score = 1 - P(No-Anomaly); alpha = 0.05 headline; 200 trials; seeds 0,1,2.
- ISM fault groups: soiling/shading = Shadowing, Vegetation, Soiling;
  local hotspot = Cell, Cell-Multi, Cracking, Hot-Spot, Hot-Spot-Multi;
  circuit fault = Diode, Diode-Multi, Offline-Module.
- Schaefer is scored only as defect vs normal (its class names are reported, not mapped).
"""
import sys, json, hashlib, pathlib, time
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SMOKE = "--smoke" in sys.argv
OUT = ROOT / "results" / ("second_dataset_smoke" if SMOKE else "second_dataset")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [0] if SMOKE else [0, 1, 2]
EPOCHS = 1 if SMOKE else 8
BATCH, LR = 64, 3e-4
H, W = 160, 96                       # model input (portrait modules, upsampled)
ALPHAS = [0.02, 0.05, 0.10]
N_TRIALS = 20 if SMOKE else 200
BUDGETS = [100, 200, 400, 800, 1600]  # labelled images drawn at the new site
PREV = 0.02

ISM_CLASSES = ["No-Anomaly", "Cell", "Cell-Multi", "Cracking", "Hot-Spot", "Hot-Spot-Multi",
               "Shadowing", "Vegetation", "Soiling", "Diode", "Diode-Multi", "Offline-Module"]
GROUPS = {"soiling/shading": ["Shadowing", "Vegetation", "Soiling"],
          "local hotspot": ["Cell", "Cell-Multi", "Cracking", "Hot-Spot", "Hot-Spot-Multi"],
          "circuit fault": ["Diode", "Diode-Multi", "Offline-Module"]}
SCH_NAMES = {1: "Cell", 2: "Multi-Cell", 3: "Open-Circuit Substring", 4: "Open-Circuit",
             5: "Open-Circuit Multi-Substring", 6: "Short-Circuit Substring", 7: "Short Circuit", 8: "Normal"}


def index():
    ism = RAW / "InfraredSolarModules" / "InfraredSolarModules"
    meta = json.load(open(ism / "module_metadata.json"))
    a = pd.DataFrame([dict(path=str(ism / v["image_filepath"]), label=v["anomaly_class"]) for v in meta.values()])
    a["md5"] = [hashlib.md5(open(p, "rb").read()).hexdigest() for p in a.path]
    n0 = len(a); a = a.drop_duplicates("md5").reset_index(drop=True)
    assert set(a.label) == set(ISM_CLASSES), set(a.label) ^ set(ISM_CLASSES)
    a["y"] = a.label.map(ISM_CLASSES.index)
    sc = RAW / "Schaefer-sUAS" / "PV_Fault_Classification_Dataset"
    b = pd.DataFrame([dict(path=str(f), label=SCH_NAMES[int(f.parent.name)])
                      for f in sorted(sc.rglob("*.jpg")) if not f.name.startswith(".")])
    b["defect"] = (b.label != "Normal").astype(int)
    print(f"ISM: {n0} files, {len(a)} after removing exact duplicates | Schaefer: {len(b)} ({b.defect.sum()} faulty)")
    return a, b


def ism_split(a, seed):
    # 60% train / 40% held-out pool, stratified by class. ISM has no photo or site ids, so the split
    # cannot be grouped; this is a stated limitation.
    rng = np.random.default_rng(seed)
    tr = np.zeros(len(a), bool)
    for c in range(len(ISM_CLASSES)):
        idx = np.flatnonzero(a.y.to_numpy() == c); rng.shuffle(idx)
        tr[idx[: int(round(0.6 * len(idx)))]] = True
    return a[tr], a[~tr]


# ---------------------------------------------------------------- training
def train():
    import torch, torch.nn as nn, torch.nn.functional as F, timm
    from PIL import Image
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    a, b = index()
    cache = {}

    def load(paths):
        out = []
        for p in paths:
            if p not in cache:
                im = Image.open(p).convert("L").resize((W // 2, H // 2), Image.BILINEAR)
                cache[p] = torch.from_numpy(np.array(im))
            out.append(cache[p])
        return torch.stack(out)

    def prep(x, train_mode):
        x = x.float().div(255).unsqueeze(1)
        # per-image standardisation: removes absolute brightness, which differs between cameras/sites
        x = (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 1e-6)
        if train_mode:
            if np.random.rand() < 0.5: x = x.flip(3)
            if np.random.rand() < 0.5: x = x.flip(2)
        x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        return x.repeat(1, 3, 1, 1)

    def predict(model, frame):
        model.eval(); P = []
        with torch.no_grad():
            for i in range(0, len(frame), 256):
                x = prep(load(frame.path.iloc[i:i + 256].tolist()), False).to(dev)
                P.append(torch.softmax(model(x), 1).cpu().numpy())
        return np.concatenate(P)

    for seed in SEEDS:
        f_pool, f_sch = OUT / f"seed{seed}_ism_pool.csv", OUT / f"seed{seed}_schaefer.csv"
        if f_pool.exists() and f_sch.exists():
            print(f"seed {seed}: scores exist, skipping"); continue
        torch.manual_seed(seed); np.random.seed(seed)
        tr, pool = ism_split(a, seed)
        if SMOKE: tr = tr.sample(600, random_state=seed)
        cnt = np.bincount(tr.y, minlength=len(ISM_CLASSES)).clip(1)
        wts = torch.tensor((cnt.max() / cnt) ** 0.5, dtype=torch.float32, device=dev)
        model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=len(ISM_CLASSES)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        steps = EPOCHS * int(np.ceil(len(tr) / BATCH))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)
        y_all = torch.tensor(tr.y.to_numpy())
        print(f"seed {seed}: training on {len(tr)} ISM images ({dev})", flush=True)
        for ep in range(EPOCHS):
            model.train(); t0 = time.time(); tot = 0.0
            perm = np.random.permutation(len(tr))
            for i in range(0, len(perm), BATCH):
                bi = perm[i:i + BATCH]
                x = prep(load(tr.path.iloc[bi].tolist()), True).to(dev)
                loss = F.cross_entropy(model(x), y_all[bi].to(dev), weight=wts)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(bi)
            print(f"    epoch {ep + 1}/{EPOCHS}  loss {tot / len(tr):.3f}  ({time.time() - t0:.0f}s)", flush=True)
        for frame, f in [(pool, f_pool), (b, f_sch)]:
            P = predict(model, frame); fr = frame.drop(columns=["md5"], errors="ignore").copy()
            for j, c in enumerate(ISM_CLASSES): fr[f"p_{c}"] = P[:, j]
            fr.to_csv(f, index=False)
        del model


# ---------------------------------------------------------------- calibration
def clear_threshold(scores, alpha):
    # Largest t with (#{s < t} + 1) / (n + 1) <= alpha; auto-clear when score < t. 0.0 = clear nothing.
    s = np.sort(scores); n = len(s)
    k = int(np.floor(alpha * (n + 1))) - 1
    return 0.0 if k < 0 else float(s[k])


def analyse():
    PC = [f"p_{c}" for c in ISM_CLASSES]
    gi = {g: [ISM_CLASSES.index(c) for c in m] for g, m in GROUPS.items()}
    rows, acc = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(100 + seed)
        pool = pd.read_csv(OUT / f"seed{seed}_ism_pool.csv"); sch = pd.read_csv(OUT / f"seed{seed}_schaefer.csv")
        Pp, Ps = pool[PC].to_numpy(), sch[PC].to_numpy()
        yp = pool.y.to_numpy(); dp = yp != 0; ds = sch.defect.to_numpy() == 1
        sp, ss = 1 - Pp[:, 0], 1 - Ps[:, 0]
        gp = np.array(["healthy"] * len(pool), dtype=object)
        for g, idx in gi.items(): gp[np.isin(yp, idx)] = g
        gscore = lambda P: {g: P[:, idx].sum(1) / (P[:, idx].sum(1) + P[:, 0] + 1e-12) for g, idx in gi.items()}
        GSp = gscore(Pp)
        from sklearn.metrics import roc_auc_score
        acc.append(dict(seed=seed, ism_acc_12class=(Pp.argmax(1) == yp).mean(),
                        ism_acc_defect=((Pp.argmax(1) != 0) == dp).mean(), ism_auc=roc_auc_score(dp, sp),
                        schaefer_acc_defect=((Ps.argmax(1) != 0) == ds).mean(), schaefer_auc=roc_auc_score(ds, ss)))

        def record(setting, method, alpha, clear, defect, labels, extra=None):
            r = dict(seed=seed, setting=setting, method=method, alpha=alpha,
                     miss=clear[defect].mean() if defect.any() else np.nan,
                     healthy_clear=clear[~defect].mean(),
                     review_natural=1 - clear.mean())
            r["review@2%"] = PREV * (1 - r["miss"]) + (1 - PREV) * (1 - r["healthy_clear"])
            for name in np.unique(labels[defect]):
                m = defect & (labels == name)
                r[f"n::{name}"] = m.sum(); r[f"missn::{name}"] = clear[m].sum()
            if extra: r.update(extra)
            rows.append(r)

        n_p, n_s = len(pool), len(sch)
        for _ in range(N_TRIALS):
            cal = rng.random(n_p) < 0.5; te = ~cal
            cal_s = rng.random(n_s) < 0.5; te_s = ~cal_s
            for alpha in ALPHAS:
                # --- similar data: ISM -> ISM
                t = clear_threshold(sp[cal & dp], alpha)
                record("ISM (similar data)", "pooled", alpha, sp[te] < t, dp[te], gp[te])
                tg = {g: clear_threshold(GSp[g][cal & (gp == g)], alpha) for g in gi}
                clear_g = np.all([GSp[g][te] < tg[g] for g in gi], axis=0)
                record("ISM (similar data)", "per-family", alpha, clear_g, dp[te], gp[te])
                # --- unseen site: calibrate on ISM, test on all of Schaefer
                record("Schaefer (ISM cut-off)", "pooled", alpha, ss < t, ds, sch.label.to_numpy())
                # --- on-site: calibrate on half of Schaefer, test on the other half
                t2 = clear_threshold(ss[cal_s & ds], alpha)
                record("Schaefer (on-site, half)", "pooled", alpha, ss[te_s] < t2, ds[te_s], sch.label.to_numpy()[te_s])
            # --- label budget at the new site (alpha = 0.05): m labelled images drawn at random
            for m in BUDGETS:
                if m >= n_s: continue
                pick = np.zeros(n_s, bool); pick[rng.choice(n_s, m, replace=False)] = True
                t3 = clear_threshold(ss[pick & ds], 0.05)
                record(f"Schaefer (on-site, {m} labels)", "pooled", 0.05, ss[~pick] < t3, ds[~pick],
                       sch.label.to_numpy()[~pick], dict(n_cal_faults=int((pick & ds).sum())))

    T = pd.DataFrame(rows); A = pd.DataFrame(acc)
    A.to_csv(OUT / "accuracy_by_seed.csv", index=False)
    print("\n== classifier quality (mean over seeds) =="); print(A.drop(columns="seed").mean().round(4).to_string())

    recs = []
    for (setting, method, alpha, seed), g in T.groupby(["setting", "method", "alpha", "seed"], sort=False):
        o = dict(setting=setting, method=method, alpha=alpha, seed=seed)
        for c in ["miss", "healthy_clear", "review_natural", "review@2%"]: o[c] = float(g[c].mean())
        o["trials_over_alpha"] = float((g.miss > alpha).mean())
        if "n_cal_faults" in g and g.n_cal_faults.notna().any(): o["n_cal_faults"] = float(g.n_cal_faults.mean())
        for c in [c for c in g.columns if c.startswith("n::")]:
            name = c[3:]; n = g[c].sum()
            if n > 0: o[f"miss::{name}"] = float(g[f"missn::{name}"].sum() / n)
        recs.append(o)
    S = pd.DataFrame(recs)
    S.to_csv(OUT / "crc_by_seed.csv", index=False)
    num = [c for c in S.columns if c not in ("setting", "method", "alpha", "seed")]
    M = S.groupby(["setting", "method", "alpha"], sort=False)[num].agg(["mean", "std"])
    M.columns = [f"{a}_{b}" for a, b in M.columns]; M.to_csv(OUT / "crc_summary.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    head = ["miss_mean", "miss_std", "trials_over_alpha_mean", "healthy_clear_mean", "review_natural_mean", "review@2%_mean"]
    print("\n== main table =="); print(M[head].round(4).to_string())
    a5 = M.xs(0.05, level="alpha")
    cls = [c for c in a5.columns if c.startswith("miss::") and c.endswith("_mean")]
    print("\n== miss rate by fault group / class at alpha = 0.05 ==")
    print(a5[cls].rename(columns=lambda c: c[6:-5]).round(3).T.to_string())
    if "n_cal_faults_mean" in a5: print("\nfaulty calibration images per budget:\n", a5["n_cal_faults_mean"].dropna().round(1).to_string())
    (OUT / "config.json").write_text(json.dumps(dict(SEEDS=SEEDS, EPOCHS=EPOCHS, ALPHAS=ALPHAS, N_TRIALS=N_TRIALS,
                                                      BUDGETS=BUDGETS, H=H, W=W, GROUPS=GROUPS), indent=2))


if __name__ == "__main__":
    {"train": train, "analyse": analyse}[sys.argv[1]]()
