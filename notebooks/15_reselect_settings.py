"""Camera-ready: choose each classifier's training setting without ever seeing the evaluation data.

    .venv/bin/python notebooks/15_reselect_settings.py      (resumable; progress in results/camera_ready/reselect.log)

Unseen-plant runs: for each held-out plant, the setting is chosen on validation photographs drawn from the TRAINING
photographs of the other seven plants only (never the held-out plant, never the calibration photographs). If the chosen
setting differs from the one used so far, the two seeds of that run are retrained with it; otherwise the existing run is kept.
Similar-data runs: seeds 1 and 2 get their setting chosen inside their own training photographs (seed 0 already was).

Outputs: results/camera_ready/tuning_per_split.csv, results/camera_ready/probs/*.npz (one file for every run used),
         results/camera_ready/reselect_summary.csv
"""
import pathlib, re, shutil, sys, time
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
src = (ROOT / "notebooks" / "04_classifier_comparison.py").read_text()
src = src[: src.index('if A.cmd == "train":')]                 # data, splits, training and prediction code only
sys.argv = ["04_classifier_comparison.py", "analyse"]
ns = {"__file__": str(ROOT / "notebooks" / "04_classifier_comparison.py"), "__name__": "c04"}
exec(compile(src, "04_classifier_comparison.py", "exec"), ns)
df, PLANTS, MODELS, SETTINGS = ns["df"], ns["PLANTS"], ns["MODELS"], ns["SETTINGS"]
group_split, lopo_split, photo_split = ns["group_split"], ns["lopo_split"], ns["photo_split"]
train_model, predict = ns["train_model"], ns["predict"]

OLD = ROOT / "results" / "classifiers" / "probs"
OUT = ROOT / "results" / "camera_ready"; (OUT / "probs").mkdir(parents=True, exist_ok=True)
TUNE = OUT / "tuning_per_split.csv"
ORDER = ["mobilenetv3_small", "efficientnet_b0", "vit_small", "resnet50", "convnext_tiny"]   # fastest first
log = open(OUT / "reselect.log", "a")
def say(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

T = pd.read_csv(TUNE) if TUNE.exists() else pd.DataFrame(columns=["model", "split", "setting", "val_acc"])


def choose(name, split, train_photos_df, seed_for_val):
    """Try the four settings on a validation slice of train_photos_df only; return the best (ties: menu order)."""
    global T
    fit, val = group_split(train_photos_df, 0.9, np.random.default_rng(seed_for_val))
    for sname, cfg in SETTINGS.items():
        if ((T.model == name) & (T.split == split) & (T.setting == sname)).any(): continue
        t0 = time.time(); m = train_model(MODELS[name], cfg, fit, 0); P = predict(m, val); del m
        acc = float((P.argmax(1) == val.y.to_numpy()).mean())
        T = pd.concat([T, pd.DataFrame([dict(model=name, split=split, setting=sname, val_acc=acc, n_fit=len(fit), n_val=len(val),
                                              seconds=round(time.time() - t0))])], ignore_index=True)
        T.to_csv(TUNE, index=False); say(f"tune {name} {split} {sname}: val acc {acc:.3f} ({time.time() - t0:.0f}s)")
    t = T[(T.model == name) & (T.split == split)].copy()
    t["order"] = t.setting.map(list(SETTINGS).index)
    return t.sort_values(["val_acc", "order"], ascending=[False, True]).iloc[0].setting


def materialise(name, tag, seed, setting, tr, parts):
    """Put the run used for the camera-ready numbers into OUT/probs: copy if the setting is unchanged, else retrain."""
    dst = OUT / "probs" / f"{name}__{tag}__s{seed}.npz"
    if dst.exists(): return "done"
    old = OLD / f"{name}__{tag}__s{seed}.npz"
    if old.exists() and str(np.load(old)["setting"]) == setting:
        shutil.copy2(old, dst); return "kept"
    t0 = time.time(); m = train_model(MODELS[name], SETTINGS[setting], tr, seed); save = {}
    for pn, fr in parts.items():
        save[f"P_{pn}"] = predict(m, fr); save[f"y_{pn}"] = fr.y.to_numpy(); save[f"photo_{pn}"] = fr.photo.to_numpy().astype(str)
    del m; np.savez_compressed(dst, setting=setting, n_train=len(tr), **save)
    say(f"retrained {name} {tag} s{seed} with {setting} ({time.time() - t0:.0f}s)"); return "retrained"


rows = []
say(f"start: {len(df)} images, plants {PLANTS}")
for name in ORDER:
    for pi, plant in enumerate(PLANTS):
        tag = "lopo-" + re.sub(r"[^a-z0-9]+", "-", plant.lower())
        tr0, _, _ = lopo_split(0, plant)                                # training photographs of the other seven plants
        best = choose(name, tag, tr0, 777 + pi)
        for seed in (0, 1):
            tr, cal, te = lopo_split(seed, plant)
            st = materialise(name, tag, seed, best, tr, dict(pool=cal, test=te))
            rows.append(dict(model=name, run=tag, seed=seed, setting=best, status=st))
        say(f"== {name} {plant}: setting {best}")
        pd.DataFrame(rows).to_csv(OUT / "reselect_summary.csv", index=False)
for name in ORDER:                                                     # similar data: seeds 1 and 2 (seed 0 was already clean)
    for seed in (0, 1, 2):
        tr, pool = photo_split(seed)
        best = choose(name, f"photo-s{seed}", tr, 777) if seed else str(np.load(OLD / f"{name}__photo__s0.npz")["setting"])
        st = materialise(name, "photo", seed, best, tr, dict(pool=pool))
        rows.append(dict(model=name, run="photo", seed=seed, setting=best, status=st)); say(f"== {name} photo s{seed}: setting {best} ({st})")
        pd.DataFrame(rows).to_csv(OUT / "reselect_summary.csv", index=False)
say("ALL DONE")
