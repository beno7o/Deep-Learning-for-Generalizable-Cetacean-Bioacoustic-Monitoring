"""First DCLDE experiment (Phase 2, steps 8-9): killer whale vs everything else, EfficientNet vs Perch 2.0.

Windows and splits come from src/DCLDE/windows.py, so both models see exactly the same audio.
Folds:
* test_<deployment>: leave one deployment out. Train on the training days of the other deployments, pick the
  checkpoint / C and the threshold on their validation days, test on the whole held-out deployment.
* by_file: the reference (cascade paper's protocol): all deployments, 70/15/15 by sound file.
Models:
* Perch 2.0 (frozen) + logistic regression (standardised, balanced), C chosen on validation PR-AUC
* EfficientNet-B0 with the Watkins recipe 05 (AdamW lr 1e-4, wd 1e-2, batch 16, max 15 epochs, patience 4;
  checkpoint, early stopping and LR schedule on validation PR-AUC), log-mel 128 x 313 (n_fft 1024, hop 512,
  per-window z-score), 3 seeds
Threshold: the one with the best F1 on validation, so test F1 shows whether it transfers to a new deployment.

Outputs (outputs/dclde/): preds_<model>.csv (test probability per window), effnet_history.csv,
results.csv (per model, split, deployment, seed), by_type.csv (share called killer whale per label / ecotype),
results_pr_auc.png, top_false_positives_<model>_<deployment>.png (spectrograms to check by eye)
effnet_sitenorm: EfficientNet with each deployment's mean log-mel spectrum subtracted first (held-out folds only;
preds_effnet_sitenorm.csv, compared in src/DCLDE/improve.py)
The seed-42 models of the held-out folds are kept next to waveforms.npy (effnet_<fold>_seed42.pt) for fewshot.py.
Run: .venv\\Scripts\\python -m src.DCLDE.experiment perch|effnet|effnet_sitenorm|report
"""
import copy
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src import config
from src.DCLDE.windows import RANDOM_CSV, RANDOM_WAVEFORMS, WAVEFORMS, WINDOWS_CSV

SEEDS = (42, 43, 44)
C_GRID = (0.001, 0.01, 0.1, 1.0)
OUT = config.DCLDE_OUT
NAMES = {"BarkleyCanyon": "Barkley Canyon", "LimeKiln": "Lime Kiln", "Cpe_Elz": "Cape Elizabeth",
         "StraitofGeorgia": "Strait of Georgia", "Tekteksen": "Tekteksen"}
MODELS = {"effnet": "EfficientNet-B0", "perch": "Perch 2.0 + LR"}


def folds(w: pd.DataFrame) -> dict:
    """fold name -> (train, val, test) boolean masks."""
    f = {}
    for d in sorted(w.Dataset.unique()):
        rest = w.Dataset != d
        f[f"test_{d}"] = (rest & ~w.val, rest & w.val, ~rest)
    f["by_file"] = (w.ref_split == "train", w.ref_split == "val", w.ref_split == "test")
    return {k: tuple(m.to_numpy() for m in v) for k, v in f.items()}


def best_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(thr[np.argmax(f1[:-1])])


def scores(y, p, thr) -> dict:
    pred = p >= thr
    tp, fp, fn = (pred & (y == 1)).sum(), (pred & (y == 0)).sum(), (~pred & (y == 1)).sum()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    pc, rc, _ = precision_recall_curve(y, p)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "f1": 2 * prec * rec / max(prec + rec, 1e-9), "precision": prec, "recall": rec,
            "f1_best_threshold": (2 * pc * rc / np.maximum(pc + rc, 1e-9)).max(), "threshold": thr}


# ---------------- Perch 2.0 + logistic regression ----------------
def run_perch():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    w = pd.read_csv(WINDOWS_CSV)
    E, y = np.load(WAVEFORMS.with_name("perch_v2.npy")), w.y.to_numpy()
    out = []
    for name, (tr, va, te) in folds(w).items():
        sc = StandardScaler().fit(E[tr])
        fits = []
        for C in C_GRID:
            clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(sc.transform(E[tr]), y[tr])
            pv = clf.predict_proba(sc.transform(E[va]))[:, 1]
            fits.append((average_precision_score(y[va], pv), C, clf, pv))
        ap, C, clf, pv = max(fits, key=lambda f: f[0])
        pt = clf.predict_proba(sc.transform(E[te]))[:, 1]
        out.append(pd.DataFrame({"window": w.window[te], "fold": name, "seed": 0, "prob": pt,
                                 "threshold": best_threshold(y[va], pv), "C": C, "val_pr_auc": ap}))
        print(f"{name}: C {C}, val PR-AUC {ap:.3f}, test PR-AUC {average_precision_score(y[te], pt):.3f}", flush=True)
    pd.concat(out).to_csv(OUT / "preds_perch.csv", index=False)


# ---------------- EfficientNet-B0 ----------------
def log_mel(X, device: str, batch: int = 256):
    """Log-mel [B, 1, 128, 313] of waveforms X [N, 160000] (32 kHz), batch by batch; not yet z-scored."""
    import torch
    import torchaudio

    mel = torchaudio.transforms.MelSpectrogram(sample_rate=32_000, n_fft=1024, hop_length=512, n_mels=128,
                                               f_max=16_000).to(device)
    to_db = torchaudio.transforms.AmplitudeToDB(top_db=80)  # [B, 1, F, T]: the 80 dB floor is per window
    for i in range(0, len(X), batch):
        yield to_db(mel(torch.from_numpy(np.asarray(X[i:i + batch], dtype=np.float32)).to(device).unsqueeze(1)))


def zscore(s):
    """Per-window z-score of a log-mel batch."""
    return (s - s.mean((2, 3), keepdim=True)) / (s.std((2, 3), keepdim=True) + 1e-6)


def spectrograms(device: str, site_norm: bool = False):
    """Log-mel of every window: [N, 1, 128, 313] float16 on the CPU (z-scored per window).

    site_norm: first subtract the deployment's mean log-mel spectrum (per mel band, from its 500 random unlabelled
    windows), which removes the site's own noise floor and constant tones; no labels of any site are used.
    """
    import torch

    if site_norm:
        r = pd.read_csv(RANDOM_CSV)
        prof = torch.cat([s.mean(3) for s in log_mel(np.load(RANDOM_WAVEFORMS, mmap_mode="r"), device)])  # [Nr, 1, F]
        site = {d: prof[torch.from_numpy((r.Dataset == d).to_numpy()).to(device)].mean(0) for d in r.Dataset.unique()}
        dep = pd.read_csv(WINDOWS_CSV).Dataset.to_numpy()
    out = []
    for k, s in enumerate(log_mel(np.load(WAVEFORMS, mmap_mode="r"), device)):
        if site_norm:
            s = s - torch.stack([site[d] for d in dep[k * 256:k * 256 + len(s)]]).unsqueeze(-1)
        out.append(zscore(s).half().cpu())
    return torch.cat(out)


def predict(model, S, mask, device, batch: int = 128) -> np.ndarray:
    import torch

    model.eval()
    idx = torch.from_numpy(np.where(mask)[0])
    out = []
    with torch.no_grad():  # float32: float16 inference overflowed (NaN) on a few windows
        for i in range(0, len(idx), batch):
            out.append(torch.softmax(model(S[idx[i:i + batch].to(S.device)].to(device).float()).float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def train_effnet(S, y, tr, va, seed, device, fold, history=OUT / "effnet_history.csv", max_epochs=15, patience=4,
                 batch=16, lr=1e-4, wd=1e-2):
    import torch

    from src.EfficientNet.model import get_model, get_weighted_criterion
    from src.EfficientNet.train import set_seed

    set_seed(seed)
    model = get_model("efficientnet", 2).to(device)
    crit = get_weighted_criterion(y[tr], 2, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    torch.backends.cudnn.benchmark = True
    tr_idx, yt, g = np.where(tr)[0], torch.from_numpy(y), torch.Generator().manual_seed(seed)
    best, best_ap, best_epoch, bad, hist = None, -1.0, 0, 0, []
    for epoch in range(1, max_epochs + 1):
        t0, model, losses = time.time(), model.train(), []
        perm = torch.from_numpy(tr_idx[torch.randperm(len(tr_idx), generator=g).numpy()])
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            with torch.autocast("cuda", enabled=device == "cuda"):
                loss = crit(model(S[b.to(S.device)].to(device).float()), yt[b].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        ap = average_precision_score(y[va], predict(model, S, va, device))
        sched.step(ap)
        hist.append({"fold": fold, "seed": seed, "epoch": epoch, "train_loss": np.mean(losses), "val_pr_auc": ap,
                     "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0})
        print(f"  epoch {epoch}: train loss {np.mean(losses):.4f} | val PR-AUC {ap:.4f} | {time.time() - t0:.0f}s", flush=True)
        if ap > best_ap:
            best, best_ap, best_epoch, bad = copy.deepcopy(model.state_dict()), ap, epoch, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)
    pd.DataFrame(hist).to_csv(history, mode="a", index=False, header=not history.exists())
    return model, best_epoch, best_ap


def run_effnet(seeds=SEEDS, site_norm: bool = False):
    """site_norm: the per-site spectrum normalisation variant (held-out deployments only)."""
    tag = "_sitenorm" if site_norm else ""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    w = pd.read_csv(WINDOWS_CSV)
    y = w.y.to_numpy()
    S = spectrograms(device, site_norm).to(device)  # 0.6 GB: kept on the GPU so batches need no CPU gathering
    print(f"spectrograms {tuple(S.shape)} on {device}", flush=True)
    out_csv = OUT / f"preds_effnet{tag}.csv"
    done = set(map(tuple, pd.read_csv(out_csv)[["fold", "seed"]].drop_duplicates().to_numpy())) if out_csv.exists() else set()
    for name, (tr, va, te) in folds(w).items():
        for seed in seeds:
            if (name, seed) in done or (site_norm and name == "by_file"):
                continue
            t0 = time.time()
            print(f"{name} seed {seed}: train {tr.sum()} val {va.sum()} test {te.sum()}", flush=True)
            model, epoch, ap = train_effnet(S, y, tr, va, seed, device, name, OUT / f"effnet{tag}_history.csv")
            if not site_norm and seed == SEEDS[0] and name != "by_file":  # reused by src/DCLDE/fewshot.py
                torch.save(model.state_dict(), WAVEFORMS.with_name(f"effnet_{name}_seed{seed}.pt"))
            pt = predict(model, S, te, device)
            pd.DataFrame({"window": w.window[te], "fold": name, "seed": seed, "prob": pt,
                          "threshold": best_threshold(y[va], predict(model, S, va, device)),
                          "best_epoch": epoch, "val_pr_auc": ap}).to_csv(
                out_csv, mode="a", index=False, header=not out_csv.exists())
            print(f"{name} seed {seed}: best epoch {epoch}, val PR-AUC {ap:.3f}, test PR-AUC "
                  f"{average_precision_score(y[te], pt):.3f} | {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------- results ----------------
def report():
    w = pd.read_csv(WINDOWS_CSV).set_index("window")
    w["type"] = w.label.where(w.y == 0, "KW " + w.ecotype.fillna("unknown"))
    rows, types = [], []
    for model in MODELS:
        p = pd.read_csv(OUT / f"preds_{model}.csv").join(w, on="window")
        p["called_kw"] = p.prob >= p.threshold
        p["split"] = np.where(p.fold == "by_file", "by file", "held-out deployment")
        for (split, d, seed), h in p.groupby(["split", "Dataset", "seed"]):
            rows.append({"model": model, "split": split, "deployment": d, "seed": seed,
                         **scores(h.y.to_numpy(), h.prob.to_numpy(), h.threshold.iloc[0])})
        t = p.groupby(["split", "Dataset", "type"]).agg(called_kw=("called_kw", "mean"), windows=("called_kw", "size"))
        types.append(t.assign(windows=lambda x: x.windows // p.seed.nunique()).reset_index().assign(model=model))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results.csv", index=False)
    by_type = pd.concat(types)
    by_type.to_csv(OUT / "by_type.csv", index=False)
    cols = ["pr_auc", "roc_auc", "f1", "precision", "recall", "f1_best_threshold"]
    summary = res.groupby(["split", "deployment", "model"])[cols].mean().round(3)
    print(summary.to_string())
    print(by_type.pivot_table(index=["Dataset", "type"], columns=["split", "model"], values="called_kw").round(2).to_string())
    plot(res)
    for model in MODELS:
        false_positive_sheets(model)
    return summary


def false_positive_sheets(model: str = "perch", n: int = 12):
    """The highest-scoring negative windows of each held-out deployment, to look at by eye: real model errors,
    or killer whale sounds the annotators missed?"""
    import matplotlib.pyplot as plt

    w = pd.read_csv(WINDOWS_CSV).set_index("window")
    p = pd.read_csv(OUT / f"preds_{model}.csv")
    p = p[p.fold != "by_file"].groupby("window").prob.mean().to_frame().join(w)  # mean over seeds
    X = np.load(WAVEFORMS, mmap_mode="r")
    for d in NAMES:
        top = p[(p.Dataset == d) & (p.y == 0)].nlargest(n, "prob")
        fig, axes = plt.subplots(2, n // 2, figsize=(3 * n // 2, 5.5), sharex=True, sharey=True)
        for ax, (i, r) in zip(axes.flat, top.iterrows()):
            ax.specgram(X[i].astype(np.float32), NFFT=1024, Fs=32_000, noverlap=768, cmap="magma")
            ax.set_ylim(0, 16_000)
            ax.set_title(f"window {i}: {r.label}, p = {r.prob:.2f}", fontsize=8)
        fig.suptitle(f"{NAMES[d]} held out: the {n} negative windows {MODELS[model]} scores highest")
        fig.tight_layout()
        fig.savefig(OUT / f"top_false_positives_{model}_{d}.png", dpi=100)
        plt.close(fig)


def plot(res: pd.DataFrame):
    """PR-AUC per deployment: by-file reference (hollow) vs held out (filled), per model."""
    import matplotlib.pyplot as plt

    colors = {"effnet": "#257de0", "perch": "#f47230"}  # default categorical palette, slots 1-2
    m = res.groupby(["model", "split", "deployment"]).pr_auc.agg(["mean", "std"]).reset_index()
    deps = list(NAMES)
    fig, ax = plt.subplots(figsize=(1.6 * len(NAMES) + 2, 4.6))
    for k, (model, off) in enumerate([("effnet", -0.13), ("perch", 0.13)]):
        for i, d in enumerate(deps):
            ref = m[(m.model == model) & (m.split == "by file") & (m.deployment == d)]["mean"].iloc[0]
            held = m[(m.model == model) & (m.split == "held-out deployment") & (m.deployment == d)]["mean"].iloc[0]
            x = i + off
            ax.plot([x, x], [ref, held], color=colors[model], lw=2, zorder=1)
            ax.scatter([x], [ref], s=60, facecolor="white", edgecolor=colors[model], lw=2, zorder=2,
                       label=f"{MODELS[model]}, by-file reference" if i == 0 else None)
            ax.scatter([x], [held], s=60, color=colors[model], edgecolor="white", lw=1.5, zorder=3,
                       label=f"{MODELS[model]}, deployment held out" if i == 0 else None)
            ax.annotate(f"{held:.2f}", (x, held), textcoords="offset points", xytext=(0, -14), ha="center",
                        fontsize=8, color="#333333")
    ax.set_xticks(range(len(deps)), [f"{NAMES[d]}\n(test deployment)" for d in deps])
    ax.set_ylabel("PR-AUC (killer whale vs rest)")
    ax.set_ylim(min(0.5, m["mean"].min() - 0.08), 1.02)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("Killer whale detection: same deployments (by file) vs an unseen deployment", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "results_pr_auc.png", dpi=150, bbox_inches="tight")
    print("saved", OUT / "results_pr_auc.png")


if __name__ == "__main__":
    {"perch": run_perch, "effnet": run_effnet, "effnet_sitenorm": lambda: run_effnet(site_norm=True),
     "report": report}[sys.argv[1]]()
