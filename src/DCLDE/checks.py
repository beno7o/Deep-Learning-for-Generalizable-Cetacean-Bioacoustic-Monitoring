"""How sure are the DCLDE numbers, and are the top "false positives" missing labels? Two checks (Phase 2).

1. ci: 95 % confidence intervals for the held-out PR-AUCs, by resampling whole recording days (1,000 bootstrap
   samples of the days, with replacement). Every model is scored on the same samples, so differences are paired;
   seeds (EfficientNet) and draws (local windows) are averaged inside each sample.
   - first experiment (the whole held-out deployment): EfficientNet vs Perch 2.0
   - first tries (the deployment's other days, as in src/DCLDE/improve.py): per-site normalisation, 5 or 20 local
     windows per class, and the rank average of EfficientNet and Perch (no labels)
   - more training deployments: the first version (three deployments, so two for training; its held-out predictions
     are kept in outputs/dclde/first_version/) against now, on the same windows of the first three deployments
2. labels, without listening: for every negative window, the time to the nearest annotated killer whale call
   (certain or not) of the same deployment, from Annotations.csv. Calls come in bouts, so unannotated killer whale
   calls should sit close to annotated ones; other sounds need not. Shown: the share of negatives called killer
   whale by distance, the top 50 negatives, and the held-out PR-AUC with the negatives near an annotated call
   left out.

Outputs (outputs/dclde/): ci.csv, ci_diff.csv, missing_labels.csv, missing_labels_summary.csv, missing_labels.png
Run: .venv\\Scripts\\python -m src.DCLDE.checks ci|labels
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from src.DCLDE.experiment import NAMES, OUT, folds
from src.DCLDE.fewshot import fit_with_extra, local_lr, watkins
from src.DCLDE.improve import DRAWS, draw_shots, fit_lr, load, site_normalise
from src.DCLDE.rules import WINDOW_S
from src.DCLDE.summary import load_annotations

B = 1000
DIFFS = [("test days", "EfficientNet + site norm", "EfficientNet"),
         ("test days", "Perch + site norm", "Perch"),
         ("test days", "Perch + site norm + Watkins dolphins and killer whales", "Perch + site norm"),
         ("test days", "Perch, only 5 local windows per class", "Perch + 5 local windows per class in training"),
         ("test days", "Perch, only 5 local windows per class", "Perch + site norm"),
         ("test days", "Perch, only 20 local windows per class", "Perch, only 5 local windows per class"),
         ("test days", "Perch, 5 local windows per class + other deployments (alpha 1)",
          "Perch, only 5 local windows per class"),
         ("test days", "Perch, 5 local windows per class + other deployments (alpha 1)", "Perch + site norm"),
         ("test days", "EfficientNet + Perch (rank average)", "EfficientNet"),
         ("test days", "EfficientNet + Perch (rank average)", "Perch"),
         ("all days", "Perch", "EfficientNet"),
         ("all days", "EfficientNet", "EfficientNet, first version (2 training deployments)"),
         ("all days", "Perch", "Perch, first version (2 training deployments)")]
FIRST = OUT / "first_version"  # held-out predictions of the first version (commit 602f633)


def saved(name, te, file, folder=OUT):
    """[seeds, windows of the held-out deployment] from a preds_*.csv."""
    p = pd.read_csv(folder / file)
    return p[p.fold == name].pivot(index="window", columns="seed", values="prob").reindex(np.where(te)[0]).to_numpy().T


def predictions():
    """Per held-out deployment: (its window mask, {model: [runs, its windows]})."""
    w, E, r, R = load()
    y = w.y.to_numpy()
    En = site_normalise(E, w.Dataset.to_numpy(), R, r.Dataset.to_numpy())
    Wt, dolphin, kw = watkins()
    extra = dolphin | kw
    out = {}
    for name, (tr, va, te) in folds(w).items():
        if name == "by_file":
            continue
        P = {"EfficientNet": saved(name, te, "preds_effnet.csv"),
             "EfficientNet + site norm": saved(name, te, "preds_effnet_sitenorm.csv"),
             "Perch": saved(name, te, "preds_perch.csv")}
        for model, file in [("EfficientNet", "preds_effnet.csv"), ("Perch", "preds_perch.csv")]:
            if name in set(pd.read_csv(FIRST / file).fold):
                P[f"{model}, first version (2 training deployments)"] = saved(name, te, file, FIRST)
        f, c, _ = fit_lr(En, y, tr, va)
        P["Perch + site norm"] = f(En[te])[None]
        P["Perch + site norm + Watkins dolphins and killer whales"] = fit_with_extra(
            En, y, tr, va, Wt[extra], kw[extra].astype(int))[0](En[te])[None]
        _, c0, _ = fit_lr(E, y, tr, va)
        pool = te & w.val.to_numpy()
        for k in (5, 20):
            shots = [draw_shots(w, pool, k, np.random.default_rng(1000 * k + draw)) for draw in range(DRAWS)]
            P[f"Perch, only {k} local windows per class"] = np.stack(
                [local_lr(En, y, s, c).predict_proba(En[te])[:, 1] for s in shots])
            if k == 5:  # fewshot.py's alpha 1, then improve.py's "Perch + 5 local windows per class in training"
                trn = np.where(tr)[0]
                P["Perch, 5 local windows per class + other deployments (alpha 1)"] = np.stack([local_lr(
                    En, y, np.concatenate([s, trn]), c, np.concatenate([np.ones(len(s)), np.full(len(trn), len(s) / len(trn))])
                ).predict_proba(En[te])[:, 1] for s in shots])
                runs = []
                for s in shots:
                    trk = tr.copy()
                    trk[s] = True
                    weight = np.where(np.isin(np.arange(len(w)), s), tr.sum() / (2 * k), 1.0)[trk]
                    runs.append(fit_lr(E, y, trk, va, weight=weight, C=c0)[0](E[te]))
                P["Perch + 5 local windows per class in training"] = np.stack(runs)
        P["EfficientNet + Perch (rank average)"] = (rankdata(P["EfficientNet"].mean(0)) + rankdata(P["Perch"][0]))[None]
        out[name.removeprefix("test_")] = (te, P)
        print(name, "predictions done", flush=True)
    return w, y, out


def mean_ap(y, P, idx):
    yy = y[idx]
    if yy.min() == yy.max():
        return np.nan
    return np.mean([average_precision_score(yy, p[idx]) for p in P])


def run_ci():
    w, y, preds = predictions()
    rows, boot = [], {}
    for d, (te, P) in preds.items():
        sub = w[te].reset_index(drop=True)
        yd = y[te]
        for ev, mask in [("all days", np.ones(len(sub), bool)), ("test days", ~sub.val.to_numpy())]:
            days = sub.day[mask].unique()
            by_day = [np.where(mask & (sub.day == x).to_numpy())[0] for x in days]
            rng = np.random.default_rng(0)
            samples = [np.concatenate([by_day[i] for i in rng.integers(0, len(days), len(days))]) for _ in range(B)]
            if ev == "all days":
                models = [m for m in P if m in ("EfficientNet", "Perch") or "first version" in m]
            else:
                models = [m for m in P if "first version" not in m]
            for m in models:
                bs = np.array([mean_ap(yd, P[m], s) for s in samples])
                boot[(d, ev, m)] = bs
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                rows.append({"site": d, "eval": ev, "model": m, "days": len(days), "runs": len(P[m]),
                             "pr_auc": mean_ap(yd, P[m], np.where(mask)[0]), "lo": lo, "hi": hi})
        print(d, "bootstrap done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "ci.csv", index=False)
    diffs = []
    for d in preds:
        for ev, a, b in DIFFS:
            if (d, ev, a) not in boot or (d, ev, b) not in boot:
                continue  # the first version had only the first three deployments
            delta = boot[(d, ev, a)] - boot[(d, ev, b)]
            pa = res[(res.site == d) & (res["eval"] == ev) & (res.model == a)].pr_auc.iloc[0]
            pb = res[(res.site == d) & (res["eval"] == ev) & (res.model == b)].pr_auc.iloc[0]
            lo, hi = np.nanpercentile(delta, [2.5, 97.5])
            diffs.append({"site": d, "eval": ev, "comparison": f"{a} - {b}", "diff": pa - pb, "lo": lo, "hi": hi,
                          "share_samples_above_0": np.nanmean(delta > 0)})
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(OUT / "ci_diff.csv", index=False)
    print(res.round(3).to_string())
    print(diffs.round(3).to_string())


# ---------------- missing labels ----------------
BINS = [0, 60, 600, 3600, np.inf]
BIN_NAMES = ["< 1 min", "1-10 min", "10-60 min", "> 1 h"]


def seconds(t: pd.Series) -> pd.Series:
    return (t - pd.Timestamp(0, tz=t.dt.tz)).dt.total_seconds()


def kw_distance(w: pd.DataFrame) -> np.ndarray:
    """Seconds from each window to the nearest killer whale annotation (any certainty) of its deployment.

    UTC is the call's start time at Barkley Canyon, Lime Kiln, Strait of Georgia and Tekteksen, but the file's start
    time at Cape Elizabeth (one UTC per file); whichever is constant within the files is taken as the file start."""
    a = load_annotations()
    a = a[a.Dataset.isin(list(NAMES))].copy()
    a["t"] = seconds(a.UTC)
    a["call_based"] = a.t - a.FileBeginSec
    spread = a.groupby(["Dataset", "Soundfile"])[["call_based", "t"]].agg(lambda v: v.max() - v.min()).groupby("Dataset").max()
    file_start_is_utc = spread.t < spread.call_based
    print(spread.round(1).assign(file_start_is_utc=file_start_is_utc).to_string())
    a["file_start"] = np.where(a.Dataset.map(file_start_is_utc), a.t, a.call_based)
    a["a0"] = a.file_start + a.FileBeginSec
    s0 = (w.Soundfile.map(a.groupby("Soundfile").file_start.first()) + w.start).to_numpy()
    print("windows without a file start:", np.isnan(s0).sum())
    kw = a[a.ClassSpecies == "KW"]
    dist = np.full(len(w), np.inf)
    for d in NAMES:
        k = kw[kw.Dataset == d]
        a0 = k.a0.to_numpy()
        order = np.argsort(a0)
        a0, a1 = a0[order], (a0 + k.duration_s.to_numpy())[order]
        end = np.maximum.accumulate(a1)  # latest end among the calls that start before
        m = (w.Dataset == d).to_numpy()
        t0, t1 = s0[m], s0[m] + WINDOW_S
        j = np.searchsorted(a0, t1)  # calls [0, j) start before the window ends
        before = np.where(j > 0, np.maximum(0, t0 - end[np.maximum(j - 1, 0)]), np.inf)
        after = np.where(j < len(a0), a0[np.minimum(j, len(a0) - 1)] - t1, np.inf)
        dist[m] = np.minimum(before, after)
    return dist


def run_labels(top: int = 50):
    from src.DCLDE.windows import WINDOWS_CSV

    w = pd.read_csv(WINDOWS_CSV)
    w["dist"] = kw_distance(w)
    w["bin"] = pd.cut(w.dist, BINS, right=False, labels=BIN_NAMES)
    rows, summ = [], []
    for model, file in [("EfficientNet", "preds_effnet.csv"), ("Perch", "preds_perch.csv")]:
        p = pd.read_csv(OUT / file)
        p = p[p.fold != "by_file"].assign(called=lambda x: x.prob >= x.threshold)
        g = p.groupby("window").agg(prob=("prob", "mean"), called=("called", "mean")).join(w, how="left")
        for d in NAMES:
            h = g[g.Dataset == d]
            neg = h[h.y == 0]
            for b, x in neg.groupby("bin", observed=False):
                rows.append({"site": d, "model": model, "distance": b, "negatives": len(x),
                             "called_kw": x.called.mean() if len(x) else np.nan})
            t = neg.nlargest(top, "prob")
            row = {"site": d, "model": model, "negatives": len(neg),
                   "all negatives: within 10 min": (neg.dist < 600).mean(),
                   f"top {top}: within 10 min": (t.dist < 600).mean(),
                   "all negatives: median min": neg.dist.median() / 60, f"top {top}: median min": t.dist.median() / 60,
                   "pr_auc": average_precision_score(h.y, h.prob)}
            for lim, name in [(60, "1 min"), (600, "10 min")]:
                keep = (h.y == 1) | (h.dist >= lim)
                # the remaining negatives weigh more, so the class balance (and the PR-AUC scale) stays the same
                wt = np.where(h.y[keep] == 1, 1.0, len(neg) / max(((h.y == 0) & keep).sum(), 1))
                row[f"pr_auc without negatives < {name}"] = average_precision_score(h.y[keep], h.prob[keep],
                                                                                     sample_weight=wt)
                row[f"negatives < {name}"] = int((~keep).sum())
            summ.append(row)
    res, summ = pd.DataFrame(rows), pd.DataFrame(summ)
    res.to_csv(OUT / "missing_labels.csv", index=False)
    summ.to_csv(OUT / "missing_labels_summary.csv", index=False)
    print(res.pivot_table(index=["site", "distance"], columns="model", values=["negatives", "called_kw"],
                          observed=False).round(2).to_string())
    print(summ.round(3).T.to_string())
    plot_labels(res)


def plot_labels(res: pd.DataFrame):
    import matplotlib.pyplot as plt

    colors = {"EfficientNet": "#257de0", "Perch": "#f47230"}  # as in results_pr_auc.png
    fig, axes = plt.subplots(1, len(NAMES), figsize=(4 * len(NAMES), 4), sharey=True)
    for ax, (d, site) in zip(axes, NAMES.items()):
        r = res[res.site == d]
        for k, (model, off) in enumerate([("EfficientNet", -0.2), ("Perch", 0.2)]):
            v = r[r.model == model].set_index("distance").reindex(BIN_NAMES)
            ax.bar(np.arange(len(BIN_NAMES)) + off, v.called_kw.fillna(0), width=0.38, color=colors[model],
                   label=model if d == list(NAMES)[0] else None)
        n = r[r.model == "Perch"].set_index("distance").reindex(BIN_NAMES).negatives
        ax.set_xticks(range(len(BIN_NAMES)), [f"{b}\n({int(c)} windows)" for b, c in zip(BIN_NAMES, n)], fontsize=8)
        ax.set_title(f"{site} held out", fontsize=10)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("share of negative windows called killer whale")
    fig.supxlabel("time to the nearest annotated killer whale call", fontsize=9)
    fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Are the false positives near annotated killer whale calls? (validation threshold; "
                 "EfficientNet: mean of 3 seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "missing_labels.png", dpi=130, bbox_inches="tight")
    print("saved", OUT / "missing_labels.png")


if __name__ == "__main__":
    {"ci": run_ci, "labels": run_labels}[sys.argv[1]]()
