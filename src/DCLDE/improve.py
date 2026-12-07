"""Can killer whale detection on a new deployment be made more reliable? First, cheap tries (Phase 2).

1. Per-site normalisation, no labels from any site: each deployment's Perch embeddings are standardised with the
   mean and spread of its 500 random unlabelled windows (EfficientNet: `experiment.py effnet_sitenorm`).
2. A few labelled windows from the new site: k killer whale + k other windows (k = 5, 10, 20, 50; 5 random draws)
   from the held-out deployment's validation days,
   a. added to the training data (Perch + logistic regression retrained; the new windows weigh as much in total as
      the training deployments), or
   b. used only to pick the threshold (no retraining; both models).
   Control: a logistic regression on the local windows alone, nothing from the other deployments.
Everything is tested on the held-out deployment's other days (about 80 %), the baselines included.

Outputs (outputs/dclde/): improve_runs.csv (every run), improve_summary.csv, improve_fewshot.png
Run: .venv\\Scripts\\python -m src.DCLDE.improve run|plot
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from src.DCLDE.experiment import C_GRID, NAMES, OUT, best_threshold, folds, scores
from src.DCLDE.windows import RANDOM_CSV, WAVEFORMS, WINDOWS_CSV

K_SHOTS = (5, 10, 20, 50)
DRAWS = 5


def load():
    w = pd.read_csv(WINDOWS_CSV)
    E = np.load(WAVEFORMS.with_name("perch_v2.npy"))
    r = pd.read_csv(RANDOM_CSV)
    R = np.load(WAVEFORMS.with_name("perch_v2_random.npy"))
    return w, E, r, R


def site_normalise(E, dep, R, rdep):
    """Standardise each deployment's embeddings with the mean / std of its random unlabelled windows."""
    out = np.empty_like(E)
    for d in np.unique(dep):
        mu, sd = R[rdep == d].mean(0), R[rdep == d].std(0) + 1e-6
        out[dep == d] = (E[dep == d] - mu) / sd
    return out


def fit_lr(E, y, tr, va, weight=None, C=None):
    """Standardise on train, logistic regression; C chosen on validation PR-AUC unless given."""
    sc = StandardScaler().fit(E[tr])
    fits = []
    for c in ([C] if C else C_GRID):
        clf = LogisticRegression(C=c, max_iter=5000, class_weight="balanced")
        clf.fit(sc.transform(E[tr]), y[tr], sample_weight=weight)
        pv = clf.predict_proba(sc.transform(E[va]))[:, 1]
        fits.append((average_precision_score(y[va], pv), c, clf, pv))
    ap, c, clf, pv = max(fits, key=lambda f: f[0])
    return (lambda X: clf.predict_proba(sc.transform(X))[:, 1]), c, pv


def draw_shots(w, pool, k, rng):
    """k killer whale + k other windows from the pool (boolean mask)."""
    idx = [rng.choice(np.where(pool & (w.y.to_numpy() == c))[0], size=k, replace=False) for c in (1, 0)]
    return np.concatenate(idx)


def held_out_predictions(w):
    """Probability per held-out window for every model variant: {variant: DataFrame(window, seed, prob, threshold)}."""
    out = {}
    for name, file in [("EfficientNet", "preds_effnet.csv"), ("EfficientNet + site norm", "preds_effnet_sitenorm.csv"),
                       ("Perch", "preds_perch.csv")]:
        if not (OUT / file).exists():
            print("missing, skipped:", file)
            continue
        p = pd.read_csv(OUT / file)
        out[name] = p[p.fold != "by_file"][["window", "seed", "prob", "threshold"]]
    return out


def run():
    w, E, r, R = load()
    y, dep = w.y.to_numpy(), w.Dataset.to_numpy()
    En = site_normalise(E, dep, R, r.Dataset.to_numpy())
    preds = held_out_predictions(w)
    rows = []
    for name, (tr, va, te) in folds(w).items():
        if name == "by_file":
            continue
        d = name.removeprefix("test_")
        pool, test = te & w.val.to_numpy(), te & ~w.val.to_numpy()  # local labels only from the validation days
        # 2. Perch with per-site normalisation (no labels): same protocol as the baseline
        f, c, pv = fit_lr(En, y, tr, va)
        p = f(En)
        preds["Perch + site norm"] = pd.concat([preds.get("Perch + site norm", pd.DataFrame()), pd.DataFrame(
            {"window": np.where(te)[0], "seed": 0, "prob": p[te], "threshold": best_threshold(y[va], pv)})])
        # control: only the local windows, nothing from the other deployments (site-normalised embeddings, same C)
        for k in K_SHOTS:
            for draw in range(DRAWS):
                shots = draw_shots(w, pool, k, np.random.default_rng(1000 * k + draw))
                clf = LogisticRegression(C=c, max_iter=5000, class_weight="balanced").fit(En[shots], y[shots])
                rows.append({"site": d, "model": f"Perch + site norm, only {k} local windows per class (no other sites)",
                             "k": k, "draw": draw,
                             "pr_auc": average_precision_score(y[test], clf.predict_proba(En[test])[:, 1])})
        # 3a. a few local windows added to the training data (Perch, raw and site-normalised embeddings)
        for emb_name, X in [("Perch", E), ("Perch + site norm", En)]:
            _, c0, _ = fit_lr(X, y, tr, va)
            for k in K_SHOTS:
                for draw in range(DRAWS):
                    shots = draw_shots(w, pool, k, np.random.default_rng(1000 * k + draw))
                    trk = tr.copy()
                    trk[shots] = True
                    weight = np.where(np.isin(np.arange(len(w)), shots), tr.sum() / (2 * k), 1.0)[trk]
                    fk, _, _ = fit_lr(X, y, trk, va, weight=weight, C=c0)
                    rows.append({"site": d, "model": f"{emb_name} + {k} local windows per class in training",
                                 "k": k, "draw": draw, "pr_auc": average_precision_score(y[test], fk(X[test]))})
    # baselines and 3b. the threshold from k local windows (no retraining)
    for model, p in preds.items():
        p = p.join(w[["Dataset", "y", "val"]], on="window")
        for (d, seed), g in p.groupby(["Dataset", "seed"]):
            g_test, g_pool = g[~g.val], g[g.val]
            yt, pt = g_test.y.to_numpy(), g_test.prob.to_numpy()
            base = scores(yt, pt, g.threshold.iloc[0])
            rows.append({"site": d, "model": model, "seed": seed, "k": 0, "pr_auc": base["pr_auc"], "f1": base["f1"],
                         "f1_best_threshold": base["f1_best_threshold"]})
            for k in K_SHOTS:
                for draw in range(DRAWS):
                    rng = np.random.default_rng(1000 * k + draw)
                    s = pd.concat([g_pool[g_pool.y == c].sample(n=k, random_state=rng) for c in (1, 0)])
                    thr = best_threshold(s.y.to_numpy(), s.prob.to_numpy())
                    rows.append({"site": d, "model": f"{model}, threshold from {k} local windows per class",
                                 "seed": seed, "k": k, "draw": draw, "f1": scores(yt, pt, thr)["f1"]})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "improve_runs.csv", index=False)
    summary = res.groupby(["site", "model"], sort=False)[["pr_auc", "f1", "f1_best_threshold"]].mean().round(3)
    summary.to_csv(OUT / "improve_summary.csv")
    print(summary.to_string())


PALETTE = ["#257de0", "#f47230", "#00b894"]  # default categorical palette (dataviz skill), fixed order


def plot():
    """PR-AUC on the held-out deployment's test days against the number of labelled windows from it."""
    import matplotlib.pyplot as plt

    res = pd.read_csv(OUT / "improve_runs.csv")
    series = [("Perch + local windows in training", "Perch", "Perch + {k} local windows per class in training"),
              ("Perch + site norm + local windows in training", "Perch + site norm",
               "Perch + site norm + {k} local windows per class in training"),
              ("only the local windows, no other deployments", None,
               "Perch + site norm, only {k} local windows per class (no other sites)")]
    fig, axes = plt.subplots(1, len(NAMES), figsize=(4 * len(NAMES), 4.2), sharey=True)
    for ax, (d, site) in zip(axes, NAMES.items()):
        r = res[res.site == d]
        for color, (label, base, name) in zip(PALETTE, series):
            pts = ([(0, r[r.model == base].pr_auc)] if base else []) + \
                  [(i + 1, r[r.model == name.format(k=k)].pr_auc) for i, k in enumerate(K_SHOTS)]
            x = [i for i, _ in pts]
            ax.fill_between(x, [v.min() for _, v in pts], [v.max() for _, v in pts], color=color, alpha=0.15,
                            linewidth=0)
            ax.plot(x, [v.mean() for _, v in pts], color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1, label=label)
        ax.set_title(f"{site} held out", fontsize=10)
        ax.set_xticks(range(len(K_SHOTS) + 1), ["0"] + [str(k) for k in K_SHOTS])
        ax.set_xlabel("labelled windows per class from that deployment", fontsize=9)
        ax.set_ylim(top=1.0)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("PR-AUC on the deployment's other days")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Killer whale detection on an unseen deployment with a few labelled windows from it "
                 "(line: mean of 5 random draws, band: lowest to highest)", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "improve_fewshot.png", dpi=130, bbox_inches="tight")
    print("saved", OUT / "improve_fewshot.png")


if __name__ == "__main__":
    {"run": run, "plot": plot}[sys.argv[1]]()
