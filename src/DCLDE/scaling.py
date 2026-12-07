"""How many training deployments does a new deployment need? (Phase 2)

Perch 2.0 + logistic regression, as in experiment.py (raw embeddings, C chosen on the validation days of the training
deployments), trained on every non-empty subset of the other deployments and tested on the whole held-out deployment.
With all four other deployments this is exactly experiment.py's result (preds_perch.csv).

Outputs (outputs/dclde/): training_deployments.csv (one row per held-out deployment and subset),
training_deployments.png
Run: .venv\\Scripts\\python -m src.DCLDE.scaling run|plot
"""
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.DCLDE.experiment import NAMES, OUT
from src.DCLDE.improve import fit_lr
from src.DCLDE.windows import WAVEFORMS, WINDOWS_CSV

CSV = OUT / "training_deployments.csv"


def run():
    w = pd.read_csv(WINDOWS_CSV)
    E, y = np.load(WAVEFORMS.with_name("perch_v2.npy")), w.y.to_numpy()
    dep, val = w.Dataset.to_numpy(), w.val.to_numpy()
    rows = []
    for d in NAMES:
        others = [o for o in NAMES if o != d]
        for k in range(1, len(others) + 1):
            for subset in combinations(others, k):
                inside = np.isin(dep, subset)
                f, c, pv = fit_lr(E, y, inside & ~val, inside & val)
                rows.append({"site": d, "n_training": k, "training": " + ".join(NAMES[s] for s in subset), "C": c,
                             "pr_auc": average_precision_score(y[dep == d], f(E[dep == d]))})
            print(d, k, "done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(CSV, index=False)
    print(res.groupby(["site", "n_training"]).pr_auc.agg(["mean", "min", "max"]).round(3).to_string())
    print(res.loc[res[res.n_training == 1].groupby("site").pr_auc.idxmax()].round(3).to_string())


PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # same order as the deployments in the UMAP


def plot():
    import matplotlib.pyplot as plt

    res = pd.read_csv(CSV)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, (color, (d, name)) in enumerate(zip(PALETTE, NAMES.items())):
        r = res[res.site == d]
        x = r.n_training + (i - 2) * 0.06  # small offsets so the deployments' dots do not hide each other
        ax.scatter(x, r.pr_auc, s=14, color=color, alpha=0.45, linewidths=0)
        m = r.groupby("n_training").pr_auc.mean()
        ax.plot(m.index + (i - 2) * 0.06, m.to_numpy(), color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1, label=f"{name} held out")
    ax.set_xticks(range(1, len(NAMES)), [str(k) for k in range(1, len(NAMES))])
    ax.set_xlabel("number of training deployments (dots: every combination, line: their mean)", fontsize=9)
    ax.set_ylabel("PR-AUC on the held-out deployment")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    ax.set_title("Perch 2.0 + LR on an unseen deployment: more training deployments", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "training_deployments.png", dpi=150, bbox_inches="tight")
    print("saved", OUT / "training_deployments.png")


if __name__ == "__main__":
    {"run": run, "plot": plot}[sys.argv[1]]()
