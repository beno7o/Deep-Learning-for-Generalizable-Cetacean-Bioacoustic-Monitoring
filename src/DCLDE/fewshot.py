"""A few labels from a new deployment: which ones, how few, does the rest help, and EfficientNet too? (Phase 2)

Same folds and test windows as src/DCLDE/improve.py: tested on the held-out deployment's other days (about 80 %);
labelled windows come from its validation days (the "pool"). Perch 2.0 embeddings are site-normalised throughout.
1. select: which windows to label. A budget of n windows (10, 20, 40, 100) from the pool, chosen
   - at random,
   - the n that the other deployments' classifier scores highest ("top"),
   - half of them top, half random,
   - the n whose score from that classifier is closest to 0.5 ("uncertain"),
   - one per k-means cluster of the pool's embeddings ("diverse", needs no classifier),
   then a logistic regression on the labelled windows alone (if they are all one class: the other deployments'
   classifier), and for random / top + random / diverse also one trained on the labelled windows together with the
   other deployments' windows (alpha 1, as in 2.). Twice: from the pool as it is (half killer whale) and from pools
   where killer whale windows are rare (10 %, closer to a real recording; 5 random subsamples).
2. source: can the other deployments' data help? The same k killer whale + k other windows as improve.py
   (k = 5, 20; 5 draws), with the other deployments' windows added at a total weight of alpha x the local windows'
   (alpha = 0: local windows only; the local windows and C stay the same), and the average of the rankings of the
   local-only and the other deployments' classifier.
3. effnet: EfficientNet-B0 trained on the other deployments (experiment.py's seed-42 model, retrained only if it
   was not kept), then
   - BatchNorm statistics re-estimated on the new deployment's 500 random unlabelled windows (AdaBN, no labels),
   - fine-tuned on the same k + k local windows (30 epochs; no validation, there is none with so few labels),
   - control: trained from the ImageNet weights on the local windows alone (30 epochs).

Outputs (outputs/dclde/): fewshot_select.csv, fewshot_source.csv, fewshot_watkins.csv,
fewshot_effnet.csv (+ _history.csv if retrained), fewshot_select.png
Run: .venv\\Scripts\\python -m src.DCLDE.fewshot select|source|watkins|effnet|plot
"""
import copy
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.DCLDE.experiment import NAMES, OUT, best_threshold, folds
from src.DCLDE.improve import DRAWS, draw_shots, fit_lr, load, site_normalise
from src.DCLDE.windows import RANDOM_CSV, RANDOM_WAVEFORMS, WAVEFORMS, WINDOWS_CSV

BUDGETS = (10, 20, 40, 100)
STRATEGIES = ("random", "top", "top + random", "uncertain", "diverse")
RARE = 0.1
K_SHOTS = (5, 20)
WITH_SOURCE = ("random", "top + random", "diverse")  # in select: also trained with the other deployments' windows
ALPHAS = (0, 0.1, 0.3, 1, 3)
EPOCHS = 30


def setup():
    """Site-normalised embeddings and, per held-out deployment: pool, test days, C and the other deployments'
    classifier (improve.py's "Perch + site norm")."""
    w, E, r, R = load()
    y = w.y.to_numpy()
    En = site_normalise(E, w.Dataset.to_numpy(), R, r.Dataset.to_numpy())
    sites = {}
    for name, (tr, va, te) in folds(w).items():
        if name != "by_file":
            f, c, pv = fit_lr(En, y, tr, va)
            sites[name.removeprefix("test_")] = {"tr": tr, "pool": te & w.val.to_numpy(), "test": te & ~w.val.to_numpy(),
                                                  "c": c, "src": f(En), "thr": best_threshold(y[va], pv)}
    return w, y, En, sites


def local_lr(En, y, idx, c, weight=None):
    """Logistic regression on the given windows; None if they are all one class."""
    if len(np.unique(y[idx])) < 2:
        return None
    return LogisticRegression(C=c, max_iter=5000, class_weight="balanced").fit(En[idx], y[idx], sample_weight=weight)


def choose(strategy, pool, n, src, En, rng):
    """n window indices from the pool (index array)."""
    if strategy == "random":
        return rng.choice(pool, n, replace=False)
    order = pool[np.argsort(-src[pool], kind="stable")]
    if strategy == "top":
        return order[:n]
    if strategy == "top + random":
        return np.concatenate([order[:n // 2], rng.choice(order[n // 2:], n - n // 2, replace=False)])
    if strategy == "uncertain":
        return pool[np.argsort(np.abs(src[pool] - 0.5), kind="stable")[:n]]
    km = KMeans(n, n_init=1, random_state=int(rng.integers(2**31))).fit(En[pool])  # diverse
    return pool[np.unique(km.transform(En[pool]).argmin(0))]


def run_select():
    w, y, En, sites = setup()
    rows = []
    for d, s in sites.items():
        test, full, tr = s["test"], np.where(s["pool"])[0], np.where(s["tr"])[0]
        rows.append({"site": d, "pool": "-", "budget": 0, "strategy": "no labels (other deployments)", "training": "-",
                     "pr_auc": average_precision_score(y[test], s["src"][test])})
        for pool_name in ("half killer whale", "10 % killer whale"):
            for draw in range(DRAWS):
                rng = np.random.default_rng(draw)
                pool = full
                if pool_name != "half killer whale":
                    kw, neg = full[y[full] == 1], full[y[full] == 0]
                    pool = np.sort(np.concatenate([neg, rng.choice(kw, round(RARE / (1 - RARE) * len(neg)), replace=False)]))
                for n in BUDGETS:
                    for strategy in STRATEGIES:
                        if strategy in ("top", "uncertain") and pool is full and draw > 0:
                            continue  # same pool, no randomness: one run is enough
                        idx = choose(strategy, pool, n, s["src"], En, rng)
                        clf = local_lr(En, y, idx, s["c"])
                        p = clf.predict_proba(En[test])[:, 1] if clf else s["src"][test]
                        row = {"site": d, "pool": pool_name, "budget": n, "strategy": strategy, "draw": draw,
                               "kw_labelled": int(y[idx].sum()), "one_class": clf is None}
                        rows.append({**row, "training": "local only", "pr_auc": average_precision_score(y[test], p)})
                        if strategy in WITH_SOURCE:  # the labelled windows weigh as much as all the others (alpha 1)
                            weight = np.concatenate([np.ones(len(idx)), np.full(len(tr), len(idx) / len(tr))])
                            p = local_lr(En, y, np.concatenate([idx, tr]), s["c"], weight).predict_proba(En[test])[:, 1]
                            rows.append({**row, "training": "+ other deployments", "one_class": False,
                                         "pr_auc": average_precision_score(y[test], p)})
            print(d, pool_name, "done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "fewshot_select.csv", index=False)
    print(res.groupby(["training", "pool", "strategy", "budget"]).agg(pr_auc=("pr_auc", "mean"), worst_site=(
        "pr_auc", lambda v: v.groupby(res.site).mean().min()), kw=("kw_labelled", "mean"),
        one_class=("one_class", "mean")).round(3).to_string())


def run_source():
    w, y, En, sites = setup()
    rows = []
    for d, s in sites.items():
        test, tr = s["test"], np.where(s["tr"])[0]
        for k in K_SHOTS:
            for draw in range(DRAWS):
                shots = draw_shots(w, s["pool"], k, np.random.default_rng(1000 * k + draw))
                for a in ALPHAS:
                    idx = np.concatenate([shots, tr]) if a else shots
                    weight = np.concatenate([np.ones(len(shots)), np.full(len(tr), a * len(shots) / len(tr))]) if a else None
                    p = local_lr(En, y, idx, s["c"], weight).predict_proba(En[test])[:, 1]
                    p0 = p if a == 0 else p0
                    rows.append({"site": d, "k": k, "draw": draw, "model": f"alpha {a}",
                                 "pr_auc": average_precision_score(y[test], p)})
                ens = rankdata(p0) + rankdata(s["src"][test])
                rows.append({"site": d, "k": k, "draw": draw, "model": "rank average: local-only + other deployments",
                             "pr_auc": average_precision_score(y[test], ens)})
        print(d, "done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "fewshot_source.csv", index=False)
    print(res.pivot_table(index=["k", "model"], columns="site", values="pr_auc").round(3).to_string())


def watkins():
    """Watkins Perch 2.0 embeddings (first 5 s of each clip, standardised with all Watkins clips, the same way as a
    deployment) and which clips are dolphins / killer whales. Used locally only, never redistributed."""
    from src import config

    z = np.load(config.DATA_ROOT / "Embeddings" / "perch_v2" / "embeddings.npz", allow_pickle=True)
    cat, Wt = z["category"].astype(str), z["emb_first"]
    return (Wt - Wt.mean(0)) / (Wt.std(0) + 1e-6), np.char.find(cat, "Dolphin") >= 0, cat == "KillerWhale"


def fit_with_extra(En, y, tr, va, We, ye):
    """fit_lr on the training windows plus extra clips We (labels ye): the extra negatives together weigh as much as
    the training negatives, the extra positives as much as the training positives."""
    X, yy = np.concatenate([En, We]), np.concatenate([y, ye])
    trm, vam = np.concatenate([tr, np.ones(len(ye), bool)]), np.concatenate([va, np.zeros(len(ye), bool)])
    n_pos, n_neg = (y[tr] == 1).sum(), (y[tr] == 0).sum()
    extra_w = np.where(ye == 1, n_pos / max(ye.sum(), 1), n_neg / max((ye == 0).sum(), 1))
    return fit_lr(X, yy, trm, vam, weight=np.concatenate([np.ones(tr.sum()), extra_w]))


def run_watkins():
    """No labels from the new deployment, but the negative type its training lacks: Watkins dolphin clips as extra
    negatives; second variant: Watkins killer whale clips as extra positives too."""
    from src.DCLDE.experiment import scores

    w, E, r, R = load()
    y = w.y.to_numpy()
    En = site_normalise(E, w.Dataset.to_numpy(), R, r.Dataset.to_numpy())
    Wt, dolphin, kw = watkins()
    print(f"Watkins: {dolphin.sum()} dolphin clips, {kw.sum()} killer whale clips")
    rows = []
    for name, (tr, va, te) in folds(w).items():
        if name == "by_file":
            continue
        d, test = name.removeprefix("test_"), te & ~w.val.to_numpy()
        for variant, extra in [("Perch + site norm", None), ("+ Watkins dolphins as negatives", dolphin),
                               ("+ Watkins dolphins and killer whales", dolphin | kw)]:
            if extra is None:
                f, c, pv = fit_lr(En, y, tr, va)
            else:
                f, c, pv = fit_with_extra(En, y, tr, va, Wt[extra], kw[extra].astype(int))
            p, thr = f(En), best_threshold(y[va], pv)
            other_bio = test & (w.label == "UndBio").to_numpy()
            rows.append({"site": d, "model": variant, "C": c, **{k: v for k, v in scores(y[test], p[test], thr).items()
                                                                 if k in ("pr_auc", "f1", "precision", "recall")},
                         "other_bio_called_kw": (p[other_bio] >= thr).mean() if other_bio.any() else np.nan})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "fewshot_watkins.csv", index=False)
    print(res.round(3).to_string())


# ---------------- EfficientNet ----------------
def adabn(model, S, device, batch: int = 50):
    """Copy of the model with its BatchNorm statistics re-estimated on S (no labels, nothing else changes)."""
    import torch

    m = copy.deepcopy(model).eval()
    bns = [x for x in m.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # plain average over all batches
        bn.train()  # only the BatchNorm layers: dropout and stochastic depth stay off
    with torch.no_grad():
        for i in range(0, len(S), batch):
            m(S[i:i + batch].to(device).float())
    return m.eval()


def finetune(model, S, y, idx, device, seed: int, epochs: int = EPOCHS, lr: float = 1e-4, wd: float = 1e-2):
    """Copy of the model trained on the windows idx (balanced k + k) for a fixed number of epochs."""
    import torch

    from src.EfficientNet.train import set_seed

    set_seed(seed)
    m = copy.deepcopy(model).train()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    crit = torch.nn.CrossEntropyLoss()
    idx, yt, g = torch.from_numpy(idx), torch.from_numpy(y), torch.Generator().manual_seed(seed)
    batch = min(16, len(idx))
    for _ in range(epochs):
        perm = idx[torch.randperm(len(idx), generator=g)]
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss = crit(m(S[b.to(S.device)].to(device).float()), yt[b].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return m


def run_effnet(seed: int = 42):
    import torch

    from src.DCLDE.experiment import log_mel, predict, spectrograms, train_effnet, zscore
    from src.EfficientNet.model import get_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    w = pd.read_csv(WINDOWS_CSV)
    y = w.y.to_numpy()
    S = spectrograms(device).to(device)
    r = pd.read_csv(RANDOM_CSV)
    Sr = torch.cat([zscore(s).half() for s in log_mel(np.load(RANDOM_WAVEFORMS, mmap_mode="r"), device)])
    rows, out = [], OUT / "fewshot_effnet.csv"
    for name, (tr, va, te) in folds(w).items():
        if name == "by_file":
            continue
        d = name.removeprefix("test_")
        pool, test = te & w.val.to_numpy(), te & ~w.val.to_numpy()

        def add(model, label, k=0, draw=0):
            rows.append({"site": d, "model": label, "k": k, "draw": draw,
                         "pr_auc": average_precision_score(y[test], predict(model, S, test, device))})
            print(f"{d} | {label} | draw {draw}: {rows[-1]['pr_auc']:.3f}", flush=True)

        kept = WAVEFORMS.with_name(f"effnet_{name}_seed{seed}.pt")  # experiment.py's model
        if kept.exists():
            base = get_model("efficientnet", 2).to(device)
            base.load_state_dict(torch.load(kept, map_location=device))
        else:
            base, _, _ = train_effnet(S, y, tr, va, seed, device, name, OUT / "fewshot_effnet_history.csv")
        add(base, "EfficientNet (other deployments)")
        add(adabn(base, Sr[torch.from_numpy((r.Dataset == d).to_numpy()).to(device)], device),
            "EfficientNet + AdaBN (no labels)")
        for k in K_SHOTS:
            for draw in range(DRAWS):
                shots = draw_shots(w, pool, k, np.random.default_rng(1000 * k + draw))
                add(finetune(base, S, y, shots, device, seed), f"EfficientNet fine-tuned on {k} local windows per class",
                    k, draw)
                add(finetune(get_model("efficientnet", 2).to(device), S, y, shots, device, seed),
                    f"EfficientNet trained only on {k} local windows per class", k, draw)
        pd.DataFrame(rows).to_csv(out, index=False)  # after every fold
    print(pd.DataFrame(rows).pivot_table(index="model", columns="site", values="pr_auc").round(3).to_string())


# ---------------- figure ----------------
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # default categorical palette, fixed order
SHOWN = {"random": "random", "top": "highest scores", "top + random": "half highest, half random",
         "uncertain": "scores closest to 0.5", "diverse": "one per k-means cluster"}


def plot():
    """PR-AUC against the number of labelled windows, per way of choosing them (mean over deployments and draws).
    Solid: trained on the labelled windows alone; dashed: together with the other deployments' windows."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    res = pd.read_csv(OUT / "fewshot_select.csv")
    base = res[res.budget == 0].pr_auc.mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, pool in zip(axes, ("half killer whale", "10 % killer whale")):
        r = res[res.pool == pool]
        for color, strategy in zip(PALETTE, STRATEGIES):
            for training, style in (("local only", "-"), ("+ other deployments", "--")):
                g = r[(r.strategy == strategy) & (r.training == training)]
                if g.empty:
                    continue
                m = g.groupby(["budget", "site"]).pr_auc.mean().groupby("budget").mean()
                ax.plot(range(len(m)), m.to_numpy(), color=color, linewidth=2, linestyle=style, marker="o",
                        markersize=5, markeredgecolor="white", markeredgewidth=1,
                        label=SHOWN[strategy] if style == "-" else None)
        ax.axhline(base, color="#666666", linewidth=1, linestyle=":", label="no labels (other deployments)")
        ax.set_xticks(range(len(BUDGETS)), [str(b) for b in BUDGETS])
        ax.set_xlabel("labelled windows from the new deployment", fontsize=9)
        ax.set_title(f"pool: {pool}", fontsize=10)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("PR-AUC on the deployment's other days")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([], [], color="#333333", linewidth=2), Line2D([], [], color="#333333", linewidth=2, linestyle="--")]
    labels += ["trained on the labelled windows alone", "together with the other deployments' windows"]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"Which windows to label in a new deployment (Perch 2.0, mean of the {res.site.nunique()} held-out "
                 "deployments)", fontsize=10)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(OUT / "fewshot_select.png", dpi=130, bbox_inches="tight")
    print("saved", OUT / "fewshot_select.png")

if __name__ == "__main__":
    {"select": run_select, "source": run_source, "watkins": run_watkins, "effnet": run_effnet,
     "plot": plot}[sys.argv[1]]()
