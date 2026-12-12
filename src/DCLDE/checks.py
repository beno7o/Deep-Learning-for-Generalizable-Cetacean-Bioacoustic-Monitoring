"""How sure are the DCLDE numbers, and are the top "false positives" missing labels? Five checks (Phase 2).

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
3. timing: do the killer whale annotations sit on the sound? For up to 1,000 annotated calls per deployment, the
   energy in 1-12 kHz above each frequency's median in the surrounding audio, averaged over the annotated span, with
   the span shifted by -20..+20 s. If the times are right, the average peaks at 0 s, both early and late in the files
   (a wrong sample rate or clock would shift the peak or make it drift along the file).
4. gaps: where does calling go on without annotations? Perch 2.0 + LR, trained on the other deployments as in
   experiment.py, along every Tekteksen and Strait of Georgia file (5 s windows every 2.5 s, src.DCLDE.perch
   embed_sliding): which windows it calls killer whale (validation threshold), with and without an annotated call,
   and per file after its last annotated call. Files where the calling goes on (checked by eye) are GAP_FILES; their
   background windows after the last annotation are left out to see how much they cost.
5. freq: how high do the kept killer whale annotations reach? Per deployment, the median top of the annotation
   boxes (HighFreqHz) and the share of boxes that end below 1.6 kHz. Cape Elizabeth's boxes carry no usable
   frequencies (top at 60 Hz).

Outputs (outputs/dclde/): ci.csv, ci_diff.csv, missing_labels.csv, missing_labels_summary.csv, missing_labels.png,
annotation_timing.csv, annotation_timing_summary.csv, annotation_timing.png, annotation_gaps.csv,
annotation_gaps_summary.csv, annotation_gaps.png, annotation_freq.csv
Run: .venv\\Scripts\\python -m src.DCLDE.checks ci|labels|timing|gaps|freq
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from src.DCLDE.experiment import NAMES, OUT, folds
from src.DCLDE.fewshot import fit_with_extra, local_lr, watkins
from src.DCLDE.improve import DRAWS, draw_shots, fit_lr, load, site_normalise
from src.DCLDE.rules import SAMPLE_RATE, WINDOW_S
from src.DCLDE.scaling import PALETTE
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


# ---------------- do the annotation times line up with the sound? ----------------
SHIFTS = np.round(np.arange(-20, 20.001, 0.1), 1)
CONTEXT_S, READ_MAX_S, N_CALLS = 25.0, 360.0, 1000


def excess_db(y, nfft: int = 512, hop: int = 320, band=(1_000, 12_000)):
    """Per 10 ms frame of y (32 kHz): mean dB above each frequency's median over y (1-12 kHz; below-median parts
    count as 0), and the frame centres in seconds."""
    from numpy.lib.stride_tricks import sliding_window_view

    f = np.fft.rfftfreq(nfft, 1 / SAMPLE_RATE)
    keep = (f >= band[0]) & (f <= band[1])
    frames, win = sliding_window_view(y, nfft)[::hop], np.hanning(nfft).astype(np.float32)
    L = np.concatenate([10 * np.log10(np.abs(np.fft.rfft(frames[i:i + 4000] * win, axis=1)[:, keep]) ** 2 + 1e-12)
                        for i in range(0, len(frames), 4000)])
    return np.clip(L - np.median(L, axis=0), 0, None).mean(axis=1), (np.arange(len(L)) * hop + nfft / 2) / SAMPLE_RATE


def shifted_energy(job):
    """{annotation index: (its start as a share of the file's length, excess energy in its span shifted by each of
    SHIFTS)}, for the calls of one sound file.
    Calls close together share one read of at most READ_MAX_S seconds (plus CONTEXT_S around each call)."""
    import soundfile as sf
    import soxr
    from src.DCLDE.windows import audio_path

    (d, f), calls = job
    path, out, todo = str(audio_path(d, f)), {}, calls.sort_values("FileBeginSec")
    dur = sf.info(path).duration
    while len(todo):
        lo = max(0.0, todo.FileBeginSec.iloc[0] - CONTEXT_S)
        part = todo[(todo.FileEndSec + CONTEXT_S - lo <= READ_MAX_S) | (todo.index == todo.index[0])]
        hi = min(dur, part.FileEndSec.max() + CONTEXT_S)
        with sf.SoundFile(path) as fh:
            fh.seek(int(lo * fh.samplerate))
            y = fh.read(int((hi - lo) * fh.samplerate), dtype="float32", always_2d=True)[:, 0]
            e, t = excess_db(soxr.resample(y, fh.samplerate, SAMPLE_RATE).astype(np.float32))
        t, cs = t + lo, np.concatenate([[0.0], np.cumsum(e, dtype=np.float64)])
        for i, b, en in zip(part.index, part.FileBeginSec, part.FileEndSec):
            j0, j1 = np.searchsorted(t, b + SHIFTS), np.searchsorted(t, en + SHIFTS)
            j1 = np.maximum(j1, j0 + 1).clip(max=len(e))
            inside = (b + SHIFTS >= t[0]) & (en + SHIFTS <= t[-1])
            with np.errstate(divide="ignore", invalid="ignore"):  # shifts past the read are set to NaN anyway
                out[i] = b / dur, np.where(inside, (cs[j1] - cs[j0.clip(max=len(e) - 1)]) / (j1 - j0), np.nan)
        todo = todo.drop(part.index)
    return out


def run_timing():
    from concurrent.futures import ThreadPoolExecutor
    from src.DCLDE.rules import apply_rules

    a = apply_rules(load_annotations())
    kw = a[(a.label == "KW") & a.Dataset.isin(list(NAMES))]
    kw = pd.concat([g.sample(n=min(N_CALLS, len(g)), random_state=42) for _, g in kw.groupby("Dataset")])
    res = {}
    with ThreadPoolExecutor(8) as ex:
        for out in ex.map(shifted_energy, kw.groupby(["Dataset", "Soundfile"])):
            res.update(out)
    pos = np.array([res[i][0] for i in kw.index])
    S = np.vstack([res[i][1] for i in kw.index])
    rel = S - np.nanmean(S, axis=1, keepdims=True)  # each call: energy relative to its own mean over the shifts
    dep = kw.Dataset.to_numpy()
    curves = pd.DataFrame({d: np.nanmean(rel[dep == d], axis=0) for d in NAMES}, index=pd.Index(SHIFTS, name="shift_s"))
    curves.round(4).to_csv(OUT / "annotation_timing.csv")
    summ = pd.DataFrame({"calls": pd.Series(dep).value_counts(), "peak at (s)": curves.idxmax(),
                         "peak height (dB)": curves.max()})
    for half, m in [("first", pos < 0.5), ("second", pos >= 0.5)]:  # a wrong sample rate would drift along the file
        summ[f"peak at (s), calls in the {half} half of their file"] = pd.Series(
            {d: SHIFTS[np.nanargmax(np.nanmean(rel[(dep == d) & m], axis=0))] for d in NAMES})
    summ = summ.loc[list(NAMES)]
    summ.round(2).to_csv(OUT / "annotation_timing_summary.csv")
    print(summ.round(2).to_string())
    plot_timing(curves, summ.calls)


def plot_timing(curves: pd.DataFrame, calls: pd.Series):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for color, (d, name) in zip(PALETTE, NAMES.items()):
        ax.plot(curves.index, curves[d], color=color, linewidth=2, label=f"{name} ({calls[d]} calls)")
    ax.axvline(0, color="#999999", linewidth=0.8, linestyle="--")
    ax.set_xlim(-10, 10)
    ax.set_xlabel("annotation shifted by (s)")
    ax.set_ylabel("energy in the annotated span (dB),\nrelative to its mean over all shifts")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Do the killer whale annotations sit on the sound? (a peak at 0 s: yes)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "annotation_timing.png", dpi=150)
    print("saved", OUT / "annotation_timing.png")


# ---------------- where does calling go on without annotations? ----------------
# Tekteksen, 11 July 2022: annotated only in the first part of the file, while clear calls go on (annotation_gaps.png)
GAP_FILES = ["ICLISTENHF6156_20220711T150000.000Z_20220711T150459.996Z.flac",
             "ICLISTENHF6156_20220711T150500.000Z_20220711T150959.996Z.flac"]


def run_gaps(top: int = 50):
    from src.DCLDE.perch import SLIDING, SLIDING_CSV, SLIDING_EMBEDDINGS
    from src.DCLDE.rules import apply_rules

    s, SE = pd.read_csv(SLIDING_CSV), np.load(SLIDING_EMBEDDINGS)
    w, E, _, _ = load()
    y, dep, val = w.y.to_numpy(), w.Dataset.to_numpy(), w.val.to_numpy()
    thr = pd.read_csv(OUT / "preds_perch.csv").groupby("fold").threshold.first()
    s["threshold"] = s.Dataset.map(lambda d: thr[f"test_{d}"])
    s["score"] = np.nan
    for d in SLIDING:
        f, _, _ = fit_lr(E, y, (dep != d) & ~val, (dep != d) & val)
        m = (s.Dataset == d).to_numpy()
        s.loc[m, "score"] = f(SE[m])
    s["called"] = s.score >= s.threshold
    kw = apply_rules(load_annotations()).query("ClassSpecies == 'KW'")  # certain or not
    last = kw.groupby("Soundfile").FileEndSec.max()
    s["call_inside"] = s["unannotated"] = False
    for f, g in s.groupby("Soundfile"):
        k = kw[kw.Soundfile == f]
        t0, mid = g.start.to_numpy()[:, None], ((k.FileBeginSec + k.FileEndSec) / 2).to_numpy()
        s.loc[g.index, "call_inside"] = ((mid >= t0) & (mid < t0 + WINDOW_S) & (k.label == "KW").to_numpy()).any(1)
        s.loc[g.index, "unannotated"] = ~((k.FileEndSec.to_numpy() > t0) & (k.FileBeginSec.to_numpy() < t0 + WINDOW_S)).any(1)
    files = s[s.start >= s.Soundfile.map(last)].groupby(["Dataset", "Soundfile"]).called.agg(
        windows_after_last_kw_annotation="size", called_kw="sum").sort_values("called_kw", ascending=False)
    files.insert(0, "last_kw_annotation_s", files.index.get_level_values("Soundfile").map(last).round(1))
    files["share_called"] = (files.called_kw / files.windows_after_last_kw_annotation).round(3)
    files.to_csv(OUT / "annotation_gaps.csv")
    in_gap = w.Soundfile.isin(GAP_FILES) & (w.start >= w.Soundfile.map(last))  # background windows in the gaps
    rows = []
    for d in SLIDING:
        x = s[s.Dataset == d]
        rows.append({"deployment": d, "with an annotated call": x.called[x.call_inside].mean(),
                     "touching no annotation": x.called[x.unannotated].mean(),
                     "touching no annotation, gap files left out":
                         x.called[x.unannotated & ~x.Soundfile.isin(GAP_FILES)].mean()})
    summ = pd.DataFrame(rows).set_index("deployment").add_prefix("share of windows called killer whale: ")
    for model, file in [("EfficientNet", "preds_effnet.csv"), ("Perch", "preds_perch.csv")]:
        p = pd.read_csv(OUT / file).query("fold == 'test_Tekteksen'").merge(w[["window", "y"]], on="window")
        p["in_gap"] = in_gap.to_numpy()[p.window]
        summ.loc["Tekteksen", f"{model}: PR-AUC"] = p.groupby("seed").apply(
            lambda g: average_precision_score(g.y, g.prob)).mean()
        summ.loc["Tekteksen", f"{model}: PR-AUC, gap windows left out"] = p[~p.in_gap].groupby("seed").apply(
            lambda g: average_precision_score(g.y, g.prob)).mean()
        neg = p[p.y == 0].groupby("window").agg(prob=("prob", "mean"), in_gap=("in_gap", "first"))
        summ.loc["Tekteksen", f"{model}: of its top {top} negatives, in the gaps"] = neg.nlargest(top, "prob").in_gap.sum()
    summ.loc["Tekteksen", "background windows in the gaps"] = in_gap.sum()
    summ.T.round(3).to_csv(OUT / "annotation_gaps_summary.csv")
    print(files.head(8).to_string())
    print(summ.T.round(3).to_string())
    plot_gaps(s, kw)


def plot_gaps(s: pd.DataFrame, kw: pd.DataFrame):
    import matplotlib.pyplot as plt
    import soundfile as sf
    from matplotlib import mlab
    import soxr
    from src.DCLDE.windows import audio_path

    fig, axes = plt.subplots(2 * len(GAP_FILES), 1, figsize=(14, 7.5), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1] * len(GAP_FILES)})
    for (ax, bx), f in zip(axes.reshape(-1, 2), GAP_FILES):
        y, sr = sf.read(str(audio_path("Tekteksen", f)), dtype="float32", always_2d=True)
        P, hz, t = mlab.specgram(soxr.resample(y[:, 0], sr, SAMPLE_RATE), NFFT=2048, Fs=SAMPLE_RATE, noverlap=1024)
        L = 10 * np.log10(P[hz <= 6000] + 1e-20)
        ax.imshow(L - np.median(L, axis=1, keepdims=True), origin="lower", aspect="auto", cmap="magma", vmin=0,
                  vmax=15, extent=(t[0], t[-1], 0, 6000))  # dB above each frequency's median: calls stand out
        ax.set_ylabel("kHz")
        ax.set_yticks([0, 2000, 4000, 6000], ["0", "2", "4", "6"])
        k, g = kw[kw.Soundfile == f], s[s.Soundfile == f]
        for b, e in zip(k.FileBeginSec, k.FileEndSec):
            ax.axvspan(b, e, ymin=0.93, ymax=1, color=PALETTE[2])
        bx.plot(g.start + WINDOW_S / 2, g.score, color=PALETTE[0], linewidth=1.5)
        bx.axhline(g.threshold.iloc[0], color="#999999", linewidth=0.8, linestyle="--")
        bx.set_ylim(0, 1)
        bx.set_ylabel("Perch", fontsize=8)
        ax.axvline(k.FileEndSec.max(), color="white", linewidth=1, linestyle=":")
        bx.axvline(k.FileEndSec.max(), color="#999999", linewidth=1, linestyle=":")
        ax.set_title(f"{f[15:30]} UTC: killer whale annotations (green bars) end at the dotted line", fontsize=9)
    axes[-1].set_xlabel("seconds into the 5 min file (bottom strips: Perch + LR score per 5 s window, "
                        "dashed = validation threshold)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "annotation_gaps.png", dpi=110)
    print("saved", OUT / "annotation_gaps.png")


def run_freq():
    a = load_annotations()
    a = a[a.Dataset.isin(list(NAMES)) & (a.ClassSpecies == "KW") & (a.KW_certain != 0)]  # certain (or unmarked)
    r = a.groupby("Dataset").HighFreqHz.agg(calls="size", median_top_hz="median",
                                             share_top_below_1600_hz=lambda f: (f < 1600).mean())
    r.index = r.index.map(NAMES)
    r.round(3).to_csv(OUT / "annotation_freq.csv")
    print(r.round(3).to_string())


if __name__ == "__main__":
    {"ci": run_ci, "labels": run_labels, "timing": run_timing, "gaps": run_gaps, "freq": run_freq}[sys.argv[1]]()
