"""The 5 s windows of the first DCLDE experiment (Phase 2, step 7): the same audio for EfficientNet and Perch 2.0.

Rules (README, "DCLDE 2027: task, labels and splits"):
* killer whale: a window centred on each kept killer whale annotation
* other event: centred on each kept humpback / other biological / abiotic annotation; dropped if the window
  overlaps any killer whale annotation (uncertain ones too)
* background: 5 s at least MARGIN_S away from every annotation of the file (all classes, dropped ones too), only
  from deployments where killer whale calls are fully annotated
* balance within each deployment: as many negatives as positives. Other events first (an equal share per type
  where they outnumber the positives), background fills the rest. If a deployment has too little unannotated
  audio, its killer whale windows are subsampled instead.
* splits, fixed here once so every model sees the same windows:
  - val: about 20 % of each deployment's windows, whole UTC days (a file goes with the day it starts), for the
    leave-one-deployment-out runs
  - ref_split: 70/15/15 by sound file within each deployment, the by-file reference

Outputs: outputs/dclde/windows.csv (one row per window) and D:\\UNI&WORK\\DCLDE\\windows\\waveforms.npy
([n_windows, 160000] float16 at 32 kHz, row order of windows.csv, each window scaled to peak 0.5; both models
normalise the level themselves, the original peak is in the CSV).

With the argument "random": 500 unlabelled windows at random positions of each deployment's files, the audio a new
site provides without any labels; used only for per-site normalisation (src/DCLDE/improve.py).

Run (after src.DCLDE.download):.venv\\Scripts\\python -m src.DCLDE.windows [random]
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
import soxr

from src import config
from src.DCLDE.rules import PROPOSED_SUBSET, SAMPLE_RATE, WINDOW_S, apply_rules, background_ok
from src.DCLDE.summary import load_annotations, load_deployments

MARGIN_S = 1.0
VAL_FRAC = 0.2
REF_FRACS = (0.7, 0.15, 0.15)
N_SAMPLES = int(SAMPLE_RATE * WINDOW_S)
WINDOWS_CSV = config.DCLDE_OUT / "windows.csv"
WAVEFORMS = config.DCLDE_AUDIO_DIR.parent / "windows" / "waveforms.npy"
N_RANDOM = 500
RANDOM_CSV = config.DCLDE_OUT / "random_windows.csv"
RANDOM_WAVEFORMS = WAVEFORMS.with_name("random_waveforms.npy")


def audio_path(dataset: str, soundfile: str):
    return config.DCLDE_AUDIO_DIR / dataset / soundfile


def annotation_windows(a: pd.DataFrame, dur: pd.Series) -> pd.DataFrame:
    """One window per kept annotation; other events that overlap a killer whale call are dropped."""
    w = a[a.label.notna()].copy()
    w["start"] = ((w.FileBeginSec + w.FileEndSec) / 2 - WINDOW_S / 2).clip(lower=0)
    w["start"] = np.minimum(w.start, w.Soundfile.map(dur) - WINDOW_S)
    kw = a.loc[a.ClassSpecies == "KW", ["Soundfile", "FileBeginSec", "FileEndSec"]]
    oth = w[w.label != "KW"].reset_index().merge(kw, on="Soundfile", suffixes=("", "_kw"))
    hit = oth[(oth.FileBeginSec_kw < oth.start + WINDOW_S) & (oth.FileEndSec_kw > oth.start)]["index"].unique()
    print(f"other-event windows dropped because they overlap a killer whale call: {len(hit)}")
    return w.drop(index=hit)


def background_candidates(a: pd.DataFrame, dur: pd.Series) -> pd.DataFrame:
    """Non-overlapping 5 s windows at least MARGIN_S away from every annotation of the file."""
    rows = []
    for (d, f), g in a.groupby(["Dataset", "Soundfile"]):
        t, free = 0.0, []
        for b, e in sorted(zip(g.FileBeginSec - MARGIN_S, g.FileEndSec + MARGIN_S)):
            if b > t:
                free.append((t, b))
            t = max(t, e)
        free.append((t, dur[f]))
        rows += [(d, f, s) for b, e in free for s in np.arange(b, e - WINDOW_S + 1e-6, WINDOW_S)]
    return pd.DataFrame(rows, columns=["Dataset", "Soundfile", "start"])


def equal_share(counts: pd.Series, n: int) -> pd.Series:
    """n split over the types as equally as possible, never more than a type has (smallest types first)."""
    quota, left = {}, n
    for k, (t, c) in enumerate(counts.sort_values().items()):
        quota[t] = min(c, left // (len(counts) - k))
        left -= quota[t]
    return pd.Series(quota)


def balance(w: pd.DataFrame, bg: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    parts = []
    for d, g in w.groupby("Dataset"):
        pos, oth, cand = g[g.label == "KW"], g[g.label != "KW"], bg[bg.Dataset == d]
        n = min(len(pos), len(oth) + len(cand))
        if n < len(pos):
            print(f"{d}: only {len(oth) + len(cand)} negative windows possible -> {n} of {len(pos)} killer whale windows")
            pos = pos.sample(n=n, random_state=seed)
        if len(oth) > n:
            q = equal_share(oth.label.value_counts(), n)
            oth = pd.concat([oth[oth.label == t].sample(n=k, random_state=seed) for t, k in q.items()])
        parts += [pos, oth, cand.sample(n=n - len(oth), random_state=seed).assign(label="BG")]
    return pd.concat(parts, ignore_index=True)


def split_groups(w: pd.DataFrame, group: str, fracs, seed: int = config.SEED, tries: int = 500) -> pd.Series:
    """Whole groups (days or files) to parts 0, 1, ... so that each part gets about `fracs` of the killer whale
    and of the other windows: the best of `tries` random orders."""
    g = w.groupby(group).y.agg(pos="sum", n="size")
    g["neg"] = g.n - g.pos
    target = np.asarray(fracs)
    rng = np.random.default_rng(seed)
    best, best_err = None, np.inf
    for _ in range(tries):
        order = rng.permutation(g.index.to_numpy())
        mid = (g.n.loc[order].cumsum() - g.n.loc[order] / 2) / g.n.sum()
        part = pd.Series(np.searchsorted(np.cumsum(target)[:-1], mid.to_numpy()), index=order)
        share = g[["pos", "neg"]].groupby(part).sum().reindex(range(len(target)), fill_value=0) / g[["pos", "neg"]].sum()
        err = np.abs(share.to_numpy() - target[:, None]).sum()
        if err < best_err:
            best, best_err = part, err
    return w[group].map(best)


def make_table(subset=PROPOSED_SUBSET) -> pd.DataFrame:
    a = apply_rules(load_annotations())
    a = a[a.Dataset.isin(subset)]
    files = pd.read_csv(config.DCLDE_OUT / "subset_files.csv")  # what src.DCLDE.download fetched
    files = files[files.dataset.isin(subset)]
    a = a[a.Soundfile.isin(files.file)]
    dur = pd.Series({f: sf.info(str(audio_path(d, f))).duration for d, f in zip(files.dataset, files.file)})
    bg_ok = set(background_ok(load_deployments()))
    bg = background_candidates(a[a.Dataset.isin(bg_ok)], dur)
    w = annotation_windows(a, dur).rename(columns={"Ecotype": "ecotype", "UTC": "utc"})
    w = balance(w, bg)
    w["y"] = (w.label == "KW").astype(int)
    day = a.groupby("Soundfile").UTC.min().dt.date  # a file goes with the day it starts
    w["day"] = w.Soundfile.map(day).astype(str)
    w["val"] = False
    w["ref_split"] = ""
    for d, g in w.groupby("Dataset"):
        w.loc[g.index, "val"] = split_groups(g, "day", (1 - VAL_FRAC, VAL_FRAC)) == 1
        w.loc[g.index, "ref_split"] = split_groups(g, "Soundfile", REF_FRACS).map(dict(enumerate(["train", "val", "test"])))
    w = w.sort_values(["Dataset", "Soundfile", "start"]).reset_index(drop=True)
    w.insert(0, "window", range(len(w)))
    return w[["window", "Dataset", "Soundfile", "start", "label", "y", "ecotype", "utc", "day", "val", "ref_split"]]


def cut(w: pd.DataFrame, out=WAVEFORMS, workers: int = 8) -> np.ndarray:
    """Reads every window from the original file, resamples to 32 kHz (soxr), scales to peak 0.5."""
    out.parent.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(out, mode="w+", dtype=np.float16, shape=(len(w), N_SAMPLES))
    peaks = np.zeros(len(w), dtype=np.float32)

    def one(i):
        r = w.iloc[i]
        with sf.SoundFile(str(audio_path(r.Dataset, r.Soundfile))) as fh:
            fh.seek(int(round(r.start * fh.samplerate)))
            y = fh.read(int(round(WINDOW_S * fh.samplerate)), dtype="float32", always_2d=True)[:, 0]
            y = soxr.resample(y, fh.samplerate, SAMPLE_RATE)
        y = np.pad(y, (0, max(0, N_SAMPLES - len(y))))[:N_SAMPLES]
        peaks[i] = np.abs(y).max()
        X[i] = (0.5 * y / max(peaks[i], 1e-9)).astype(np.float16)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1} windows cut", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, range(len(w))))
    X.flush()
    return peaks


def background_sheet(w: pd.DataFrame, dataset: str = "Cpe_Elz", n: int = 24, seed: int = config.SEED):
    """Spectrograms of random background windows, to look for unannotated killer whale sounds by eye
    (Cape Elizabeth annotated the pulsed calls completely, but not every whistle)."""
    import matplotlib.pyplot as plt

    X = np.load(WAVEFORMS, mmap_mode="r")
    pick = w[(w.Dataset == dataset) & (w.label == "BG")].sample(n=n, random_state=seed)
    fig, axes = plt.subplots(4, 6, figsize=(18, 9), sharex=True, sharey=True)
    for ax, r in zip(axes.flat, pick.itertuples()):
        ax.specgram(X[r.window].astype(np.float32), NFFT=1024, Fs=SAMPLE_RATE, noverlap=512, cmap="magma")
        ax.set_title(f"window {r.window}: {r.Soundfile[:24]} @ {r.start:.0f} s", fontsize=7)
    fig.suptitle(f"{dataset}: {n} random background windows (0-16 kHz, 5 s)")
    fig.tight_layout()
    out = config.DCLDE_OUT / f"background_check_{dataset}.png"
    fig.savefig(out, dpi=110)
    print("saved", out)


def random_table(n: int = N_RANDOM, subset=PROPOSED_SUBSET, seed: int = config.SEED) -> pd.DataFrame:
    """n windows at random positions of each deployment's downloaded files (every second equally likely)."""
    files = pd.read_csv(config.DCLDE_OUT / "subset_files.csv")
    rng, rows = np.random.default_rng(seed), []
    for d, g in files[files.dataset.isin(subset)].groupby("dataset"):
        dur = np.array([sf.info(str(audio_path(d, f))).duration for f in g.file])
        pick = rng.choice(len(g), size=n, p=dur / dur.sum())
        rows.append(pd.DataFrame({"Dataset": d, "Soundfile": g.file.to_numpy()[pick],
                                  "start": rng.uniform(0, dur[pick] - WINDOW_S)}))
    r = pd.concat(rows, ignore_index=True)
    r.insert(0, "window", range(len(r)))
    return r


def cut_random():
    r = random_table()
    r["peak"] = cut(r, out=RANDOM_WAVEFORMS)
    r.to_csv(RANDOM_CSV, index=False)
    print("saved", RANDOM_CSV, "and", RANDOM_WAVEFORMS, r.Dataset.value_counts().to_dict())


def main():
    w = make_table()
    print(pd.crosstab(w.Dataset, w.label, margins=True).to_string())
    print("val share of windows:", w.groupby("Dataset").val.mean().round(3).to_dict())
    print(pd.crosstab(w.Dataset, w.ref_split, normalize="index").round(3).to_string())
    w["peak"] = cut(w)
    w.to_csv(WINDOWS_CSV, index=False)
    print("saved", WINDOWS_CSV, "and", WAVEFORMS, "| silent windows (peak < 1e-6):", int((w.peak < 1e-6).sum()))
    background_sheet(w)


if __name__ == "__main__":
    {"all": main, "random": cut_random}[sys.argv[1] if len(sys.argv) > 1 else "all"]()
