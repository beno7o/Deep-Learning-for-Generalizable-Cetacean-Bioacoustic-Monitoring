"""Perch 2.0 on the DCLDE windows (runs in the .venv-perch environment).

embed: one 1536-d embedding per 5 s window (a window is exactly Perch's input), saved next to waveforms.npy.
embed_sliding: 5 s windows every 2.5 s through every downloaded file of Tekteksen and Strait of Georgia, for the
  annotation-gap check in src/DCLDE/checks.py (saved next to waveforms.npy)
check: do the windows group by deployment or by class? (Phase 2, step 9)
  * nearest neighbours (cosine, windows of the same sound file excluded, since their windows overlap):
    share from the same deployment vs with the same label
  * how well the deployment can be predicted from the embedding within one class (logistic regression,
    5-fold, folds by sound file)
  * UMAP picture coloured by deployment and by label

Usage: .venv-perch\\Scripts\\python -m src.DCLDE.perch [embed|embed_random|embed_sliding|check|plot]
"""
import sys
import time

import numpy as np
import pandas as pd

from src import config
from src.DCLDE.windows import RANDOM_WAVEFORMS, WAVEFORMS, WINDOWS_CSV

EMBEDDINGS = WAVEFORMS.with_name("perch_v2.npy")
RANDOM_EMBEDDINGS = WAVEFORMS.with_name("perch_v2_random.npy")  # unlabelled random windows
SLIDING = ["Tekteksen", "StraitofGeorgia"]  # whole files, for the annotation-gap check
SLIDING_CSV = WAVEFORMS.with_name("sliding_windows.csv")
SLIDING_EMBEDDINGS = WAVEFORMS.with_name("perch_v2_sliding.npy")
SLIDE_HOP_S = 2.5
CHECK_CSV = config.DCLDE_OUT / "embedding_check.csv"
UMAP_PNG = config.DCLDE_OUT / "perch_umap.png"
UMAP_XY = WAVEFORMS.with_name("perch_umap_xy.npy")
BATCH = 32
K = 10


def embed(src=WAVEFORMS, dst=EMBEDDINGS, check: int = 64):
    """One embedding per window. If dst already holds the embeddings of the first windows (the window tables only
    grow: new deployments sort after the old ones), only the new windows are embedded, after re-embedding `check`
    random old windows to make sure they still match."""
    from src.Perch.embed import load_model

    X = np.load(src, mmap_mode="r")
    model = load_model()

    def run(a):
        return np.asarray(model.batch_embed(np.asarray(a, dtype=np.float32)).embeddings).reshape(-1, 1536)

    out, n_old = np.zeros((len(X), 1536), np.float32), 0
    if dst.exists():
        old = np.load(dst)
        if len(old) <= len(X):
            idx = np.sort(np.random.default_rng(0).choice(len(old), min(check, len(old)), replace=False))
            diff = np.abs(np.concatenate([run(X[idx[i:i + BATCH]]) for i in range(0, len(idx), BATCH)]) - old[idx]).max()
            print(f"{len(old)} windows already embedded; largest difference on {len(idx)} re-embedded: {diff:.1e}")
            if diff < 1e-3:
                out[:len(old)], n_old = old, len(old)
    t0 = time.time()
    for i in range(n_old, len(X), BATCH):
        out[i:i + BATCH] = run(X[i:i + BATCH])
        if ((i - n_old) // BATCH) % 25 == 0:
            print(f"{min(i + BATCH, len(X))}/{len(X)} windows, {(time.time() - t0) / 60:.1f} min", flush=True)
    np.save(dst, out)
    print("saved", dst, out.shape)


def file_windows(job):
    """Start times and 5 s windows every SLIDE_HOP_S seconds through one whole file (32 kHz, each scaled to peak 0.5,
    as in waveforms.npy)."""
    import soundfile as sf
    import soxr
    from src.DCLDE.windows import N_SAMPLES, SAMPLE_RATE, audio_path

    y, sr = sf.read(str(audio_path(*job)), dtype="float32", always_2d=True)
    y = soxr.resample(y[:, 0], sr, SAMPLE_RATE).astype(np.float32)
    starts = np.arange(0, len(y) - N_SAMPLES + 1, int(SLIDE_HOP_S * SAMPLE_RATE))
    X = np.stack([y[t:t + N_SAMPLES] for t in starts])
    return starts / SAMPLE_RATE, 0.5 * X / np.maximum(np.abs(X).max(axis=1, keepdims=True), 1e-9)


def embed_sliding(deployments=SLIDING, ahead: int = 3):
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from src.Perch.embed import load_model

    files = pd.read_csv(config.DCLDE_OUT / "subset_files.csv")
    jobs = [tuple(j) for j in files.loc[files.dataset.isin(deployments), ["dataset", "file"]].to_numpy()]
    model, rows, out = load_model(), [], []
    with ThreadPoolExecutor(ahead) as ex:
        queue = deque(ex.submit(file_windows, j) for j in jobs[:ahead])  # a file's windows take ~76 MB
        for k, job in enumerate(jobs):
            starts, X = queue.popleft().result()
            if k + ahead < len(jobs):
                queue.append(ex.submit(file_windows, jobs[k + ahead]))
            out += [np.asarray(model.batch_embed(X[i:i + BATCH]).embeddings).reshape(-1, 1536)
                    for i in range(0, len(X), BATCH)]
            rows += [(*job, t) for t in starts]
            if (k + 1) % 10 == 0:
                print(f"{k + 1}/{len(jobs)} files, {len(rows)} windows", flush=True)
    np.save(SLIDING_EMBEDDINGS, np.concatenate(out))
    pd.DataFrame(rows, columns=["Dataset", "Soundfile", "start"]).to_csv(SLIDING_CSV, index=False)
    print("saved", SLIDING_EMBEDDINGS, len(rows))


def neighbours(E: np.ndarray, files: np.ndarray, k: int = K) -> np.ndarray:
    """Indices of the k nearest windows (cosine) from other sound files."""
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    idx = np.zeros((len(E), k), int)
    for i in range(0, len(E), 1000):
        s = E[i:i + 1000] @ E.T
        s[files[i:i + 1000, None] == files[None, :]] = -np.inf
        idx[i:i + 1000] = np.argpartition(-s, k, axis=1)[:, :k]
    return idx


def check():
    import matplotlib.pyplot as plt
    import umap
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    w = pd.read_csv(WINDOWS_CSV)
    E = np.load(EMBEDDINGS)
    nb = neighbours(E, w.Soundfile.to_numpy())
    dep, lab, y = w.Dataset.to_numpy(), w.label.to_numpy(), w.y.to_numpy()
    rows = []
    for name, v in [("deployment", dep), ("killer whale or not", y), ("label (5 types)", lab)]:
        same = (v[nb] == v[:, None]).mean()
        chance = (pd.Series(v).value_counts(normalize=True) ** 2).sum()
        rows.append({"check": f"{K} nearest windows (other files): same {name}", "value": same, "chance": chance})
    for cls, m in [("killer whale windows", y == 1), ("other windows", y == 0)]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        acc = cross_val_score(clf, E[m], dep[m], groups=w.Soundfile[m], cv=GroupKFold(5)).mean()
        rows.append({"check": f"deployment predicted from the embedding, {cls} (5-fold by file)", "value": acc,
                     "chance": pd.Series(dep[m]).value_counts(normalize=True).max()})
    res = pd.DataFrame(rows).round(3)
    res.to_csv(CHECK_CSV, index=False)
    print(res.to_string(index=False))

    xy = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=config.SEED).fit_transform(E)
    np.save(UMAP_XY, xy)
    plot_umap(w, xy)


# default categorical palette (dataviz skill), assigned in a fixed order
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
GROUPS = {
    "deployment": ("Dataset", {"BarkleyCanyon": "Barkley Canyon", "LimeKiln": "Lime Kiln", "Cpe_Elz": "Cape Elizabeth",
                               "StraitofGeorgia": "Strait of Georgia", "Tekteksen": "Tekteksen"}),
    "label": ("label", {"KW": "killer whale", "BG": "background", "HW": "humpback", "UndBio": "other biological",
                        "AB": "abiotic"}),
}


def plot_umap(w: pd.DataFrame, xy: np.ndarray):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (title, (col, names)) in zip(axes, GROUPS.items()):
        for color, (key, name) in sorted(zip(PALETTE, names.items()), key=lambda c: -(w[col] == c[1][0]).sum()):
            m = (w[col] == key).to_numpy()  # largest group drawn first, so small groups stay visible
            ax.scatter(xy[m, 0], xy[m, 1], s=3, alpha=0.6, color=color, linewidths=0, label=f"{name} ({m.sum():,})")
        handles, labels = ax.get_legend_handles_labels()
        order = [labels.index(next(l for l in labels if l.startswith(n + " ("))) for n in names.values()]
        ax.legend([handles[i] for i in order], [labels[i] for i in order], markerscale=5, fontsize=9, frameon=False)
        ax.set_title(f"Perch 2.0 embeddings (UMAP), coloured by {title}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#d0d0d0")
    fig.tight_layout()
    fig.savefig(UMAP_PNG, dpi=130)
    print("saved", UMAP_PNG)


if __name__ == "__main__":
    {"embed": embed, "check": check, "embed_random": lambda: embed(RANDOM_WAVEFORMS, RANDOM_EMBEDDINGS),
     "embed_sliding": embed_sliding,
     "plot": lambda: plot_umap(pd.read_csv(WINDOWS_CSV), np.load(UMAP_XY))}[sys.argv[1]]()
