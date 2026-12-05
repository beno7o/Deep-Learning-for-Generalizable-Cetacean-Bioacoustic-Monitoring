# Deep Learning for Generalizable Cetacean Bioacoustic Monitoring

Önálló labor project, BME MSc Artificial Intelligence. Supervisor: Dr. Mohammed Al-Radhi.

The project investigates bioacoustic foundation models (Perch 2.0, later AVES) for classifying marine mammal
(mainly whale and dolphin) vocalizations, and how well they generalize to recordings from different datasets, locations, hydrophones and
recording conditions. So far: a clean **EfficientNet baseline** and **Perch 2.0 embeddings + linear probe** on the
**Watkins Marine Mammal Sound Database**, compared on exactly the same splits, and a first **DCLDE 2027** experiment:
killer whale detection on a deployment the model has never seen ([results](#first-dclde-experiment-killer-whale-detection-on-an-unseen-deployment)),
where a few labelled windows from the new deployment fix most of the drop ([first tries](#can-it-be-made-more-reliable-first-tries),
[second round](#second-round-how-sure-are-the-numbers-and-what-else-helps)).

Watkins is a general marine mammal database, so the 44 species are not all cetaceans: 34 are whales, dolphins and
porpoises (13,301 clips), and 10 are other marine mammals (8 seals, walrus and West Indian manatee; 797 clips, ~6 %).
All 44 are kept for now so the results stay comparable to the 2025 setup; the DCLDE work will be cetaceans only.

A dated log of everything done is in [`notes.md`](notes.md).

## Headline result

| Test set | EfficientNet-B0 (fine-tuned spectrogram CNN) | Perch 2.0 (frozen) + logistic regression |
| --- | --- | --- |
| **main**: 44 species, recordings partly seen in training | **acc 0.971 / macro-F1 0.944** | acc 0.941 / macro-F1 0.924 |
| **grouped**: 34 species, **unseen recordings** | acc 0.658 / macro-F1 0.484 ± 0.02 (best tuned, 3 seeds) | **acc 0.722–0.724 / macro-F1 0.543–0.568** |
| **session**: 26 species, **unseen sessions** (neighbouring tapes joined) | acc 0.411 / macro-F1 0.252 ± 0.02 (same recipe, 3 seeds) | **acc 0.514–0.521 / macro-F1 0.380–0.381** |

When test recordings have been partly heard during training, the fine-tuned EfficientNet is slightly better.
**On recordings never heard before, frozen Perch 2.0 embeddings with a simple linear classifier generalize
clearly better**: +6 points accuracy, +0.06–0.08 macro-F1 over the best tuned EfficientNet. With only
**32 clips per species**, Perch (macro-F1 0.51) already beats EfficientNet trained on all ~9,500 clips.
On whole unseen **sessions** (the strictest split) both drop further and Perch's lead grows (0.38 vs 0.25).

![Test accuracy and macro-F1 of all models on both splits](outputs/evaluation/final_comparison.png)

## Status

| Step | State |
| --- | --- |
| Watkins audio recovered, audited against the 2025 dataset | done |
| Cleaning + two splits (44 species clip-level / 34 species by recording) | done |
| Dataset exploration | done |
| EfficientNet: 2025 recipe on both splits + tuning on the grouped split (02b–06) | done |
| Perch 2.0 embeddings, linear probe, few-shot, PCA/UMAP, HDBSCAN | done |
| Perch-Hoplite database + similarity search | done |
| Hoplite active learning | not yet |
| Next ideas: see "Open questions / next steps" | |
| DCLDE 2027: per-deployment summary of the annotations (no audio yet) | done (first version) |
| DCLDE: task, label and split rules (`src/DCLDE/rules.py`) | done |
| Cascade paper (closest work): what is done there, our gap | done |
| Watkins: session-level split check + audio-duration note (Mohammed's tasks 3–4) | done |
| DCLDE: subset Barkley Canyon + Lime Kiln + Cape Elizabeth | chosen, email sent, waiting for Mohammed's OK |
| DCLDE: download the subset audio (732 files, 59.4 GB, `src/DCLDE/download.py`) | done |
| DCLDE: 5 s windows, leave one deployment out, EfficientNet vs Perch 2.0, why it fails | done (first version) |
| DCLDE: first tries to make it more reliable (per-site normalisation, a few local labels, local thresholds) | done (first version) |
| DCLDE: second round (confidence intervals, missing-label check, which windows to label, Watkins clips, EfficientNet with local windows) | done (first version) |

## Folder structure (REPSOL layout)

```
onlab-cetacean/
├── README.md                     # this file: current state, decisions, results
├── notes.md                      # dated log
├── Preprocess.ipynb              # ⭐ clean → splits → spectrograms (run first)
├── Dataset_exploration.ipynb     # EDA of the cleaned dataset
├── Perch_embeddings.ipynb        # Perch 2.0 embeddings of all clean clips (Perch kernel)
├── Models/                       # one notebook per training run
│   ├── EfficientNet_01.ipynb     # main split, 2025 recipe
│   ├── EfficientNet_02.ipynb     # grouped split, 2025 recipe (1 seed)
│   ├── EfficientNet_02b.ipynb    # grouped, 2025 recipe, 3 seeds (reference for tuning)
│   ├── EfficientNet_03.ipynb     # grouped, + lr 1e-4 / weight decay 1e-2
│   ├── EfficientNet_04.ipynb     # grouped, 03 + augmentation
│   ├── EfficientNet_05.ipynb     # grouped, 03 + checkpoint selection on val macro-F1  ⭐ best EfficientNet
│   ├── EfficientNet_06.ipynb     # grouped, 04 + checkpoint selection on val macro-F1
│   ├── Perch2_01.ipynb           # Perch 2.0 linear probe, few-shot, PCA/UMAP, HDBSCAN (Perch kernel)
│   ├── Hoplite_01.ipynb          # Perch-Hoplite database + similarity search (Perch kernel)
│   └── Evaluation.ipynb          # ⭐ final comparison of all runs
├── Models_output/                # checkpoints (*_best_NN.pth, auto-numbered) + training histories
├── outputs/
│   ├── dclde/                    # DCLDE 2027 deployment summary + same-hour overlap check
│   ├── exploration/              # dataset exploration figures
│   ├── evaluation/               # metrics, reports, confusion matrices, per-class F1, predictions,
│   │                             #   experiments.csv (every seed), final_comparison.csv/.png
│   └── perch/                    # Perch figures (PCA/UMAP, few-shot, Perch vs EfficientNet)
└── src/
    ├── config.py                 # all paths + settings (data root, spectrogram params, seed)
    ├── dataset.py                # SpectrogramCSVDataset (split CSV → .norm.pt, RAM cache, random offset)
    ├── dataloaders.py            # train/val/test loaders for one split folder
    ├── augment.py                # random low-pass, SpecAugment, noise
    ├── evaluate.py               # predictions, metrics, saved reports
    ├── plot_analysis.py          # learning curves, confusion matrix, per-class F1
    ├── DCLDE/
    │   ├── deployments.csv       # hand-made deployment table (paper Table 1 + provider sections, bucket sizes)
    │   ├── summary.py            # per-deployment summary of Annotations.csv → outputs/dclde/
    │   ├── rules.py              # task / label / split rules, applied to Annotations.csv
    │   └── download.py           # chosen subset's audio from the public bucket (MD5-checked, resumable)
    ├── EfficientNet/
    │   ├── model.py              # EfficientNet-B0 for 1-channel spectrograms
    │   ├── train.py              # Trainer (2025 recipe by default; every change is a parameter)
    │   └── experiment.py         # run one configuration with seeds 42/43/44 → experiments.csv
    ├── Perch/
    │   ├── embed.py              # Perch 2.0 embeddings via Perch-Hoplite (resumable chunks)
    │   ├── probe.py              # linear probe + few-shot on the embeddings
    │   └── search.py             # Hoplite database + nearest-neighbour search evaluation
    └── preprocess/
        ├── prepare_watkins.py    # unzip download → raw/, build old/index.csv (2025 vs download)
        ├── clean.py              # → Annotations/audio_annotations.csv + excluded.csv
        ├── split.py              # → main + grouped splits
        ├── sessions.py           # → session split (neighbouring tapes joined) + recording vs session comparison
        └── preprocess.py         # → Spectrograms/<category>/<file>.wav.norm.pt
```

Data lives on the external drive (not in git), REPSOL's `Data/` equivalent:

```
D:\UNI&WORK\Watkins\              # config.DATA_ROOT (override with env var WATKINS_ROOT)
├── raw\<species>\<year>\*.wav    # original download, never edited (15,248 files, 9.86 GB)
├── Annotations\
│   ├── audio_annotations.csv     # clean clips, one row each
│   ├── excluded.csv              # every dropped clip + reason
│   ├── train.csv val.csv test.csv split_summary.csv    # main split (44 species)
│   ├── grouped_34\               # grouped split (34 species) + species_left_out.csv
│   └── session\                  # session split (26 species) + species_left_out.csv
├── Spectrograms\<category>\*.norm.pt   # one per clean clip, shared by both splits
├── Embeddings\perch_v2\embeddings.npz  # Perch 2.0: emb_first / emb_mean (14,098 × 1536)
├── Hoplite\watkins_perch_v2\     # Hoplite database (SQLite + USearch index) of the same embeddings
└── old\                          # 2025 metadata + splits, index.csv (reference only)
```

DCLDE 2027 (Phase 2): `Annotations.csv` (50 MB, from the public NOAA/NCEI bucket) in `config.DCLDE_ROOT` (override
with env var `DCLDE_ROOT`). The audio of the chosen subset goes to `D:\UNI&WORK\DCLDE\audio\<Dataset>\` (`config.DCLDE_AUDIO_DIR`,
env var `DCLDE_AUDIO`), downloaded by `src/DCLDE/download.py`; the file list is `outputs/dclde/subset_files.csv`.

## Pipeline

1. `Preprocess.ipynb`: cleaning → splits → spectrograms
2. `Dataset_exploration.ipynb`
3. `Models/EfficientNet_01 … 06.ipynb` (kernel *Python (onlab-cetacean)*)
4. `Perch_embeddings.ipynb`, then `Models/Perch2_01.ipynb` and `Models/Hoplite_01.ipynb` (kernel *Python (onlab-perch, Perch 2.0)*)
5. `Models/Evaluation.ipynb`

Command-line equivalents: `python -m src.preprocess.clean`, `python -m src.preprocess.split`,
`python -m src.preprocess.preprocess`, `python -m src.EfficientNet.train --split main --run EfficientNet_01`,
`.venv-perch\Scripts\python -m src.Perch.embed`.

## Data

**Source.** Watkins Marine Mammal Sound Database, Woods Hole Oceanographic Institution, "all cuts".
The official WHOI site has been offline (maintenance page) for about a year, so the audio comes from an unofficial
archive.org mirror (`watkins-marine-mammal-sound-database-full-cuts`, 6.7 GB zip, 15,248 WAVs, 54 species folders).
WHOI's terms allow personal/academic use but not reposting on third-party sites; this copy is used for academic
work only and is not redistributed. Credit: *Watkins Marine Mammal Sound Database, Woods Hole Oceanographic Institution.*

**Problems found in the 2025 dataset** (Bens-Internship-2025: 44 species, 15,407 rows, 94.7 % test accuracy):
- 299 clips stored under **two species** (two species audible), e.g. long-finned pilot whale + sperm whale.
- **Leakage:** 64 identical files in both train and test; 317 of 321 test recordings also in train.
- 519 clips labelled *White-beaked dolphin* in 2025 are *White-sided dolphin* in the download (cannot be verified
  while WHOI is offline). The 2025 model's main errors were on White-sided dolphin, possibly label noise.

**Cleaning rules** (`src/preprocess/clean.py`; first matching reason is recorded in `excluded.csv`):

| Rule | Action |
| --- | --- |
| 10 rare species not in the 2025 set (1–7 clips each) | drop (`species_not_in_44`) |
| Spelling variants (`Dall'sPorpoise` / `Dall_sPorpoise`) | one name per species (2025 style) |
| Clip had two species in 2025 | drop (`multi_species`) |
| 2025 label ≠ download label | drop (`label_conflict`) |
| Unreadable / empty file | drop (`unreadable`) |
| Shorter than 0.2 s | drop (`too_short`) |
| Byte-identical file under another name | keep one (`duplicate_audio`); drop all if labels differ (`duplicate_conflicting`) |
| Sample rate < 4 kHz or > 96 kHz | keep, flag in `sr_flag` |

Result: 15,248 files → **14,098 clean clips, 44 species, 378 recordings**; 1,151 excluded (label_conflict 535,
multi_species 299, too_short 272, species_not_in_44 31, duplicate_audio 13, no_audio 1). Sample-rate flags:
670 low, 1,874 high.

A *recording* = the first 5 characters of the Watkins filename (year + tape number), e.g. `61025` in `6102500A.wav`.
The first two digits are the year: they match the `raw/<species>/<year>/` folder for all 14,098 clips. A tape
is not always an independent session, see [Are the recordings independent sessions?](#are-the-recordings-independent-sessions).

![Clips and recordings per species after cleaning](outputs/exploration/clips_recordings_per_species.png)

Example spectrograms (one clip per species, `Dataset_exploration.ipynb`):

![Example spectrograms](outputs/exploration/example_spectrograms.png)

## Splits and why there are three

| Split | Species | Method | Sizes (train / val / test) | What it measures |
| --- | --- | --- | --- | --- |
| **main** (`Annotations/`) | 44 | clip-level, stratified 70/15/15, seed 42 (same method as 2025) | 9,868 / 2,115 / 2,115 | recognising species in recordings the model has **partly seen** |
| **grouped** (`Annotations/grouped_34/`) | 34 | by recording: each recording entirely in train, val *or* test (across all species, since some tapes hold several species), ≈70/15/15 per species | 9,502 / 2,102 / 2,057 | recognising species in recordings the model has **never heard** |
| **session** (`Annotations/session/`) | 26 | like grouped, but by session: neighbouring tapes of the same year that hold the same species are joined (see below) | 8,402 / 2,159 / 1,744 | recognising species in **sessions** the model has never heard |

**Why the main split keeps all 44 species:** comparability with the 2025 work and with most Watkins papers, which
also split by clip, and every species keeps enough clips.

**Why a second, 34-species split:** clips from one recording share far more than the species: often the same
animals, hydrophone, boat noise, tape hiss and sample rate. With a clip-level split the model can score well by
recognising *the recording* instead of *the species*. The project's research question is generalization to new
recordings, so we also need a split where no recording is shared. A species needs at least 3 recordings to be in
train, val and test without sharing one; **10 species have only 1–2 recordings** (Tucuxi, Heaviside's, Dusky,
Dall's porpoise, Leopard seal, Boutu, Southern right whale, Long-beaked common dolphin, Rough-toothed dolphin,
Melon-headed whale), so they are left out of this split only. **The gap between the two results shows how much
a model relies on recognising recordings.**

Caveat: the grouped val/test sets often contain only one recording per species, so per-species results and
validation-based choices are noisy. That is why tuning runs use 3 seeds.

### Are the recordings independent sessions?

Mohammed's task 3 (`src/preprocess/sessions.py`, per species: `outputs/evaluation/session_check.csv`).

- The file name is year + tape + cut (`YYTTTCCC`), and the year prefix matches the `raw/<species>/<year>/` folder
  for all 14,098 clips, so a recording ID is one **tape**.
- But neighbouring tapes of the same year often hold the same species, so they are probably one cruise or session.
  **Session proxy:** tapes of the same year whose numbers differ by ≤ 2 and that share a species are joined (chains
  allowed). 378 tapes → **198 sessions**; 241 tapes have such a neighbour (killer whale: 65 tapes → 15 sessions).
- 26 species keep ≥ 3 sessions (34 kept ≥ 3 tapes), so the session split has 26 species. Also left out: Atlantic
  spotted dolphin, Clymene dolphin, false killer whale, gray whale, harp seal, minke whale, ribbon seal, Weddell seal.

Same models and settings, test macro-F1 (`outputs/evaluation/session_vs_recording.csv`):

| Model | by tape, 34 species | by tape, same 26 species | **by session, 26 species** |
| --- | --- | --- | --- |
| EfficientNet_05 (3 seeds) | 0.484 | 0.515 | **0.252 ± 0.02** |
| Perch 2.0 + LR, first 5 s | 0.543 | 0.577 | **0.380** |
| Perch 2.0 + LR, whole clip | 0.568 | 0.605 | **0.381** |

("Same 26 species" = the tape-split models' per-species F1 averaged over the 26; those models still chose among 34.)

**Conclusion:** the tape-level split was still optimistic, because tapes of one session share animals and
conditions. Split by session, macro-F1 falls by a third (Perch) to a half (EfficientNet). Perch's lead holds and
grows (0.38 vs 0.25), so the main finding stands, and the session split is now the strictest Watkins reference.
The ±2-tape rule is only a proxy (Watkins has no cruise metadata): a few sessions may still be split, or unrelated
tapes joined.

## EfficientNet

**Input:** mel spectrogram, 44 kHz mono, n_fft 1024, hop 512, 128 mels, power → dB, per-clip z-score, first 400
frames (≈4.65 s; shorter clips zero-padded). *Change vs 2025:* fixed n_fft (2025 varied it with clip length).
**Model:** ImageNet EfficientNet-B0, 1 → 3 channels, new head, full fine-tuning.

**2025 recipe (EfficientNet_01/02/02b):** batch 16, AdamW lr 1e-3 wd 1e-4, class-weighted cross-entropy,
ReduceLROnPlateau (×0.5, patience 2), grad clip 1.0, max 10 epochs, early stopping patience 3, best checkpoint =
lowest val loss. Seed 42, mixed precision.

| Run | Split | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| EfficientNet 2025 (old, for reference) | 2025 clip-level, leaky, uncleaned | 0.947 | 0.91 |
| **EfficientNet_01** | main | **0.971** | **0.944** |
| EfficientNet_02 | grouped (seed 42) | 0.606 | 0.436 |

With clean data and the same clip-level split EfficientNet does *better* than in 2025, so the cleaning removed noise
rather than an advantage. But **most of that accuracy depends on having heard the recording before**: split by
recording, accuracy falls to ≈0.61 (mean per-class F1 on the 34 shared species 0.95 → 0.44).

![Per-species F1 of EfficientNet on seen vs unseen recordings](outputs/evaluation/f1_seen_vs_unseen.png)

### Tuning on the grouped split (DL course Labs 3 and 5; one change at a time, 3 seeds each)

Selection rule, fixed in advance: best mean **validation** macro-F1. Test numbers are only reported.

| Run | Change | Val macro-F1 | Test macro-F1 | Test acc | Best epoch |
| --- | --- | --- | --- | --- | --- |
| 02b | 2025 recipe, 3 seeds | 0.251 ± 0.03 | 0.447 ± 0.04 | 0.626 ± 0.07 | 1.7 |
| 03 | lr 1e-3 → 1e-4, weight decay 1e-4 → 1e-2, max 15 epochs / patience 4 | 0.296 ± 0.01 | 0.423 ± 0.04 | 0.577 ± 0.05 | 1.3 |
| 04 | 03 + augmentation (random low-pass, SpecAugment, noise, random time offset) | 0.162 ± 0.02 | 0.259 ± 0.02 | 0.400 ± 0.03 | 1.0 |
| **05** | **03 + checkpoint / early stopping / LR schedule on val macro-F1** | **0.364 ± 0.01** | **0.484 ± 0.02** | **0.658 ± 0.01** | 9.7 |
| 06 | 04 + checkpoint selection on val macro-F1 | 0.344 ± 0.02 | 0.451 ± 0.05 | 0.668 ± 0.07 | 6.0 |

**What was learned**
- **The key fix was the selection metric.** On unseen recordings the validation *loss* rises from epoch 1 (the model
  becomes over-confident on its mistakes) while validation *accuracy/F1* keep improving. Early stopping on loss
  therefore kept the epoch-1 model (best epoch ≈ 1 in 02b/03/04). Selecting on validation macro-F1 lets training
  continue (best epoch ≈ 10) → **EfficientNet_05: test macro-F1 0.447 → 0.484, and much more stable across seeds.**
- Lower lr + stronger weight decay helped on validation but not clearly on test (within seed noise).
- Augmentation did not help, even with the selection fix (06 < 05 on validation). The random low-pass was meant to
  break the sample-rate shortcut; either the shortcut is not the main problem or the augmentation is too strong.
- Stopped tuning here: more runs on the same small validation set would mostly fit its noise (winner's curse).

## Perch 2.0

**Setup.** Official **Perch v2 CPU model** from Kaggle via **Perch-Hoplite** (`perch_v2_cpu` preset), TensorFlow 2.21
on CPU, native Windows (no WSL2 needed). Hoplite's preprocessing: 32 kHz, 5 s windows (hop 5 s), peak-normalised.
1536-dim embedding per window. All 14,098 clips (21,000 windows) in 54 min. Two clip embeddings:
`first` = first 5 s window (comparable with EfficientNet's first 4.65 s), `mean` = mean of up to 12 windows (paper protocol).

**Classifier (linear probe):** standardise with train statistics, logistic regression with balanced class weights,
C chosen on validation macro-F1 from {0.001 … 10}, test evaluated once.

| Split | Embedding | Accuracy | Precision (macro) | Recall (macro) | Macro F1 | ROC-AUC (ovr) |
| --- | --- | --- | --- | --- | --- | --- |
| main | first | 0.941 | 0.941 | 0.915 | 0.924 | 0.999 |
| main | mean | 0.943 | 0.937 | 0.918 | 0.924 | 0.999 |
| grouped | first | 0.722 | 0.601 | 0.544 | 0.543 | 0.936 |
| grouped | mean | 0.724 | 0.605 | 0.574 | 0.568 | 0.947 |
| session | first | 0.521 | 0.420 | 0.443 | 0.380 | 0.921 |
| session | mean | 0.514 | 0.424 | 0.453 | 0.381 | 0.925 |

**Few-shot** (k clips per species from train, 5 random draws, full test set; as in the Perch 2.0 paper):

| k | grouped macro-F1 | grouped ROC-AUC | main macro-F1 | main ROC-AUC |
| --- | --- | --- | --- | --- |
| 4 | 0.34 | 0.90 | 0.47 | 0.96 |
| 8 | 0.39 | 0.92 | 0.59 | 0.98 |
| 16 | 0.45 | 0.93 | 0.70 | 0.99 |
| 32 | 0.51 | 0.94 | 0.78 | 0.99 |

![Few-shot macro-F1 and ROC-AUC vs clips per species](outputs/perch/few_shot.png)

**What the embedding captures** (`outputs/perch/pca_umap.png`, `outputs/evaluation/perch_hdbscan.csv`)

![PCA and UMAP of Perch 2.0 embeddings, coloured by species and by original sample rate](outputs/perch/pca_umap.png)

- Without labels, UMAP separates several species into clear islands (killer whale, fin whale, sperm whale,
  long-finned pilot whale, pantropical spotted dolphin).
- The large-scale layout also follows the original **sample rate** (low-rate baleen/killer-whale recordings vs
  high-rate dolphin recordings): partly biology, partly equipment.
- **HDBSCAN** (no labels; PCA-50 or UMAP-10): clusters agree with **recordings** about as much as with **species**
  (e.g. PCA-50: NMI species 0.79 vs recording 0.79; UMAP-10: 0.67 vs 0.76). The embedding encodes recording
  conditions as well as calls, which matters for the later unknown-sound clustering.

### Perch-Hoplite similarity search (`Models/Hoplite_01.ipynb`, `src/Perch/search.py`)

The embeddings were loaded into a **Hoplite database** (SQLite + USearch vector index, the format of Hoplite's
agile-modeling notebooks; stored at `D:\UNI&WORK\Watkins\Hoplite\`): deployment = Watkins recording (tape),
recording = clip, window = first 5 s, annotation = species. Every clip is used once as a query (cosine similarity,
the query itself removed).

| Nearest neighbours | same species | from the query's own recording | same species, **other recordings only** |
| --- | --- | --- | --- |
| k = 1, all queries | 0.94 | 0.79 | 0.59 |
| k = 1, mean over the 34 species with ≥ 3 recordings | 0.91 | 0.79 | 0.48 |
| k = 10, mean over the 34 species | 0.75 | 0.58 | 0.38 |

The nearest clip is almost always the same species, **but mostly because it comes from the same recording**.
Restricted to other recordings, precision@1 falls to about 0.5–0.6. Same message as the classifiers and HDBSCAN:
the embedding strongly encodes the recording. For later unknown-sound search on long recordings, results should be
checked across deployments. Not tried yet: Hoplite's active-learning loop (label search results → linear classifier
→ search again).

![Hoplite nearest-neighbour precision, any recording vs other recordings only](outputs/perch/hoplite_search.png)

## Comparison and interpretation

See `Models/Evaluation.ipynb`, `outputs/evaluation/final_comparison.png`.

- **Seen recordings:** fine-tuned EfficientNet ≥ frozen Perch (0.944 vs 0.924 macro-F1).
- **Unseen recordings:** frozen Perch > best tuned EfficientNet (0.543–0.568 vs 0.484 macro-F1; 0.72 vs 0.66 acc),
  with a linear classifier that trains in seconds. This matches the Perch 2.0 paper's claim, now on a test where
  recordings are held out, which the paper did not do.
- **Unseen sessions** (neighbouring tapes joined, 26 species): Perch 0.38 vs EfficientNet 0.25 macro-F1, so the
  gap grows when the split gets stricter (see [Are the recordings independent sessions?](#are-the-recordings-independent-sessions)).
- Per species the picture is mixed: Perch is better on 18 of 34 species; 5 (Perch) and 6 (EfficientNet) species
  get F1 ≈ 0. The two models fail on different species.
- Everything on unseen recordings is far below the seen-recording numbers: generalization to new recording
  conditions, not species recognition per se, is the hard part.
- **Audio duration (Mohammed's task 4):** the median clip is 1.8 s and only 13 % of clips are longer than 4.65 s, so
  EfficientNet (first 4.65 s) and Perch `first` (first 5 s) hear practically the same audio: **EfficientNet vs Perch
  `first` (0.484 vs 0.543) is the like-for-like comparison.** Perch `mean` averages all 5 s windows of a clip, so on
  the 13 % of longer clips it hears more audio than EfficientNet; its 0.568 is not a like-for-like number.

![Per-species F1 on unseen recordings: Perch 2.0 vs EfficientNet_05](outputs/evaluation/per_class_f1_perch_vs_effnet05.png)

## DCLDE 2027: task, labels and splits (Phase 2)

The first DCLDE experiment, following Mohammed's suggestions: a simple task, careful labels, and test data from a
deployment the model has never seen. The rules are applied in code by `src/DCLDE/rules.py`
(per-deployment counts after the rules: `outputs/dclde/after_rules.csv`).

**Task:** killer whale vs everything else. Each negative keeps its type (humpback / other biological / abiotic /
background) for the error analysis.

**Labels**

- **Positive:** a killer whale annotation with `KW_certain = 1` (ONC leaves the field empty but included no uncertain
  calls, so those count as certain). Clicks were not annotated consistently, so the class means killer whale calls
  and whistles.
- **Negative, other event:** an annotated humpback, other biological or abiotic sound with start and end times.
- **Negative, background:** a 5 s stretch of unannotated audio that overlaps no annotation at all, **only** from
  deployments where killer whale calls are fully annotated (`kw_labels = complete` in `src/DCLDE/deployments.csv`).
  Never from the DFO deployments, where only detector-found calls are labelled.
- **Dropped:** uncertain killer whale calls (841), Orcasound's whole-file labels without times (668), zero-length
  boxes (23), boxes entirely above 16 kHz (18, not visible at 32 kHz).

**Windows:** 5 s at 32 kHz centred on each kept annotation, the same audio for EfficientNet (log-mel) and Perch 2.0.
An other-event window that also contains a killer whale annotation is dropped. Within each deployment there are as
many negative as positive windows: annotated other events first (subsampled by type where they outnumber the
positives), background windows fill the rest. This way the deployment itself cannot predict the label.

**Splits**

- **Main: leave one deployment out.** Train on two deployments, test on the third, rotate. Deployments that recorded
  the same encounters count as one (Haro Strait N + S, see `outputs/dclde/kw_hour_overlap.csv`).
- **Validation:** about 20 % of the UTC days of each training deployment, whole days only, so one encounter never sits
  on both sides. Checkpoint and threshold are chosen there, never on the test deployment.
- **Reference:** the three deployments pooled and split 70/15/15 by sound file, the cascade paper's protocol. The gap
  between this and the main split is the result, like clip-level vs recording-level on Watkins.

**Metrics:** per held-out deployment: PR-AUC and ROC-AUC (no threshold needed), F1 at the threshold picked on
validation (does it transfer to a new site?), and the false-positive rate per negative type. EfficientNet with three
seeds.

**Closest work: the cascade paper** ([Ruiz et al. 2026, arXiv 2609.01792](https://arxiv.org/abs/2609.01792)), Mohammed's task 5.

- *Done there:* a ResNet-18 detector (killer whale / other biological / non-biological) followed by an ecotype
  classifier, 3 s windows at 24 kHz, all DCLDE deployments pooled and split 70/15/15 **by sound file**: detection
  macro-F1 0.960, ecotypes 0.958. Perch 2.0 + logistic regression is compared only for ecotypes (0.933). They use the
  same three annotation filters as our first three rules and drop the same total, 1,532 annotations.
- *Their own warning sign:* at a new site (Puget Sound, private data) the DCLDE-trained detector's killer whale
  precision fell to 0.28 (F1 0.405; 0.96 on the DCLDE test). Fine-tuning with expert-verified local detections raised
  F1 to 0.755. They also say their ecotype confidence threshold has to be recalibrated for each new deployment.
- *Our gap:* (1) no DCLDE result on a held-out deployment and no per-site results: we train on some deployments and
  test on an unseen one, on public data; (2) Perch 2.0 is not compared for detection or under deployment shift: we
  compare EfficientNet and Perch 2.0 per held-out deployment; (3) two thirds of their non-biological windows (133,060 of
  200,000) come from another corpus (Cook Inlet), so "non-biological" partly means "recorded elsewhere". We take
  background only from fully annotated deployments and balance the negatives within each deployment.

**Chosen subset after the rules** (sent to Mohammed for his OK; the experiment starts meanwhile because of the deadline):

| Deployment | Killer whale | Humpback | Other bio | Abiotic | Files | Days (with killer whale) |
| --- | --- | --- | --- | --- | --- | --- |
| Barkley Canyon (ONC) | 948 | 881 | 877 (dolphins) | 0 | 1,233 | 47 (14) |
| Lime Kiln (SMRU) | 1,261 | 140 | 94 | 91 | 148 | 10 (9) |
| Cape Elizabeth (SIO) | 2,012 | 100 | 0 | 47 | 46 | 34 (34) |

Lime Kiln and Cape Elizabeth have few annotated other events, so background windows matter there. Cape Elizabeth's
whistles are only partly annotated, so its background windows may contain killer whale whistles: they are reported
separately, and a sample of their spectrograms is checked first.

**Audio downloaded** (`outputs/dclde/subset_files.csv`, MD5-checked): every file with a kept annotation from Lime
Kiln (145 files, 4.4 GB) and Cape Elizabeth (46, 24.0 GB); from Barkley Canyon the 441 files with killer whale or
other biological calls plus 100 random humpback-only files (31.1 GB). Barkley's other 692 humpback-only files
(about one call each, 40 GB) were not downloaded, so Barkley's negatives are 174 humpback and 774 other biological
(dolphin) windows. Lime Kiln and Cape Elizabeth sample rates confirmed from the file headers: 250 kHz (Table 1 of the
paper says 150) and 200 kHz; Barkley Canyon 64 kHz.

## First DCLDE experiment: killer whale detection on an unseen deployment

`src/DCLDE/windows.py` (7,790 windows: Barkley Canyon 1,896, Lime Kiln 1,870, Cape Elizabeth 4,024; Lime Kiln has too
little unannotated audio, so 935 of its 1,261 killer whale windows are used), `src/DCLDE/experiment.py`,
`src/DCLDE/perch.py`. Results: `outputs/dclde/results.csv`, `by_type.csv`, `embedding_check.csv`.

Test PR-AUC (killer whale vs rest; 0.5 = chance), EfficientNet mean of 3 seeds:

| Test deployment | EfficientNet, by file | Perch, by file | EfficientNet, **held out** | Perch, **held out** |
| --- | --- | --- | --- | --- |
| Barkley Canyon | 0.998 | 0.996 | **0.64** | **0.51** |
| Lime Kiln | 0.990 | 0.983 | **0.73** | **0.84** |
| Cape Elizabeth | 0.984 | 0.979 | **0.81** | **0.81** |

![PR-AUC by file vs held-out deployment](outputs/dclde/results_pr_auc.png)

**Why it fails**
- **Validation gives no warning:** validation PR-AUC (other days of the training deployments) is 0.98-0.99 in every fold.
- **Negative types the model never saw:** with Barkley held out, the training negatives are 83 % background and 3 %
  other biological, while Barkley's negatives are 82 % dolphins. 76 % (EfficientNet) / 81 % (Perch) of Barkley's
  dolphin windows are called killer whale. Cape Elizabeth's HARP self-noise (abiotic): 71 % for both.
- **Thresholds do not transfer:** EfficientNet with Lime Kiln held out keeps precision 0.79 but recall falls to 0.30
  (F1 0.43 at the validation threshold, 0.71 with the best test threshold).
- **The embedding encodes the site:** for Perch 2.0, 98 % of a window's 10 nearest windows (other files) come from the
  same deployment (chance 38 %), and the deployment is predicted from one embedding with 99.9 % accuracy even within
  killer whale windows; UMAP shows one island per site (`outputs/dclde/perch_umap.png`).
- **Part of the "errors" are probably missing labels:** by eye, most top-scoring false positives at Cape Elizabeth
  and Lime Kiln contain harmonic call contours like killer whale calls (`top_false_positives_*.png`), so precision
  there is underestimated; at Barkley they are real errors (dolphin whistles and clicks). Checked without
  listening in the [second round](#second-round-how-sure-are-the-numbers-and-what-else-helps): partly confirmed.
- Neither model is consistently better under the shift (EfficientNet better on Barkley, Perch on Lime Kiln).

### Can it be made more reliable? First tries

`src/DCLDE/improve.py`; results in `outputs/dclde/improve_summary.csv` (every run: `improve_runs.csv`). Everything
here is tested on the held-out deployment's **other days** (about 80 % of its windows). The labelled windows come from
its validation days, so the baselines differ a little from the table above.

| PR-AUC on the held-out deployment | Barkley Canyon | Lime Kiln | Cape Elizabeth |
| --- | --- | --- | --- |
| EfficientNet | 0.61 | 0.75 | 0.79 |
| EfficientNet + per-site normalisation | 0.65 | 0.87 | 0.73 |
| Perch | 0.48 | 0.83 | 0.79 |
| Perch + per-site normalisation | 0.56 | 0.87 | 0.78 |
| Perch + 5 labelled windows per class from the deployment, added to training | 0.91 | 0.90 | 0.89 |
| Perch, trained **only** on those 5 windows per class (no other deployments) | **0.93** | **0.96** | **0.90** |
| Perch, trained only on 20 windows per class | 0.93 | 0.97 | 0.94 |

![PR-AUC with a few labelled windows from the held-out deployment](outputs/dclde/improve_fewshot.png)

- **Per-site normalisation** (no labels: each deployment's Perch embeddings are standardised with 500 random
  unlabelled windows of that deployment; for EfficientNet their mean log-mel spectrum is subtracted): mixed.
  Beyond day-to-day noise (second round) it helps Perch on Barkley Canyon (+0.08) and Lime Kiln (+0.04) and
  EfficientNet on Lime Kiln (+0.12), but hurts EfficientNet on Cape Elizabeth (−0.07). The gains are far smaller
  than those from a few local labels.
- **A few labelled windows from the new deployment are what works.** 5 killer whale + 5 other windows lift Perch to
  0.89-0.93. A logistic regression on those windows **alone** (Perch embeddings, nothing from the other two
  deployments) is as good or better in all 12 cases (3 deployments × 4 sizes; beyond noise only on Lime Kiln):
  0.90-0.96 with 5 per class, 0.93-0.97 with 20. Adding the local windows to the other deployments' training data
  did not help; the reverse (their data added with a small weight to the local-only classifier) changes the result
  by only about ±0.01 (second round). So what transfers is mainly Perch's embedding, not a classifier trained
  elsewhere. With 5 per class the result depends on which windows are picked (Cape Elizabeth 0.82-0.94 over 5
  draws); from 20 per class every draw is at least 0.92.
- **Threshold from a few local windows** (no retraining) only helps where the ranking is fine but the threshold is
  off: EfficientNet on Lime Kiln, F1 0.40 → 0.62 (5 per class) / 0.69 (50). Elsewhere it barely helps, and with
  only 5 per class it can make F1 worse (Perch on Barkley 0.62 → 0.53); on Barkley the ranking itself is the problem.

### Second round: how sure are the numbers, and what else helps?

`src/DCLDE/checks.py` (confidence intervals, missing labels), `src/DCLDE/fewshot.py` (Watkins clips, which windows
to label, the other deployments' data, EfficientNet with local windows). Same test days as the first tries.

In short: single held-out numbers vary a lot from day to day, so only paired differences are reliable. The top
false positives are partly unannotated calls at Cape Elizabeth, but real errors (dolphins) at Barkley Canyon.
Without local labels, averaging the two models' rankings or adding Watkins clips helps a little. With local labels,
about 20 windows chosen per k-means cluster are enough, and Perch beats EfficientNet fine-tuned on the same windows.

**How sure are the numbers?** 95 % intervals from resampling whole recording days of the held-out deployment
(1,000 times; 28 / 7 / 26 test days, so Lime Kiln's are rough). A single PR-AUC is very uncertain because the days
differ a lot (EfficientNet with Barkley Canyon held out: 0.64, interval 0.31-0.84), so only paired differences (both
scored on the same resampled days) are worth reading. Bold: the interval excludes 0.

| PR-AUC difference (95 % interval) | Barkley Canyon | Lime Kiln | Cape Elizabeth |
| --- | --- | --- | --- |
| Perch − EfficientNet (whole held-out deployment) | **−0.13** (−0.22, −0.04) | +0.11 (−0.02, 0.20) | 0.00 (−0.04, 0.05) |
| Per-site normalisation, Perch | **+0.08** (0.02, 0.12) | **+0.04** (0.01, 0.07) | −0.01 (−0.03, 0.01) |
| Per-site normalisation, EfficientNet | +0.05 (−0.08, 0.11) | **+0.12** (0.04, 0.21) | **−0.07** (−0.13, −0.01) |
| Rank average of EfficientNet and Perch − EfficientNet | **−0.08** (−0.12, −0.02) | **+0.11** (0.06, 0.15) | **+0.04** (0.002, 0.08) |
| Rank average of EfficientNet and Perch − Perch | **+0.05** (0.002, 0.11) | +0.03 (−0.04, 0.14) | **+0.05** (0.02, 0.08) |
| Watkins dolphin + killer whale clips added to training (Perch + site norm) | **+0.09** (0.04, 0.14) | +0.01 (−0.01, 0.06) | +0.03 (−0.04, 0.06) |
| 5 + 5 local windows (local only) − no local labels (Perch + site norm) | **+0.38** (0.14, 0.56) | **+0.09** (0.003, 0.30) | **+0.12** (0.06, 0.16) |
| 20 instead of 5 local windows per class | 0.00 (−0.05, 0.02) | **+0.01** (0.003, 0.02) | **+0.04** (0.02, 0.08) |
| Local only − local windows added to the other deployments' training data | +0.03 (−0.01, 0.10) | **+0.06** (0.01, 0.21) | +0.01 (−0.07, 0.04) |
| Other deployments' data added with a small weight (alpha 1) − local only | +0.01 (−0.02, 0.08) | −0.01 (−0.04, 0.01) | +0.01 (−0.002, 0.06) |

**Are the top "false positives" missing labels?** Checked without listening: the time from each negative window to
the nearest annotated killer whale call of the same deployment (certain or not; calls come in bouts, so missed calls
should sit near annotated ones).

![Share of negative windows called killer whale by time to the nearest annotated call](outputs/dclde/missing_labels.png)

- **Barkley Canyon: real errors.** 898 of its 948 negatives are more than an hour from any killer whale call, and
  67-70 % of them are still called killer whale (the dolphins).
- **Cape Elizabeth: partly missing labels.** All its negatives come from encounter files. Perch calls killer whale
  on 26 % of the negatives within 1 min of a call but on only 12-13 % of those farther away, and the top 50
  negatives of both models sit a median 11-21 s from an annotated call (all negatives: 76 s). Leaving out the
  negatives within 1 min (the rest weighted up to keep the class balance) raises PR-AUC by 0.07 (Perch) and 0.03
  (EfficientNet). EfficientNet, though, also calls killer whale on 40 % of the negatives 10-60 min away, so many
  of its errors there are real.
- **Lime Kiln: EfficientNet's top errors are next to calls, Perch's are not.** EfficientNet's top 50 negatives sit a
  median 9 s from an annotated call (80 % within 10 min; all negatives 49 %), Perch's mostly far away (10 % within
  10 min). Without the negatives within 1 min: EfficientNet +0.05, Perch −0.04.
- Near a call is not proof: such windows can also hold echoes or clicks (killer whale sounds, but not annotated as
  calls).

**No labels from the new deployment**
- **Rank average of EfficientNet and Perch:** better than both on Lime Kiln and Cape Elizabeth, between them on
  Barkley Canyon (table). Mean over the three deployments 0.74 (EfficientNet 0.72, Perch 0.70).
- **The missing negative type from another corpus:** Watkins dolphin clips (4,839; Perch embedding of their first
  5 s) added as negatives, together weighing as much as the training negatives: Barkley Canyon 0.56 → 0.59, the
  others ±0.01. With Watkins' 2,644 killer whale clips added as positives too: Barkley Canyon 0.56 → **0.65**
  (beyond noise; its dolphins called killer whale 81 % → 56 %), Lime Kiln 0.87 → 0.89, Cape Elizabeth
  0.78 → 0.81. Data from another corpus helps where the training lacks a sound type, but far less than a few local
  labels.
- **EfficientNet with its BatchNorm statistics re-estimated on the new deployment's 500 unlabelled random windows
  (AdaBN, one seed):** like per-site normalisation, it helps on Lime Kiln (0.74 → 0.87) but not elsewhere
  (Barkley Canyon 0.59 → 0.54, Cape Elizabeth 0.82 → 0.81).

**A few labels from the new deployment**

![Which windows to label in a new deployment](outputs/dclde/fewshot_select.png)

- **Which windows:** one window per k-means cluster of the new deployment's Perch embeddings (needs no classifier)
  is the best choice at every budget: 10 windows give 0.94 (at random 0.92). From a pool where only 10 % are killer
  whale (closer to a real recording) it gives 0.90 with 10 windows (at random 0.88, and a quarter of the random
  draws have no killer whale at all). Taking the highest-scoring or the most uncertain windows is worse with few
  labels (they are often all one class).
- **How few:** about 20 labelled windows (per k-means cluster or at random) give 0.92-0.95 on average over the three
  deployments; 100 give 0.94-0.96.
- **The other deployments' data:** added with a total weight of 0.1-1 × the local windows', it changes PR-AUC by
  −0.01 to +0.01 (table: not beyond noise); with 3 × it starts to hurt (Lime Kiln −0.03).
- **EfficientNet fine-tuned on the same local windows** (starting from the model trained on the other deployments;
  30 epochs, one seed): 0.83 / 0.92 / 0.86 with 5 per class and 0.88 / 0.94 / 0.89 with 20 (Barkley Canyon /
  Lime Kiln / Cape Elizabeth). A clear gain, but below Perch with the same windows on every deployment (0.93 / 0.96
  / 0.90 and 0.93 / 0.97 / 0.94). Trained on the local windows alone (from ImageNet weights) it reaches only
  0.67-0.73 with 5 per class: unlike Perch, EfficientNet needs the other deployments as its starting point.

## Open questions / next steps

- Combine both: fine-tune Perch, or a small MLP / ensemble of Perch + EfficientNet (they fail on different species;
  on DCLDE a plain rank average already helps on two of three deployments).
- Recording-balanced sampling (a few long recordings dominate training), per-frequency background removal.
- **Next (Phase 2):** more deployments, to see whether the second round holds beyond three held-out tests
  (Strait of Georgia, 3.5 GB, and Tekteksen, 5.9 GB, are small and their killer whale calls are fully annotated);
  choosing windows per k-means cluster in a real labelling loop (label, retrain, choose again); the missing negative
  types (dolphins) from more sources.
- Cross-dataset test: train on Watkins, test on DCLDE killer whale (and later DCLDE sites against each other).
  First sign: Watkins clips added to training help on Barkley Canyon.
- Hoplite active learning; similarity search restricted to other deployments.
- Compare more embedding models available in Hoplite (BirdNET, SurfPerch, AVES), as in the Perch 2.0 paper.
- Verify the 519 White-beaked / White-sided labels if the WHOI site comes back.

## Environment

Windows 11 (Smart App Control off), i7-14650HX, 16 GB RAM, RTX 5050 Laptop GPU (8 GB).

**EfficientNet** (`.venv`, kernel *Python (onlab-cetacean)*): Python 3.12, PyTorch 2.11 + CUDA 12.8.
```bash
python -m venv .venv
.venv\Scripts\pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install pandas scikit-learn soundfile librosa matplotlib seaborn tqdm jupyter ipykernel
.venv\Scripts\python -m ipykernel install --user --name onlab-cetacean
```

**Perch 2.0** (`.venv-perch`, kernel *Python (onlab-perch, Perch 2.0)*): separate environment so TensorFlow and
PyTorch don't conflict. TensorFlow runs on CPU on native Windows (no GPU support there).
```bash
python -m venv .venv-perch
.venv-perch\Scripts\pip install "perch-hoplite[tf]" umap-learn seaborn
.venv-perch\Scripts\python -m ipykernel install --user --name onlab-perch
```
Versions: perch-hoplite 1.0.2, TensorFlow 2.21.0, umap-learn 0.6.0, scikit-learn 1.9.1. The model (~390 MB) is
downloaded to `%USERPROFILE%\.cache\kagglehub` on first use.

**Speed:** EfficientNet ≈ 36–55 s per epoch on the RTX 5050 (vs ~17 min per epoch on the 2025 GTX 1050);
Perch embedding ≈ 0.15 s per 5 s window on CPU.
