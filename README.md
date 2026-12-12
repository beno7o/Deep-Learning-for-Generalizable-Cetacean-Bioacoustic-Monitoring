# Deep Learning for Generalizable Cetacean Bioacoustic Monitoring

Önálló labor project, BME MSc Artificial Intelligence. Supervisor: Dr. Mohammed Al-Radhi.

The project investigates bioacoustic foundation models (Perch 2.0, later AVES) for classifying marine mammal
(mainly whale and dolphin) vocalizations, and how well they generalize to recordings from different datasets, locations, hydrophones and
recording conditions. So far: a clean **EfficientNet baseline** and **Perch 2.0 embeddings + linear probe** on the
**Watkins Marine Mammal Sound Database**, compared on exactly the same splits, and a first **DCLDE 2027** experiment:
killer whale detection on a deployment the model has never seen (five deployments, each held out in turn;
[results](#first-dclde-experiment-killer-whale-detection-on-an-unseen-deployment)), where more training deployments
and a few labelled windows from the new deployment fix most of the drop ([first tries](#can-it-be-made-more-reliable-first-tries),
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
| DCLDE: 5 s windows, leave one deployment out, EfficientNet vs Perch 2.0, why it fails | done |
| DCLDE: first tries to make it more reliable (per-site normalisation, a few local labels, local thresholds) | done |
| DCLDE: second round (confidence intervals, missing-label check, which windows to label, Watkins clips, EfficientNet with local windows) | done |
| DCLDE: two more deployments (Strait of Georgia + Tekteksen, 183 files, 9.1 GB); everything above rerun with five held-out tests | done (first version: three) |
| DCLDE: how many training deployments does a new site need (every combination) | done |
| DCLDE: Tekteksen's labels checked against the audio (annotation times, unannotated stretches) | done |

## Folder structure (REPSOL layout)

```
onlab-cetacean/
├── README.md                     # this file: current state, decisions, results
├── notes.md                      # dated log
├── Preprocess.ipynb              # ⭐ Watkins only: clean → splits → spectrograms (run first)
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
│   ├── dclde/                    # DCLDE 2027: deployment summary, window tables, predictions, results, figures
│   │                             #   (first_version/: predictions with three deployments)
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
    │   ├── download.py           # chosen subset's audio from the public bucket (MD5-checked, resumable)
    │   ├── windows.py            # 5 s windows (killer whale vs rest, balanced per deployment)
    │   ├── experiment.py         # leave one deployment out: EfficientNet vs Perch 2.0
    │   ├── perch.py              # Perch 2.0 embeddings of the windows, site-vs-class check, UMAP
    │   ├── scaling.py            # every combination of training deployments
    │   ├── improve.py            # first tries: per-site normalisation, a few local labels, local thresholds
    │   ├── checks.py             # confidence intervals (resampled days), missing labels, annotation timing and gaps
    │   └── fewshot.py            # which windows to label, the other deployments' data, Watkins clips, EfficientNet
    ├── EfficientNet/
    │   ├── model.py              # EfficientNet-B0 for 1-channel spectrograms
    │   ├── train.py              # Trainer (2025 recipe by default; every change is a parameter)
    │   └── experiment.py         # run one configuration with seeds 42/43/44 → experiments.csv
    ├── Perch/
    │   ├── embed.py              # Perch 2.0 embeddings via Perch-Hoplite (resumable chunks)
    │   ├── probe.py              # linear probe + few-shot on the embeddings
    │   └── search.py             # Hoplite database + nearest-neighbour search evaluation
    └── preprocess/               # Watkins only (DCLDE: DCLDE/rules → download → windows → perch)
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

DCLDE 2027 (Phase 2): the annotation table is on C:, the audio and everything cut from it on the external drive
(the window tables and all results are in `outputs/dclde/`, in git):

```
C:\WORK&UNI\Master\Önlab\DCLDE\   # config.DCLDE_ROOT (override with env var DCLDE_ROOT)
└── Annotations.csv               # all annotations (50 MB, from the public NOAA/NCEI bucket)

D:\UNI&WORK\DCLDE\
├── audio\                        # config.DCLDE_AUDIO_DIR (env var DCLDE_AUDIO): chosen subset, never edited
│   │                             #   (src/DCLDE/download.py, file list outputs/dclde/subset_files.csv; 915 files, 68.5 GB)
│   ├── BarkleyCanyon\*.wav       # 541 files
│   ├── Cpe_Elz\*.wav             # Cape Elizabeth, 46 files
│   ├── LimeKiln\*.wav            # 145 files
│   ├── StraitofGeorgia\*.wav     # 40 files (added later)
│   └── Tekteksen\*.wav           # 143 files (added later)
├── windows\                      # src/DCLDE/windows.py + perch.py; rows listed in outputs/dclde/(random_)windows.csv
│   ├── waveforms.npy             # 16,546 labelled 5 s windows (32 kHz, float16), row order of windows.csv
│   ├── random_waveforms.npy      # 2,500 unlabelled random windows (500 per deployment), per-site normalisation only
│   ├── perch_v2.npy, perch_v2_random.npy          # Perch 2.0 embeddings of both (1536-d)
│   ├── perch_v2_sliding.npy, sliding_windows.csv  # every 2.5 s through Tekteksen + Strait of Georgia (gap check)
│   ├── perch_umap_xy.npy         # UMAP of perch_v2.npy → outputs/dclde/perch_umap.png
│   └── effnet_test_<Dataset>_seed42.pt            # EfficientNet per held-out deployment (experiment.py → fewshot.py)
└── listen\                       # 77 top-scoring "negatives" exported for a listening check that was dropped (unused)
```

## Pipeline

**Preprocessing is separate for the two datasets.** `Preprocess.ipynb` (code in `src/preprocess/`) handles only
Watkins: it cleans the clips, makes the splits and saves one spectrogram per clip. DCLDE has no notebook; its
preprocessing is four scripts in `src/DCLDE/`: `rules` → `download` → `windows` → `perch` (embeddings). It saves no
spectrograms: the 5 s windows are stored once as audio (`waveforms.npy`) so both models get exactly the same input;
Perch embeds them, and EfficientNet makes each log-mel spectrogram on the fly (`experiment.py`).

**Watkins** (notebooks):

1. `Preprocess.ipynb`: cleaning → splits → spectrograms
2. `Dataset_exploration.ipynb`
3. `Models/EfficientNet_01 … 06.ipynb` (kernel *Python (onlab-cetacean)*)
4. `Perch_embeddings.ipynb`, then `Models/Perch2_01.ipynb` and `Models/Hoplite_01.ipynb` (kernel *Python (onlab-perch, Perch 2.0)*)
5. `Models/Evaluation.ipynb`

Command-line equivalents: `python -m src.preprocess.clean`, `python -m src.preprocess.split`,
`python -m src.preprocess.preprocess`, `python -m src.EfficientNet.train --split main --run EfficientNet_01`,
`.venv-perch\Scripts\python -m src.Perch.embed`.

**DCLDE** (scripts: `.venv\Scripts\python -m src.DCLDE.<script> <step>`, Perch steps with `.venv-perch`):

1. `summary`, then `rules`: per-deployment summary, and the task / label / split rules applied to `Annotations.csv`
2. `download`: the chosen subset's audio (MD5-checked, resumable)
3. `windows`, then `windows random`: labelled 5 s windows with their splits, and the unlabelled random windows
4. `perch embed`, `perch embed_random`, `perch embed_sliding`: Perch 2.0 embeddings of the three window sets
5. `experiment perch|effnet|effnet_sitenorm|report` and `perch check`, then `scaling`, `improve`, `fewshot` and
   `checks` (their steps are in each script's docstring)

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
- **How sure** (`src/Perch/compare_ci.py` → `outputs/evaluation/perch_vs_efficientnet_ci.csv`, paired bootstrap over
  test sessions / recordings): Perch − EfficientNet +0.13 macro-F1 on unseen sessions (95 % CI 0.06 to 0.22), +0.06
  on unseen recordings (−0.004 to 0.12, borderline).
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

- **Main: leave one deployment out.** Train on the other deployments, test on the held-out one, rotate (five folds
  since the two added deployments; the first version had three, so two for training). Deployments that recorded the
  same encounters count as one (Haro Strait N + S, see `outputs/dclde/kw_hour_overlap.csv`; none of the five share
  killer whale hours).
- **Validation:** about 20 % of the UTC days of each training deployment, whole days only, so one encounter never sits
  on both sides. Checkpoint and threshold are chosen there, never on the test deployment.
- **Reference:** all deployments pooled and split 70/15/15 by sound file, the cascade paper's protocol. The gap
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
| Strait of Georgia (JASCO / ONC), added later | 1,863 | 51 | 22 | 102 | 42 | 33 (24) |
| Tekteksen (SIMRES), added later | 3,129 | 21 | 0 | 419 | 143 | 14 (14) |

Lime Kiln and Cape Elizabeth have few annotated other events, so background windows matter there. Cape Elizabeth's
whistles are only partly annotated, so its background windows may contain killer whale whistles: they are reported
separately, and a sample of their spectrograms is checked first.

**Audio downloaded** (`outputs/dclde/subset_files.csv`, MD5-checked): every file with a kept annotation from Lime
Kiln (145 files, 4.4 GB) and Cape Elizabeth (46, 24.0 GB); from Barkley Canyon the 441 files with killer whale or
other biological calls plus 100 random humpback-only files (31.1 GB). Barkley's other 692 humpback-only files
(about one call each, 40 GB) were not downloaded, so Barkley's negatives are 174 humpback and 774 other biological
(dolphin) windows. Lime Kiln and Cape Elizabeth sample rates confirmed from the file headers: 250 kHz (Table 1 of the
paper says 150) and 200 kHz; Barkley Canyon 64 kHz.

**Added later for more held-out tests** (6 December; small, and their killer whale calls are fully annotated): every
file with a kept annotation from Strait of Georgia (40 files, 3.2 GB; 24 at 64 kHz, 16 at 128 kHz) and Tekteksen
(143 files, 5.9 GB, all 128 kHz FLAC, although the paper says its audio was decimated to 64 kHz). Both are in the
Salish Sea, like Lime Kiln.

## First DCLDE experiment: killer whale detection on an unseen deployment

`src/DCLDE/windows.py` (16,546 windows: Barkley Canyon 1,896, Lime Kiln 1,870, Cape Elizabeth 4,024, Strait of
Georgia 2,498, Tekteksen 6,258; Lime Kiln and Strait of Georgia have too little unannotated audio, so only 935 of
1,261 and 1,249 of 1,863 killer whale windows are used), `src/DCLDE/experiment.py`, `src/DCLDE/perch.py`. Results:
`outputs/dclde/results.csv`, `by_type.csv`, `embedding_check.csv`; the first version's predictions (three
deployments) are kept in `outputs/dclde/first_version/`.

Test PR-AUC (killer whale vs rest; 0.5 = chance), EfficientNet mean of 3 seeds. Held out = trained on the other four
deployments; first version = trained on the other two, before Strait of Georgia and Tekteksen were added:

| Test deployment | EfficientNet, by file | Perch, by file | EfficientNet, **held out** | Perch, **held out** | First version, held out (EfficientNet / Perch) |
| --- | --- | --- | --- | --- | --- |
| Barkley Canyon | 0.993 | 0.992 | **0.63** | **0.69** | 0.64 / 0.51 |
| Lime Kiln | 0.992 | 0.981 | **0.92** | **0.96** | 0.73 / 0.84 |
| Cape Elizabeth | 0.981 | 0.975 | **0.85** | **0.87** | 0.81 / 0.81 |
| Strait of Georgia | 0.991 | 0.993 | **0.94** | **0.98** | – |
| Tekteksen | 0.903 | 0.930 | **0.85** | **0.93** | – |

![PR-AUC by file vs held-out deployment](outputs/dclde/results_pr_auc.png)

**More training deployments help** (`src/DCLDE/scaling.py`: Perch + logistic regression trained on every combination
of the other deployments, `outputs/dclde/training_deployments.csv`). The mean held-out PR-AUC rises with each added
deployment at all five sites, and the spread between combinations shrinks. Which deployments matters as much as how
many: Strait of Georgia alone beats all four together for each of the other four sites (Barkley Canyon 0.71, Lime
Kiln 0.98, Cape Elizabeth 0.90, Tekteksen 0.95), while Lime Kiln alone is the worst choice for Barkley Canyon (0.49)
and Cape Elizabeth alone for the three Salish Sea sites (0.73-0.81). The best choice is only known afterwards, so
more deployments is the safe one. Against the first version (same windows, two training deployments), Perch gains
beyond day-to-day noise on all three first deployments (+0.06 to +0.18), EfficientNet on Lime Kiln and Cape
Elizabeth but not on Barkley Canyon (second round).

![Held-out PR-AUC by number of training deployments](outputs/dclde/training_deployments.png)

**Why it fails (mainly at Barkley Canyon)**
- **Validation gives no warning:** validation PR-AUC (other days of the training deployments) is 0.95-0.99 in every
  fold, also when the held-out deployment gets 0.60.
- **Negative types the model never saw:** with Barkley held out, the training negatives are 86 % background and 1 %
  other biological, while Barkley's negatives are 82 % dolphins. 85 % (EfficientNet) / 93 % (Perch) of Barkley's
  dolphin windows are called killer whale (first version 76 % / 81 %): the added deployments bring almost no other
  biological sounds (21 windows). Cape Elizabeth's HARP self-noise (abiotic): 77 % / 71 %.
- **Thresholds do not transfer:** EfficientNet with Tekteksen held out keeps precision 0.96 but recall falls to 0.33
  (F1 0.49 at the validation threshold, 0.76 with the best test threshold). In the first version the same happened
  at Lime Kiln; with four training deployments its F1 is 0.86.
- **The embedding encodes the site:** for Perch 2.0, 91 % of a window's 10 nearest windows (other files) come from the
  same deployment (chance 25 %), and the deployment is predicted from one embedding with 98 % accuracy even within
  killer whale windows (chance 38 %). In the UMAP (`outputs/dclde/perch_umap.png`) the three Salish Sea sites (Lime
  Kiln, Strait of Georgia, Tekteksen) overlap, while Barkley Canyon and Cape Elizabeth (outer coast) are islands of
  their own. The Salish Sea sites are also the ones that transfer best.
- **Part of the "errors" are missing labels:** by eye, many top-scoring false positives at Tekteksen, Cape Elizabeth and
  (partly) Lime Kiln are background windows with call or whistle contours like killer whale sounds
  (`top_false_positives_*.png`), so precision there is underestimated. At Barkley Canyon they are real errors
  (dolphin whistles and clicks), at Strait of Georgia mostly annotated abiotic tones and humpback calls. Checked
  without listening in the [second round](#second-round-how-sure-are-the-numbers-and-what-else-helps).
- **Tekteksen's labels are mostly fine, its calls are hard:** its annotation times match the sound, and the killer
  whale windows that looked empty hold faint calls below 1.6 kHz (lost in a 0-16 kHz spectrogram). Its top false
  positives come mostly from one encounter that was annotated only in part
  ([second round](#second-round-how-sure-are-the-numbers-and-what-else-helps)). It is the hardest deployment even by
  file (0.90 / 0.93) mainly because its calls are hard to detect: Perch, trained on the other four, finds 60 % of
  the 5 s windows that hold an annotated call (Strait of Georgia 87 %). Its calls are also low: 65 % of its killer whale
  annotation boxes end below 1.6 kHz, against under 1 % at Barkley Canyon, Lime Kiln and Strait of Georgia
  (`checks.py freq` → `annotation_freq.csv`; Cape Elizabeth's boxes carry no usable frequencies).
- **With four training deployments Perch is ahead on all five** (first version: EfficientNet ahead on Barkley
  Canyon), beyond day-to-day noise at Strait of Georgia and Tekteksen (second round).

### Can it be made more reliable? First tries

`src/DCLDE/improve.py`; results in `outputs/dclde/improve_summary.csv` (every run: `improve_runs.csv`). Everything
here is tested on the held-out deployment's **other days** (about 80 % of its windows). The labelled windows come from
its validation days, so the baselines differ a little from the table above.

| PR-AUC on the held-out deployment | Barkley Canyon | Lime Kiln | Cape Elizabeth | Strait of Georgia | Tekteksen |
| --- | --- | --- | --- | --- | --- |
| EfficientNet | 0.61 | 0.90 | 0.84 | 0.93 | 0.87 |
| EfficientNet + per-site normalisation | 0.74 | 0.94 | 0.84 | 0.92 | 0.91 |
| Perch | 0.64 | 0.95 | 0.86 | 0.98 | 0.94 |
| Perch + per-site normalisation | 0.75 | 0.95 | 0.86 | 0.98 | 0.94 |
| Perch + 5 labelled windows per class from the deployment, added to training | 0.92 | 0.96 | 0.90 | 0.97 | 0.94 |
| Perch, trained **only** on those 5 windows per class (no other deployments) | 0.93 | 0.96 | 0.90 | 0.88 | 0.88 |
| Perch, trained only on 20 windows per class | 0.93 | 0.97 | 0.94 | 0.94 | 0.93 |

![PR-AUC with a few labelled windows from the held-out deployment](outputs/dclde/improve_fewshot.png)

- **Per-site normalisation** (no labels: each deployment's Perch embeddings are standardised with 500 random
  unlabelled windows of that deployment; for EfficientNet their mean log-mel spectrum is subtracted): beyond
  day-to-day noise (second round) it now helps only at Barkley Canyon (Perch +0.11, EfficientNet +0.13) and
  EfficientNet at Tekteksen (+0.03); elsewhere it changes at most 0.03. With two training deployments it also
  helped at Lime Kiln and hurt EfficientNet at Cape Elizabeth.
- **A few labelled windows from the new deployment fix what does not transfer.** 5 killer whale + 5 other windows
  lift Barkley Canyon from 0.64-0.75 to 0.92-0.93 and Cape Elizabeth from 0.86 to 0.90. Where the transfer already
  works there is little to gain, and a classifier on the local windows **alone** is then worse than no local labels:
  0.88 instead of 0.94-0.98 at the two new sites (beyond noise). Added to the other deployments' training data (the
  local windows weighing as much in total), they never cost more than 0.01. In the first version the local-only
  classifier was as good or better everywhere, which made it look as if only the embedding transferred. With 5 per
  class the result depends on which windows are picked (Cape Elizabeth 0.82-0.94, Strait of Georgia 0.83-0.93 over 5
  draws); from 20 per class every draw is at least 0.92.
- **Threshold from a few local windows** (no retraining) only helps where the ranking is fine but the threshold is
  off: EfficientNet at Tekteksen, F1 0.53 → 0.75 (5 or 50 per class). Elsewhere it barely helps, and with only 5 per
  class it can make F1 much worse (EfficientNet at Strait of Georgia 0.86 → 0.60, Perch at Barkley Canyon 0.69 →
  0.55).

### Second round: how sure are the numbers, and what else helps?

`src/DCLDE/checks.py` (confidence intervals, missing labels, annotation timing and gaps), `src/DCLDE/fewshot.py`
(Watkins clips, which windows to label, the other deployments' data, EfficientNet with local windows). Same test days
as the first tries.

In short: single held-out numbers vary a lot from day to day, so only paired differences are reliable. Four
training deployments instead of two help both models beyond noise (except EfficientNet at Barkley Canyon), and Perch
is ahead of EfficientNet everywhere. The top false positives are partly unannotated calls (Cape Elizabeth; at
Tekteksen mostly one encounter annotated only in part), but real errors at Barkley Canyon (dolphins) and Strait of
Georgia. The annotation times themselves are right. Without local labels, per-site
normalisation helps at Barkley Canyon and little else does. With local labels, keep the other deployments' data in
the training: about 20 windows chosen per k-means cluster then give at least 0.94 everywhere (from a balanced
pool), and Perch beats EfficientNet fine-tuned on the same windows.

**How sure are the numbers?** 95 % intervals from resampling whole recording days of the held-out deployment
(1,000 times; 28 / 7 / 26 / 25 / 11 test days, so Lime Kiln's and Tekteksen's are rough). A single PR-AUC is very
uncertain because the days differ a lot (EfficientNet with Barkley Canyon held out: 0.63, interval 0.25-0.85), so
only paired differences (both scored on the same resampled days) are worth reading. Bold: the interval excludes 0.

| PR-AUC difference (95 % interval) | Barkley Canyon | Lime Kiln | Cape Elizabeth | Strait of Georgia | Tekteksen |
| --- | --- | --- | --- | --- | --- |
| Perch − EfficientNet (whole held-out deployment) | +0.06 (−0.03, 0.18) | +0.04 (0.00, 0.14) | +0.02 (−0.02, 0.06) | **+0.04** (0.02, 0.08) | **+0.08** (0.04, 0.13) |
| Four instead of two training deployments, EfficientNet (whole held-out deployment) | −0.01 (−0.13, 0.08) | **+0.18** (0.08, 0.27) | **+0.04** (0.005, 0.08) | – | – |
| Four instead of two training deployments, Perch (whole held-out deployment) | **+0.18** (0.08, 0.24) | **+0.12** (0.03, 0.26) | **+0.06** (0.03, 0.09) | – | – |
| Per-site normalisation, Perch | **+0.11** (0.02, 0.20) | −0.005 (−0.02, 0.00) | −0.001 (−0.02, 0.01) | −0.001 (−0.01, 0.004) | −0.003 (−0.01, 0.00) |
| Per-site normalisation, EfficientNet | **+0.13** (0.03, 0.21) | +0.03 (0.00, 0.12) | +0.01 (−0.03, 0.06) | −0.003 (−0.05, 0.02) | **+0.03** (0.01, 0.09) |
| Rank average of EfficientNet and Perch − EfficientNet | +0.04 (−0.01, 0.09) | **+0.05** (0.004, 0.16) | **+0.06** (0.02, 0.11) | **+0.04** (0.02, 0.08) | **+0.06** (0.03, 0.12) |
| Rank average of EfficientNet and Perch − Perch | +0.01 (−0.05, 0.06) | −0.002 (−0.03, 0.01) | **+0.03** (0.01, 0.05) | **−0.01** (−0.03, −0.002) | −0.01 (−0.03, 0.002) |
| Watkins dolphin + killer whale clips added to training (Perch + site norm) | +0.02 (−0.01, 0.11) | −0.02 (−0.09, 0.003) | +0.02 (−0.01, 0.04) | **−0.01** (−0.03, −0.002) | −0.01 (−0.02, 0.00) |
| 5 + 5 local windows (local only) − no local labels (Perch + site norm) | **+0.19** (0.06, 0.36) | +0.01 (−0.01, 0.09) | +0.03 (−0.07, 0.08) | **−0.09** (−0.16, −0.05) | **−0.06** (−0.13, −0.02) |
| 5 + 5 local windows + the other deployments' data (equal weight) − no local labels | **+0.20** (0.07, 0.35) | **+0.02** (0.001, 0.08) | +0.03 (−0.07, 0.07) | **−0.03** (−0.07, −0.01) | 0.00 (−0.01, 0.04) |
| The other deployments' data added to 5 + 5 local windows − local only | +0.01 (−0.03, 0.08) | +0.002 (−0.01, 0.01) | −0.004 (−0.02, 0.01) | **+0.06** (0.03, 0.11) | **+0.06** (0.03, 0.15) |
| 20 instead of 5 local windows per class (local only) | −0.002 (−0.05, 0.02) | **+0.01** (0.003, 0.02) | **+0.04** (0.02, 0.08) | **+0.06** (0.02, 0.10) | **+0.05** (0.02, 0.11) |

**Are the top "false positives" missing labels?** Checked without listening: the time from each negative window to
the nearest annotated killer whale call of the same deployment (certain or not; calls come in bouts, so missed calls
should sit near annotated ones).

![Share of negative windows called killer whale by time to the nearest annotated call](outputs/dclde/missing_labels.png)

- **Barkley Canyon: real errors.** 898 of its 948 negatives are more than an hour from any killer whale call, and
  75-84 % of them are still called killer whale (the dolphins).
- **Cape Elizabeth: partly missing labels.** All its negatives come from encounter files. Perch calls killer whale
  on 41 % of the negatives within 1 min of a call but on only 22-23 % of those farther away, and the top 50
  negatives sit a median 8 s (Perch) / 24 s (EfficientNet) from an annotated call (all negatives: 76 s). Leaving out
  the negatives within 1 min (the rest weighted up to keep the class balance) raises PR-AUC by 0.06 (Perch) and
  0.01 (EfficientNet). EfficientNet, though, also calls killer whale on 56 % of the negatives 10-60 min away, so
  many of its errors there are real.
- **Lime Kiln and Strait of Georgia: mostly real errors.** Their top 50 negatives are rarely within 10 min of an
  annotated call (10-26 %, against 49 % / 67 % of all negatives), and leaving out the negatives within 1 min lowers
  PR-AUC by 0.01-0.03. At Strait of Georgia the top errors are annotated abiotic tones and humpback calls. At Lime
  Kiln most of Perch's top 12 are annotated humpback and other biological sounds from one 2016 recording, years away
  from any killer whale annotation; the background windows among them sit next to annotated calls and look like
  calls (probably missed ones).
- **Tekteksen: not testable this way** (every negative is within 10 min of a call, median 26 s), so Perch (trained on
  the other deployments) was run along every Tekteksen and Strait of Georgia file instead, a 5 s window every 2.5 s
  (`checks.py gaps`). Two files of one encounter (11 July 2022) stop being annotated after 55 s and 138 s while the
  calls go on: Perch calls 77 % of the later windows killer whale, and by eye they hold clear calls. 36 background
  windows come from there, 26 of Perch's top 50 negatives (EfficientNet: 20); leaving them out raises PR-AUC by
  0.01 (EfficientNet 0.853 → 0.865, Perch 0.928 → 0.940). Elsewhere its unannotated audio is rarely called killer
  whale (2.5 % of the windows; Strait of Georgia 5.8 %). Its "abiotic" annotations are 5 s snippets at the start,
  middle and end of every file, so in effect more background.
- **The annotation times match the sound** at all five deployments (`checks.py timing`): the energy in the annotated
  spans peaks when they are not shifted (within 0.3 s), for calls early and late in the files
  ([annotation_timing.png](outputs/dclde/annotation_timing.png)).

![Tekteksen, 11 July 2022: the annotations end, the calls and Perch's score do not](outputs/dclde/annotation_gaps.png)

- Near a call is not proof: such windows can also hold echoes or clicks (killer whale sounds, but not annotated as
  calls).

**No labels from the new deployment**
- **Rank average of EfficientNet and Perch:** better than EfficientNet everywhere (beyond noise at four of five
  deployments), but not better than Perch (beyond noise only +0.03 at Cape Elizabeth and −0.01 at Strait of
  Georgia). Mean over the five deployments 0.88 (EfficientNet 0.83, Perch 0.87, Perch + per-site normalisation 0.89).
- **The missing negative type from another corpus:** Watkins dolphin clips (4,839; Perch embedding of their first
  5 s) added as negatives, together weighing as much as the training negatives, and Watkins' 2,644 killer whale
  clips as positives: Barkley Canyon 0.75 → 0.77 (not beyond noise; its dolphins called killer whale 78 % → 62 %),
  Cape Elizabeth 0.86 → 0.88, but the three Salish Sea sites 0.01-0.02 lower. With two training deployments the gain
  at Barkley Canyon was larger (0.56 → 0.65, beyond noise). Data from another corpus helps where the training lacks a sound type, and less
  as the training gets more varied.
- **EfficientNet with its BatchNorm statistics re-estimated on the new deployment's 500 unlabelled random windows
  (AdaBN, one seed):** no longer helps (first version: Lime Kiln 0.74 → 0.87): Barkley Canyon 0.58 → 0.51, Cape
  Elizabeth 0.84 → 0.82, Tekteksen 0.90 → 0.88, Lime Kiln and Strait of Georgia ±0.01.

**A few labels from the new deployment**

![Which windows to label in a new deployment](outputs/dclde/fewshot_select.png)

- **Which windows:** from a balanced pool, one window per k-means cluster of the new deployment's Perch embeddings
  (needs no classifier) is the best choice at every budget: 10 windows give 0.93 alone and 0.95 together with the
  other deployments' data (at random 0.91 / 0.94). From a pool where only 10 % are killer whale (closer to a real
  recording), 28 % of the random 10-window draws have no killer whale, and 28 % of the k-means draws only one
  class; there the 5 top-scoring + 5 random windows are the safest start (0.94, never one class). Taking only the
  highest-scoring or the most uncertain windows is worse with few labels (they are often all one class).
- **How few:** about 20 labelled windows (per k-means cluster, or top-scoring + random) give 0.93-0.95 on average
  over the five deployments; 100 give 0.94-0.96.
- **The other deployments' data are worth adding** (both sides weighing the same): with 5 local windows per class
  the mean is 0.94 instead of 0.91, with 20 per class 0.95 instead of 0.94. The gain comes from the two Salish Sea
  sites added now: there 5 + 5 local windows alone (0.88 at both) are worse than no local labels at all (0.98 /
  0.94), and the other deployments' data lift them to 0.95 / 0.94 (at Strait of Georgia still below no labels:
  the four other deployments are already enough there). On the first three deployments it changes little (±0.01),
  so the first version's conclusion ("what transfers is mainly the embedding") holds only where the training
  deployments are unlike the new one. From a balanced pool, 20 windows chosen per k-means cluster plus the other
  deployments' data give at least 0.94 everywhere (mean 0.95).
- **EfficientNet fine-tuned on the same local windows** (starting from its model trained on the other deployments;
  30 epochs, one seed): 0.87 / 0.92 / 0.89 / 0.92 / 0.90 with 5 per class and 0.90 / 0.94 / 0.92 / 0.93 / 0.90 with
  20 (Barkley Canyon / Lime Kiln / Cape Elizabeth / Strait of Georgia / Tekteksen). Below Perch with the same
  windows and the other deployments' data (0.94 / 0.97 / 0.89 / 0.95 / 0.94 and 0.94 / 0.97 / 0.93 / 0.96 / 0.95)
  everywhere except Cape Elizabeth with 5 per class (equal); at the two new sites fine-tuning does not help it at all.
  Trained on the local windows alone (from ImageNet weights) it reaches only 0.55-0.73 with 5 per class.

## Open questions / next steps

- Combine both: fine-tune Perch, or a small MLP / ensemble of Perch + EfficientNet (they fail on different species;
  on DCLDE a plain rank average beats EfficientNet but not Perch).
- Recording-balanced sampling (a few long recordings dominate training), per-frequency background removal.
- **Next (Phase 2):** Barkley Canyon stays the weak spot (its dolphins): dolphin negatives from more sources, or
  another outer-coast deployment; choosing windows per
  k-means cluster in a real labelling loop (label, retrain, choose again), with the other deployments' data in the
  training.
- Cross-dataset test: train on Watkins, test on DCLDE killer whale (and later DCLDE sites against each other).
  First sign: Watkins clips added to training help a little on the outer-coast deployments, not in the Salish Sea.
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
