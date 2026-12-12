# Notes (dated log)

Short entries, newest at the bottom. This file feeds the supervisor updates; `README.md` has the current state.

## 2026-11-05: Setup
- Project folder + git repo created.
- AIMM Portugal declined to share data (dataset smaller than expected). Plan: Watkins = baseline, DCLDE = generalization, NOAA later.

## 2026-11-13: Perch 2.0 marine paper read
- Notes in Notion (Phase 1, step 3). Key gap: no cross-site / cross-hydrophone tests; Watkins described as possibly not representative of hydrophone PAM data.

## 2026-11-17: Watkins data recovered and audited
- **Environment:** native Windows Python was blocked by Smart App Control ("DLL load failed ... Application Control policy"). Turned off → numpy / scikit-learn / PyTorch work natively.
- **Old 2025 setup found** (Bens-Internship-2025): split = random stratified 70/15/15 by species, seed 42 (train 10,784 / val 2,311 / test 2,312). Old Perch setup (Bens-Internship-2026): TensorFlow + tensorflow_hub, Perch v2 CPU model from Kaggle, 32 kHz, one 5 s window per file.
- **Audio source:** official WHOI site has been down for ~1 year (redirects to maintenance page) → used the unofficial archive.org copy `watkins-marine-mammal-sound-database-full-cuts` (6.7 GB zip; 15,248 WAVs; 54 species folders; `<species>/<year>/<file>.wav`). WHOI terms: free for personal/academic use, no reposting on third-party sites, so this mirror likely breaks their terms. Credit: "Watkins Marine Mammal Sound Database, Woods Hole Oceanographic Institution."
- USB drive disconnected once during download (NTFS "Delayed Write Failed") → downloaded to C: first, then unpacked to D:.
- **54 vs 44 species:** 4 are spelling variants (`Dall'sPorpoise` = `Dall_sPorpoise`, Fraser's, Risso's, Heaviside's); 10 rare species (1–7 clips each) were not in the 2025 dataset.
- **Problems in the 2025 dataset** (`old/index.csv`, one row per file):
  - 15,407 rows but only 15,107 files: **299 clips stored under 2 species** (multi-species recordings, e.g. pilot whale + sperm whale).
  - **Leakage:** 64 identical files in both train and test (different labels); 317 / 321 test recordings also in train.
  - **519 clips** labelled White-beaked dolphin in 2025 are White-sided dolphin in the download. Can't verify (WHOI offline). The 2025 report's main errors were White-sided dolphin → possibly label noise.
  - → the 2025 result (94.7 % acc) is optimistic.

## 2026-11-17: Rebuild from scratch (REPSOL structure)
- Decision: retrain everything on cleaned data, project restructured to the REPSOL layout (see README).
- **Cleaning rules:** keep the 44 species with one spelling each; drop multi-species clips, label conflicts, unreadable files, clips < 0.2 s, byte-identical duplicates; flag (keep) sample rates < 4 kHz / > 96 kHz. Every dropped clip + reason in `Annotations/excluded.csv`.
- **Two splits:**
  - main = 44 species, clip-level, stratified 70/15/15, seed 42 (comparable to 2025);
  - grouped = 34 species, by recording (no recording in two sets). 10 species have < 3 recordings and can't be in train, val and test without sharing a recording, so they are left out of this split only.
- **Recordings per species** (after cleaning, recording = first 5 chars of filename): 4 species have 1 recording (Tucuxi, Heaviside's, Dusky, Dall's), 6 have 2, 8 have 3; Killer whale has 65.
- **Spectrograms:** same as 2025 (44 kHz, 128 mels, first 400 frames ≈ 4.65 s) but fixed n_fft 1024 / hop 512 (2025 varied n_fft with clip length); only first ~5.2 s loaded.
- **EfficientNet:** 2025 recipe unchanged (so only the data differs). EfficientNet_01 = main split, EfficientNet_02 = grouped split.
- **Environment:** PyTorch 2.11 + CUDA 12.8 runs on the RTX 5050 natively on Windows (WSL2 only needed later for Perch / TensorFlow).

## 2026-11-17: Results of the rebuild
- Pipeline ran end to end (~35 min): 14,098 clean clips / 44 species / 378 recordings; 1,151 excluded (label_conflict 535, multi_species 299, too_short 272, species_not_in_44 31, duplicate_audio 13, no_audio 1).
- Bug found and fixed: the first grouped split kept recordings together *per species*, but some tapes hold several species → 6 recordings were shared between train and test. Now a recording is assigned once across all species (0 shared). EfficientNet_02 retrained on the corrected split.
- **EfficientNet_01** (main, 44 species): acc **0.971**, macro F1 0.944 (2025: 0.947 / 0.91).
- **EfficientNet_02** (grouped, 34 species, unseen recordings): acc **0.606**, macro F1 0.436. Train acc 96 %, val loss rises from epoch 1 → memorises recordings. 7 species F1 = 0.
- Mean F1 on the 34 shared species: 0.95 (seen recordings) → 0.44 (unseen recordings).
- **Shortcut suspect:** low-sample-rate clips show an empty band at the top of the 44 kHz spectrogram; its height = original sample rate = recording equipment. Idea: limit all clips to a common band and retrain.
- Grouped val/test are small per species (often one recording) → noisy per-species numbers.
- Speed: ~36 s/epoch on RTX 5050 vs ~17 min/epoch in 2025 (GTX 1050).

## 2026-11-17: Improving EfficientNet on unseen recordings (ideas from DL Labs 3 + 5)
- Protocol: one change at a time, seeds 42/43/44, choose on mean val macro-F1, report test only (no tuning on test).
- 02b (2025 recipe, 3 seeds): val F1 0.251, test F1 0.447 ± 0.04, acc 0.626.
- 03 (lr 1e-4, wd 1e-2): val F1 0.296, test F1 0.423 (within noise).
- 04 (03 + random low-pass, SpecAugment, noise, random offset): val F1 0.162, test F1 0.259 → looked terrible.
- **Self-evaluation:** best epoch was ~1 in every run. On unseen recordings val loss rises from epoch 1 (over-confident mistakes) while val accuracy keeps rising (04: 24 → 37 % in 5 epochs), so early stopping on loss kept an under-trained model.
- **Fix:** select checkpoint / early stop / LR schedule on val macro-F1 (REPSOL convention).
  - 05 (03 + F1 selection): **val F1 0.364, test F1 0.484 ± 0.02, acc 0.658 ± 0.01**, best epoch ~10 → best EfficientNet.
  - 06 (04 + F1 selection): val F1 0.344, test F1 0.451. Augmentation doesn't help.
- Stopped tuning (small val set → winner's curse).

## 2026-11-17: Perch 2.0
- No WSL2 needed: perch-hoplite 1.0.2 + TensorFlow 2.21 (CPU) run on native Windows in a separate venv `.venv-perch`. Official Perch v2 CPU model (Kaggle) via preset `perch_v2_cpu`. (Hoplite also has an ONNX version that could use the GPU, but its weights are an unofficial community conversion.)
- Embedded 14,098 clips (21,000 five-second windows) in 54 min, CPU, in parallel with GPU training.
- Linear probe (logistic regression, C chosen on val): main acc 0.941 / F1 0.924; **grouped acc 0.722 / F1 0.543 (first window), 0.724 / 0.568 (mean of windows)** → beats best EfficientNet (0.658 / 0.484) on unseen recordings; EfficientNet slightly better on seen recordings (0.971 / 0.944).
- Few-shot on grouped: k=32 per species → F1 0.51, already > EfficientNet trained on everything.
- Per species mixed: Perch better on 18/34; the two fail on different species.
- UMAP: several species form clean islands; layout also follows sample rate. HDBSCAN clusters agree with recordings about as much as with species.

## 2026-11-17: Perch-Hoplite similarity search
- Loaded the Perch 2.0 embeddings into a Hoplite database (SQLite + USearch, `D:\UNI&WORK\Watkins\Hoplite\`): deployment = tape, recording = clip, window = first 5 s, annotation = species. Build + 14,098 queries ≈ 1 min.
- Gotcha: `db.search()` returns a `TopKSearchResults` heap, not sorted → sort by `sort_score` before ranking.
- Nearest neighbour: same species 0.94, from the same recording 0.79; same species among other recordings only 0.59 (0.48 averaged over the 34 species with ≥ 3 recordings). → neighbours are mostly "same tape", same story as HDBSCAN.
- Not done: Hoplite active-learning loop.
- Repo published on GitHub (public, no data, no checkpoints).
- README: clarified that 10 of the 44 species are not cetaceans (8 seals, walrus, West Indian manatee; 797 clips, ~6 %). All 44 kept so the results stay comparable to 2025.

## 2026-11-19: Supervisor feedback
- Mohammed is happy with the progress, especially the leakage / label checks and the clip-level vs recording-level gap. Perch 2.0 beating EfficientNet on unseen recordings is a good starting point.
- His tasks for the next two weeks: (1) explore DCLDE 2027 and summarise the deployments before downloading audio; (2) start with killer whale vs other events and check how complete the annotations are (unannotated audio is not automatically negative); (3) split by deployment, and double-check that the Watkins recording IDs are independent sessions; (4) EfficientNet vs Perch 2.0 only, with comparable audio durations; (5) read the cascade paper (arXiv 2609.01792).

## 2026-11-20: DCLDE first look + Watkins ID check (no downloads)
- **DCLDE 2027** (paper Tables 1–2 + listing of the public NCEI bucket): 10 providers, ~32 deployments, 2011–2023, 16–250 kHz, 1.6 TB (1.15 TB is one UAF field-recording folder; most deployments 3–75 GB). One collated `Annotations.csv` (50 MB). Only files with annotations are archived.
- **Annotation completeness:** killer whale calls are fully annotated for ONC, SMRU, SIO (pulsed calls), JASCO, SIMRES, Orcasound and UAF; humpback / other biological / abiotic sounds and killer whale clicks only partly, everywhere; DFO WDLP partly for all classes, DFO CRP detector-based.
- **Cascade paper:** ResNet-18 detection + ecotype cascade, macro-F1 ≈ 0.96, but split by sound file with no per-deployment results; Perch 2.0 only compared for ecotypes. Like the Perch 2.0 marine paper, it never tests killer whale detection on an unseen deployment → our gap.
- **Watkins IDs** (2025 table, data drive not connected): filenames = 5 digits + 3 characters; the first two digits run 49–99 → probably the year, so our "recording" = year + tape. 244 of 384 tapes have a neighbouring tape (same year, number ±2) with the same species → likely the same expedition. Merged into sessions: 151 groups (killer whale 65 → 15). The grouped split may still be slightly optimistic.
- **Durations:** median Watkins clip 1.8 s; only 12 % are longer than 4.65 s, so EfficientNet (≈ 4.65 s) and Perch's first window (5 s) see almost the same audio. Perch's "mean of windows" (F1 0.568) uses the whole clip → the fair comparison is the first window: 0.543 vs 0.484.

## 2026-11-27: Phase 2 plan + DCLDE annotation summary
- Careful first: DCLDE summary table, label and split rules, Watkins session check, then a checkpoint email. Audio is downloaded only after Mohammed picks the subset.
- Proposed subset: Barkley Canyon (ONC) + Lime Kiln (SMRU) + Cape Elizabeth (SIO): different providers, recorders, regions and years, all ≥ 64 kHz, each with confusing sounds (dolphins and humpbacks; humpbacks and vessels; recorder self-noise).
- Task: killer whale vs everything else (certain killer whale calls only). Negatives = annotated other events + background windows only from files where killer whale calls are fully annotated (reported separately).
- Setup: 5 s windows at 32 kHz for both models; leave one deployment out + by-file split as the optimistic reference; PR-AUC + F1 at the validation threshold.
- **Annotations downloaded** (`Annotations.csv`, 50 MB, checksum matches the bucket; no audio): 207,574 annotations, 13,084 files, 32 deployments, 10 providers. Humpback 124,977, killer whale 59,107, other biological 11,821, abiotic 11,669.
- **Summary per deployment:** `outputs/dclde/deployment_summary.md` (code `src/DCLDE/summary.py`; hand-made deployment table `src/DCLDE/deployments.csv` from the paper + bucket sizes).
- **The paper's Table 2 has mix-ups** (the CSV agrees with Table 1 and with itself): the two DFO CRP rows are swapped, the SIO ecotypes are swapped (Cape Elizabeth is mostly Bigg's, 1,928), and Tekteksen's 21 extra annotations are humpbacks. Depth / sample-rate conflicts between Table 1 and the text are noted in the deployment table.
- **Same-hour killer whale calls** (`outputs/dclde/kw_hour_overlap.csv`): Haro Strait N + S share 54 hours → one deployment for splitting; Orcasound Lab shares 3 hours with Haro Strait and 3 with Lime Kiln; Cape Elizabeth and W. Vancouver Island share 5. The proposed trio shares none. "Same calls on different hydrophones" is not workable as an experiment.
- To exclude later: 841 uncertain killer whale calls (449 at Tekteksen) and Orcasound's 668 whole-file Abiotic labels (no times). ONC leaves `KW_certain` empty, but the paper says it has no uncertain calls → treated as certain.
- **Label and split rules** written into the README (section "DCLDE 2027: task, labels and splits") and applied in code (`src/DCLDE/rules.py`, counts in `outputs/dclde/after_rules.csv`). Dropped: 841 uncertain killer whale calls, 668 whole-file labels, 23 zero-length boxes, 18 boxes entirely above 16 kHz.
- New rule: within each deployment as many negative as positive windows (other events first, background fills the rest). Lime Kiln and Cape Elizabeth are mostly killer whale, so otherwise the deployment itself would predict the label.
- Proposed subset after the rules: Barkley Canyon 948 killer whale / 1,758 other events (47 days); Lime Kiln 1,261 / 325 (10 days); Cape Elizabeth 2,012 / 147 (34 days).

## 2026-12-05: Cascade paper, Watkins session check, subset chosen, first DCLDE experiment, first tries to make it more reliable
- **Cascade paper** (Ruiz et al., arXiv 2609.01792), full text: ResNet-18 detector + ecotype classifier, 3 s windows at 24 kHz, all deployments pooled and split by sound file: detection macro-F1 0.960, ecotypes 0.958; Perch 2.0 compared only for ecotypes (0.933). They use the same three annotation filters as ours and drop the same 1,532 annotations. At a new site (Puget Sound, private data) their detector's killer whale precision fell to 0.28 (F1 0.405) until it was fine-tuned with local data. Two thirds of their non-biological windows come from another corpus (Cook Inlet). → Our gap: a held-out deployment on public data, EfficientNet vs Perch 2.0 for detection, and why it fails. Written up in the README (DCLDE section, "Closest work").
- **Watkins session check** (`src/preprocess/sessions.py`, Mohammed's task 3): the year folders confirm that the first two digits of every filename are the year, so a "recording" is year + tape. Tapes of the same year within ±2 that share a species are joined into sessions: 378 tapes → 198 sessions (241 tapes have such a neighbour); killer whale 65 tapes → 15 sessions; 26 species keep ≥ 3 sessions (34 kept ≥ 3 tapes; only 21 would keep ≥ 3 years). The 20 Nov first look (151 groups) joined neighbouring tapes even without a shared species; per species the counts are the same.
- New **session split** (26 species; 8,402 / 2,159 / 1,744 clips), both models rerun with unchanged settings. Macro-F1 on the same 26 species, tape split → session split: EfficientNet_05 0.515 → 0.252 ± 0.02 (3 seeds), Perch `first` 0.577 → 0.380, Perch `mean` 0.605 → 0.381. So the tape-level split was still optimistic: tapes from the same session leaked across train and test. Perch's lead holds and grows (0.38 vs 0.25). The session split is the Watkins reference from now on (`outputs/evaluation/session_vs_recording.csv`, README "Are the recordings independent sessions?").
- **Durations** (task 4, cleaned data): median clip 1.84 s, 13.1 % longer than 4.65 s → EfficientNet vs Perch `first` is the like-for-like comparison; Perch `mean` hears more audio on the longer clips. Noted in the README.
- **Subset chosen:** Barkley Canyon + Lime Kiln + Cape Elizabeth. Checkpoint email to Mohammed covers his five tasks and the subset; because of the deadline the download and the first experiment start now, and the subset changes if he prefers another one.
- **Download started** (`src/DCLDE/download.py`, MD5-checked, can be restarted): 732 files, 59.4 GB to the external drive. Lime Kiln and Cape Elizabeth: every annotated file; Barkley Canyon: the 441 files with killer whale or dolphin calls + 100 random humpback-only files (the other 692, about 40 GB, hold about one humpback call each). File list: `outputs/dclde/subset_files.csv`.

- **Checkpoint email sent** to Mohammed (after pushing 0e175b0). Lime Kiln is 250 kHz (file headers), not 150.
- **First DCLDE experiment** (`src/DCLDE/windows.py`, `experiment.py`, `perch.py`): 7,790 windows of 5 s at 32 kHz. Test PR-AUC, by file → held-out deployment: Barkley 0.998 → 0.64 (EfficientNet) / 0.996 → 0.51 (Perch), Lime Kiln 0.990 → 0.73 / 0.983 → 0.84, Cape Elizabeth 0.984 → 0.81 / 0.979 → 0.81. Validation stays at 0.98-0.99, so it gives no warning.
- **Why it fails:** negative types missing from training (Barkley's dolphins: 76-81 % called killer whale; Cape Elizabeth's HARP noise 71 %), thresholds that don't transfer (EfficientNet recall 0.30 on Lime Kiln), and Perch embeddings that encode the site (98 % same-site neighbours, site predictable at 99.9 %). Many top false positives at Cape Elizabeth and Lime Kiln look like unannotated killer whale calls (by eye).
- **First tries to make it more reliable** (`src/DCLDE/improve.py`, tested on the held-out deployment's other days, README "Can it be made more reliable?"):
  - Per-site normalisation from 500 random unlabelled windows per deployment: mixed. PR-AUC Perch / EfficientNet: Barkley 0.48 → 0.56 / 0.61 → 0.65, Lime Kiln 0.83 → 0.87 / 0.75 → 0.87, Cape Elizabeth 0.79 → 0.78 / 0.79 → 0.73.
  - **A few labelled windows from the new deployment are what works:** 5 killer whale + 5 other windows in training → Perch 0.89-0.93. A classifier on those windows alone (no other deployments) is as good or better in all 12 cases: 0.90-0.96 with 5 per class, 0.93-0.97 with 20. So what transfers is the Perch embedding, not the classifier trained elsewhere.
  - Threshold from a few local windows (no retraining): only fixes EfficientNet on Lime Kiln (F1 0.40 → 0.62-0.69).
  - Listening to the top-scoring "negatives" (77 clips exported): dropped, by ear they couldn't be told apart from real killer whale calls. Missing labels stay a hypothesis (by eye).

## 2026-12-06: Second round: confidence intervals, missing-label check, which windows to label, Watkins clips, EfficientNet with local windows
- Label rules checked once more: other-event windows that overlap any killer whale annotation (uncertain ones too) are dropped, and background windows keep ≥ 1 s from every annotation. So the suspected missing labels are not label noise we made ourselves.
- **Confidence intervals** (`src/DCLDE/checks.py ci`, resampling whole recording days 1,000 times): a single held-out PR-AUC is very uncertain (Barkley Canyon EfficientNet 0.64, interval 0.31-0.84), paired differences are informative. Beyond noise: EfficientNet better than Perch on Barkley Canyon (+0.13); per-site normalisation helps Perch on Barkley Canyon (+0.08) and Lime Kiln (+0.04) and EfficientNet on Lime Kiln (+0.12), hurts EfficientNet on Cape Elizabeth (−0.07); 5 + 5 local windows: +0.09 to +0.38 everywhere; local-only better than the local windows added to the other deployments' data only on Lime Kiln.
- **Missing labels, without listening** (`checks.py labels`: time to the nearest annotated killer whale call): Barkley Canyon's false positives are real errors (dolphins, mostly more than an hour from any call). At Cape Elizabeth the top false positives sit a median 11-21 s from an annotated call (all negatives 76 s); leaving out the negatives within 1 min raises PR-AUC by 0.03-0.07. At Lime Kiln EfficientNet's top errors are next to calls (median 9 s), Perch's are not. Found on the way: Cape Elizabeth's UTC column is the file's start, not the call's.
- **No labels from the new deployment:** the rank average of EfficientNet and Perch is better than both on Lime Kiln and Cape Elizabeth, between them on Barkley Canyon. Watkins dolphin + killer whale clips (Perch embeddings from Phase 1) added to the training: Barkley Canyon 0.56 → 0.65 (beyond noise; its dolphins called killer whale 81 % → 56 %), the others +0.01 to +0.03. AdaBN for EfficientNet (BatchNorm statistics from the new deployment's unlabelled windows): Lime Kiln 0.74 → 0.87, the others slightly worse, like per-site normalisation.
- **A few labels** (`src/DCLDE/fewshot.py`): one window per k-means cluster of the embeddings is the best way to choose which windows to label (10 windows: 0.94, random 0.92; with rare killer whales 0.90 vs 0.88); about 20 windows are enough (0.92-0.95). The other deployments' data added with a small weight: ±0.01, not beyond noise. EfficientNet fine-tuned on the same windows: 0.83-0.92 (5 per class) / 0.88-0.94 (20), below Perch on every deployment (0.90-0.96 / 0.93-0.97); trained on the local windows alone (from ImageNet weights) only 0.67-0.73 with 5 per class, so EfficientNet needs the other deployments as a starting point, Perch doesn't.

## 2026-12-06/07: Two more deployments, everything rerun with five held-out tests
- **Results report sent** to Mohammed (6 Dec, after pushing 602f633): first experiment, first tries, second round.
- **Download:** Strait of Georgia (40 files, 3.2 GB; 24 at 64 kHz, 16 at 128 kHz) and Tekteksen (143 files, 5.9 GB; all 128 kHz FLAC, although the paper says decimated to 64 kHz). `download.py` now adds deployments to the existing file list. 16,546 windows (was 7,790); the old windows are unchanged, so only the new ones were embedded (64 old ones re-embedded as a check: identical).
- **Held-out PR-AUC with four training deployments** (first version, two), EfficientNet / Perch: Barkley Canyon 0.63 / 0.69 (0.64 / 0.51), Lime Kiln 0.92 / 0.96 (0.73 / 0.84), Cape Elizabeth 0.85 / 0.87 (0.81 / 0.81), Strait of Georgia 0.94 / 0.98, Tekteksen 0.85 / 0.93. Beyond day-to-day noise: Perch gains on all three first deployments (+0.06 to +0.18), EfficientNet on Lime Kiln and Cape Elizabeth; Perch is ahead of EfficientNet everywhere (beyond noise at Strait of Georgia and Tekteksen).
- **Every combination of training deployments** (`src/DCLDE/scaling.py`, Perch): the mean rises with each added deployment at every site (Barkley Canyon 0.59 → 0.69, Tekteksen 0.85 → 0.93), and which ones matters too: Strait of Georgia alone beats all four together for the other four sites.
- **Why it fails:** Barkley Canyon's dolphins are still called killer whale (85-93 %; the added deployments have almost no other biological sounds). Thresholds still don't transfer (EfficientNet at Tekteksen: recall 0.33). The embedding still encodes the site (91 % same-deployment neighbours, chance 25 %), but the three Salish Sea sites overlap in the UMAP, and they transfer best.
- **Tekteksen's labels look incomplete** (by eye, spectrograms): its top false positives are background windows with clear calls, and 4 of 6 random killer whale windows show no visible call. Probably why it is the hardest site even by file (0.90 / 0.93). Noted in `deployments.csv`; its annotation times are worth checking.
- **Changed conclusion:** at Strait of Georgia and Tekteksen, 5 + 5 local windows alone are worse than no local labels (0.88 vs 0.98 / 0.94, beyond noise). Keeping the other deployments' data in the training fixes this (+0.06 at both) and changes little elsewhere: 20 windows chosen per k-means cluster + the other deployments give at least 0.94 everywhere (balanced pool).
- **Smaller results:** per-site normalisation now helps only at Barkley Canyon (+0.11 / +0.13); the rank average of both models beats EfficientNet, not Perch; Watkins clips help only on the outer coast (not beyond noise); AdaBN no longer helps; EfficientNet fine-tuned on the local windows stays below Perch with the same windows + the other deployments; a threshold from 5 local windows per class fixes EfficientNet at Tekteksen (F1 0.53 → 0.75) but can hurt elsewhere.
- Checks: the regularisation strength (C) sits at the edge of the grid (0.001) everywhere, but a wider grid changes validation by ≤ 0.001 and held-out by ≤ 0.02, so the grid is kept. Three silent windows (all-zero audio) get finite, identical Perch embeddings (a warning only).

## 2026-12-07: Tekteksen's labels checked against the audio
- **Annotation times are right** (`checks.py timing`): for 1,000 annotated calls per deployment, the energy (1-12 kHz, above each frequency's median) in the annotated span peaks when it is not shifted (within 0.3 s at all five deployments, 0.0 s at Tekteksen), for calls in the first and the second half of the files, so no clock offset or sample-rate drift. File names, headers (128 kHz, 300 s) and UTC agree too.
- **The "empty" killer whale windows were a display problem:** zoomed to 0-3 kHz, the 4 of 6 random killer whale windows that looked empty hold faint calls (0.7-1.6 kHz) inside the annotated spans.
- **One encounter is annotated only in part** (`checks.py gaps`, Perch run along every Tekteksen and Strait of Georgia file, 5 s windows every 2.5 s, trained on the other deployments): two files of 11 July 2022 stop being annotated after 55 s and 138 s while the calls go on (Perch calls 77 % of the later windows killer whale; clear calls by eye, `annotation_gaps.png`). 36 of our background windows come from there, 26 of Perch's top 50 negatives; without them PR-AUC rises by 0.01 (Perch 0.928 → 0.940, EfficientNet 0.853 → 0.865). Elsewhere Tekteksen's unannotated audio is called killer whale in 2.5 % of the windows (Strait of Georgia 5.8 %).
- **So the earlier "labels look incomplete" was too strong:** Tekteksen is hard mainly because its calls are hard to detect (Perch finds 60 % of the windows with an annotated call, Strait of Georgia 87 %). Its "abiotic" annotations are 5 s snippets at the start, middle and end of each file, not events. README and `deployments.csv` corrected.
- Code: `checks.py timing` and `gaps`, `perch.py embed_sliding` (21,777 windows; 47 min on the CPU).

## 2026-12-08/09: Final report
- **Five-deployment follow-up sent** to Mohammed (8 Dec). His feedback (7 Dec): write the final report (data preparation and cleaning, Watkins experiments, DCLDE dataset and protocol, five-deployment results, main failure cases, few-shot adaptation, limitations and next steps); keep the few-shot windows strictly apart from the test days and keep the three settings (no information, unlabelled audio, a few labels) apart; being close to an annotated call does not prove a missing label (check spectrograms, listen to a sample); balanced windows are fine for now, long recordings and false alarms per hour come later.
- **Report written** in the department's template: 11 pages, 4 figures, 4 tables, 19 references, with the declaration on the use of generative AI as an appendix. To be discussed with Mohammed before submission (deadline 10 Dec, 23:59).
- **Checked for the report:** the few-shot labelled windows come only from the held-out deployment's validation days and all results only from its other days; no sound file is on both sides (0 of 893). Per-site normalisation takes its 500 unlabelled windows from all files (about 78 % from test days), so the unlabelled-audio and few-label settings are transductive; the report says so. No listening check yet: the missing-label evidence rests on spectrograms and model scores, also stated.
- **References checked one by one** against Crossref, arXiv, PMLR/JMLR and PyPI, including the claims each one is cited for (full texts of Perch 2.0 and the cascade paper): two details corrected (perch-hoplite 1.0.2 is from June 2026; page range instead of an unconfirmed article number), one sentence about the Watkins database reworded to what the paper says. Abbreviations are now spelled out at first use, as the template asks.
- **11 Dec:** every citation compared with what its source actually says (abstracts, open full texts): 15 of 19 fit; the 4 sentences that said more than their source ([2], [3]/[4], [12], [14]) were reworded.
- **11 Dec:** every number in the report traced back to the run outputs (result CSVs, Watkins data tables, code) and recomputed where possible; 9 small corrections (e.g. nine, not ten, rare Watkins species; validation days hold 20 % of the windows, not of the days; Table IV Tekteksen 0.93; the Watkins-clip gain needed the killer whale clips too).
- **12 Dec:** every statement and conclusion checked against its evidence. Two new checks: Watkins paired bootstrap (`src/Perch/compare_ci.py`: Perch − EfficientNet +0.13 macro-F1 on unseen sessions, 95 % CI 0.06-0.22; +0.06 on unseen recordings, −0.004-0.12) and Tekteksen's call frequencies (`checks.py freq`: 65 % of its killer whale boxes end below 1.6 kHz, under 1 % elsewhere). Overclaims toned down: the validation threshold fails only for EfficientNet at Tekteksen, missing labels cost about 0.01, Perch with 32 clips per species matches (not beats) EfficientNet. Layout: tables never split across pages, headings move with their first paragraph. README: the DCLDE data folders shown as a tree like Watkins' (audio per deployment, windows, embeddings), and the pipeline split into Watkins (`Preprocess.ipynb`, Watkins only) and DCLDE (scripts: rules → download → windows → Perch embeddings; spectrograms computed on the fly, not saved).
- Chosen recipe for a new deployment (as Mohammed asked, one approach): Perch 2.0 + per-site normalisation + the other deployments' data + about 20 windows chosen per k-means cluster (PR-AUC 0.94-0.97, mean 0.95).

## Next
- Discuss the report with Mohammed and submit it (10 Dec); oral exam on 14 Dec.
- Barkley Canyon (dolphins) is still the weak spot: dolphin negatives from more sources, or another outer-coast deployment.
- MSc thesis: the chosen recipe on long continuous recordings (false alarms per hour), a real labelling loop (k-means choice, label, retrain), a listening check of the disputed windows by an experienced annotator.
- Later, only if they answer a specific question: more models (BirdNET, SurfPerch, AVES), Hoplite active learning, fine-tuning Perch.

## Environment

| Item | Version / value |
| --- | --- |
| OS | Windows 11 Pro (10.0.26300), Smart App Control off |
| CPU / RAM | Intel i7-14650HX (16 cores) / 16 GB |
| GPU | NVIDIA GeForce RTX 5050 Laptop, 8 GB, compute 12.0, driver 617.14 |
| Python | 3.12.10, venv in `.venv/` |
| PyTorch | 2.11.0+cu128 (torchvision, torchaudio) |
| Other | numpy 2.5, pandas 3.1, scikit-learn 1.9, librosa 1.0, soundfile, matplotlib 3.11, seaborn 0.13 |
| Perch env | `.venv-perch`: perch-hoplite 1.0.2, TensorFlow 2.21 (CPU), umap-learn 0.6 |
| WSL2 | not installed (not needed so far) |
| Data | external USB drive `D:\UNI&WORK\Watkins` (ADATA HV620S, 1 TB) |
