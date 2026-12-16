# ecgrobust

A reusable framework for testing how wearable single-lead ECG classifiers hold up under real recorded noise,
with atrial fibrillation (AF) detection as the worked example.

Author: Tejas Menneni, Columbus State Community College.

**[Try the live demo](https://tsfire99-bot.github.io/wearable-ecg-noise-stress-test/demo/)**: add recorded noise to an ECG in your
browser and watch the detectors change their answers.

![How performance changes as noise rises](outputs/figures/fig2_beat_detection.png)

Archived on Zenodo: [doi:10.5281/zenodo.24042752](https://doi.org/10.5281/zenodo.24042752) (all versions). The Physiological Measurement manuscript cites v1.0.6 ([doi:10.5281/zenodo.24403832](https://doi.org/10.5281/zenodo.24403832)), which contains the revision analyses added in v1.0.4 (v1.0.3, [doi:10.5281/zenodo.24352330](https://doi.org/10.5281/zenodo.24352330), added the first external noise analysis); an earlier manuscript draft cites v1.0.2 ([doi:10.5281/zenodo.24042753](https://doi.org/10.5281/zenodo.24042753)).

| Role | Dataset | What it gives the study |
|---|---|---|
| Development + internal test | PhysioNet/CinC 2017 (8,528 AliveCor single-lead ECGs, 300 Hz, 9–60 s) | Realistic consumer-device recordings |
| External test | PTB-XL v1.0.3, lead I only, resampled 500→300 Hz (21,799 ECGs, 18,869 patients) | Different device, hospital and population; patient IDs |
| Noise | MIT-BIH Noise Stress Test Database (bw, ma, em), resampled 360→300 Hz | Real baseline wander, muscle artifact and electrode motion |

The study compares four models: a single-threshold rule on beat irregularity (RMSSD / mean RR), logistic regression,
gradient boosting (LightGBM), and a 1-D residual CNN on the raw signal.

## Key results

Full run, 5 seeds; 95% bootstrap CIs are in `outputs/tables/`.

- Clean internal AUROC: CNN 0.984, gradient boosting 0.981, logistic regression 0.972, rule 0.848. On PTB-XL the learned models reach 0.987–0.990 and the rule 0.926.
- Under electrode motion at −6 dB, AUROC drops by 0.09–0.12 for the learned models and by 0.30 for the rule. The CNN and gradient boosting do not differ significantly.
- The models fail in opposite directions. Beat-based models lose specificity and raise false alarms (gradient boosting 0.98 → 0.82); the CNN loses sensitivity and misses AF (0.85 → 0.42).
- Noise augmentation leaves clean performance unchanged and adds up to 0.030 AUROC under severe noise, but only for the noise types it contains (`rev_augablation.csv`).
- The failure directions replicate on PTB-XL corrupted with the full noise grid (`scripts/external_noise.py`): under electrode motion at −6 dB the rule's specificity falls 0.91 → 0.38 and the CNN's sensitivity 0.86 → 0.50.
- The false alarms start in beat detection. Against cardiologist annotations the R-peak detector adds about 15 spurious beats per minute at −6 dB electrode motion (`rev_rpeak_validation.csv`).
- A diagnostic test confirms it. Giving gradient boosting the beat positions from the clean signal cuts its false-positive rate at −6 dB electrode motion from 18.2% to 1.5% (`rev_oracle.csv`). This locates the cause; it is not a fix, because a real device has no clean copy of the signal. Sensitivity also falls, from 0.76 to 0.66.
- Training on noisy copies is something a developer could do. It lowers the same false-positive rate from 18.2% to 7.0% on the internal test set, but only from 13.9% to 12.4% on PTB-XL. On the internal set sensitivity also falls, from 0.76 to 0.66; on PTB-XL it does not (`failure_modes.csv`, `rev_external_grid.csv`).
- A quality threshold set on CinC training data withholds 0–52% of clean PTB-XL recordings, depending on the measure (`selective_thresholds.csv`). **Correction (2026-12-16):** for the worst measure, nearly all of this is recording length, not the device. CinC recordings are mostly 30 s long and PTB-XL recordings 10 s. With thresholds set on CinC recordings cut to 10 s, the range is 0–12%, and the worst measure drops from 51.5% to 5.5% (`scripts/filter_score_check.py`, `filter_score_check.csv`). v1.0.6 and the submitted manuscript predate this check.
- Exploratory, 2026-12-16: on 10 s PTB-XL recordings, the mean of NeuroKit2's averageQRS index barely separates clean recordings from the same ones at −6 dB (AUROC 0.59 for electrode motion, 0.50 for muscle artifact). A beat-shape correlation that is not rescaled within the recording reaches 0.95 and 0.93 (`averageqrs_separation.csv`).
- Exploratory, 2026-12-16, negative result: keeping an alarm only when a second beat detector also leads to an AF call did not clearly beat a stricter threshold at the same sensitivity, for any of three detectors (`second_detector_check.csv`).

## Architecture

```mermaid
flowchart TD
    C[CinC 2017<br/>8,528 ECGs] --> P[prepare: one lead, 300 Hz]
    X[PTB-XL lead I<br/>21,799 ECGs] --> P
    M[NSTDB noise<br/>bw, ma, em] --> P
    P --> S[split: 80% train, 20% test,<br/>test IDs hashed and locked]
    S --> F[features.py: beat detection,<br/>RR, P-wave and QRS features]
    S --> R[cnn.py: raw 9 s windows]
    F --> T[models.py: rule, logistic regression,<br/>LightGBM; five seeds]
    R --> T
    P --> N[noise.py: first half of each noise record<br/>for training augmentation]
    N --> T
    T --> U{unlock-test<br/>timestamp and frozen model list}
    U --> E[evaluate: internal test and PTB-XL]
    P --> N2[noise.py: second half of each noise record,<br/>18 noise conditions]
    N2 --> E
    E --> O[report: tables, figures,<br/>bootstrap intervals, paired tests]
    E --> D[build_demo.py: browser demo]
```

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q                                            # unit tests (metrics match scikit-learn, exact SNR, etc.)
python -m ecgrobust all --config configs/smoke.yaml --unlock   # 4-minute synthetic end-to-end check
```

Full study:

```bash
python scripts/download_data.py                       # ~1.8 GB from physionet.org
python -m ecgrobust prepare
python -m ecgrobust split                             # the 20% internal test set, made once
python -m ecgrobust features
python -m ecgrobust train                             # resumable; --models cnn to run one model
python -m ecgrobust unlock-test                       # only when model development is finished
python -m ecgrobust evaluate
python -m ecgrobust report
```

`scripts/finish_study.py --config <cfg> --train-log <log>` can instead wait for training to finish, check that every
CNN converged, and then run the last three stages unattended.

External replication under noise (added for the journal version; about 3.5 h on a laptop CPU). It corrupts PTB-XL
lead I under electrode motion at +6, 0 and −6 dB and muscle artifact at −6 dB, scores the stored models unchanged, and
writes `outputs/tables/external_noise.csv` and `external_noise_paired.csv`:

```bash
python scripts/external_noise.py --config configs/local.yaml --check   # confirms the stored results reproduce
python scripts/external_noise.py --config configs/local.yaml
```

Revision analyses (journal revision; each script is resumable and writes to `outputs/revision/` and
`outputs/tables/`). On an 8-core laptop CPU they take about a day in total, most of it CNN scoring:

```bash
python scripts/audit_data.py --config configs/local.yaml               # leakage, duplicates, PTB-XL label audit
python scripts/external_noise.py --config configs/local.yaml           # full 18-condition PTB-XL grid
python scripts/internal_revision.py --config configs/local.yaml all    # extra noise draws, alternative generators,
                                                                       # clean-signal R peaks, regional noise, CNN thresholds
python scripts/rpeak_validation.py --config configs/local.yaml         # 7 detectors vs MIT-BIH expert beat annotations
python scripts/detector_ablation.py --config configs/local.yaml        # feature models refitted on other detectors
python scripts/selective_prediction.py --config configs/local.yaml     # 7 quality measures, coverage-risk, transfer
python scripts/filter_score_check.py --config configs/local.yaml       # quality thresholds matched for recording length
python scripts/averageqrs_check.py --config configs/local.yaml         # what the mean averageQRS index measures
python scripts/second_detector_check.py --config configs/local.yaml    # can a second beat detector confirm alarms?
python scripts/natural_noise_afdb.py --config configs/local.yaml       # naturally noisy Holter recordings (AFDB)
python scripts/augmentation_ablation.py --config configs/local.yaml all-tabular
python scripts/augmentation_ablation.py --config configs/local.yaml train-cnn --cnn-seeds 0 1 2
python scripts/augmentation_ablation.py --config configs/local.yaml evaluate
python scripts/revision_stats.py --config configs/local.yaml           # all revision tables + docs/revision_results.md
python scripts/make_revision_figures.py --config configs/local.yaml
python scripts/make_supplement_items.py                                # supplementary tables from the result files
```

The MIT-BIH Arrhythmia Database (`mitdb`) and MIT-BIH Atrial Fibrillation Database (`afdb`) are read from
`<raw_dir>/mitdb` and `<raw_dir>/afdb`; download them from PhysioNet first.

On Windows, keep the virtual environment on a short path (e.g. `C:\venvs\ecg`); pip fails on paths longer than 260 characters.

## Where each main number comes from

After the full study and the revision analyses above, each number can be read from one file in `outputs/tables/`. "EM −6 dB"
is electrode motion at −6 dB; models use standard training unless stated.

| Result | Value | File | Made by |
|---|---|---|---|
| Clean AUROC, internal and PTB-XL | CNN 0.984, gradient boosting 0.981 internal | `main_internal.csv`, `main_external.csv` | `python -m ecgrobust report` |
| Gradient boosting false-positive rate, EM −6 dB, internal | 18.2% (clean 2.4%) | `failure_modes.csv` | `python -m ecgrobust report` |
| Same, beat positions taken from the clean signal (diagnostic test) | 1.5% | `rev_oracle.csv` | `internal_revision.py`, `revision_stats.py` |
| Same, trained with noise, internal | 7.0% | `failure_modes.csv` | `python -m ecgrobust report` |
| Same, trained with noise, PTB-XL | 12.4% (standard training 13.9%) | `rev_external_grid.csv` | `external_noise.py`, `revision_stats.py` |
| Sensitivity, EM −6 dB, four new noise draws | gradient boosting 0.760, CNN 0.419 | `rev_primary.csv` | `internal_revision.py`, `revision_stats.py` |
| Spurious beats per minute, EM −6 dB | about 15 | `rev_rpeak_validation.csv` | `rpeak_validation.py`, `revision_stats.py` |
| Clean PTB-XL withheld by CinC quality thresholds | 0–52% | `selective_thresholds.csv` | `selective_prediction.py` |
| Same, thresholds set on CinC recordings cut to 10 s | 0–12% | `filter_score_check.csv` | `filter_score_check.py` |

False-positive rate is 1 − specificity.

| Setting | Value (`configs/default.yaml`) |
|---|---|
| Noise types | baseline wander, muscle artifact, electrode motion |
| Noise levels (SNR) | 24, 18, 12, 6, 0 and −6 dB |
| Model training seeds | 0, 1, 2, 3, 4 |
| Train/test split seed | 2017 |
| Test noise seed | 4242 |
| Noise-training seed | 777 |
| Bootstrap seed | 99 |

## Design decisions

**Labels.** The binary task is AF vs not-AF (Normal + Other), with the noisy class `~` dropped. The four-class
model and the official challenge score, mean(F1<sub>N</sub>, F1<sub>A</sub>, F1<sub>O</sub>), are there for comparison with
earlier work. The data ship with three label versions: `REFERENCE-original.csv` (5,154 N / 771 A / 2,557 O / 46 ~),
`REFERENCE.csv` (5,050 / 738 / 2,456 / 284, the version most papers report) and the post-challenge relabel
`REFERENCE-v3.csv` (5,076 / 758 / 2,415 / 279). The default is `REFERENCE.csv`; set `data.cinc2017.reference` to
rerun on v3 as a sensitivity analysis. The pipeline logs which file it loaded and its class counts.

**Internal test lock.** `split` stratifies on the four original classes, so the AF fraction matches, and writes
`splits.json` with a SHA-256 hash of the test IDs. It refuses to overwrite an existing split. Training code asserts that
no test ID reaches it, and `evaluate` refuses to run until `unlock-test` has been called. That call records a timestamp
and the list of frozen model files, which documents that the test set was used once.

**No patient IDs in CinC 2017.** CV folds and the hold-out split are at the record level, which the paper lists as a
limitation. External confidence intervals on PTB-XL use a patient-level cluster bootstrap.

**Features** (`src/ecgrobust/features.py`). Signals go through NeuroKit2 cleaning and automatic polarity correction,
then R-peak detection with artifact correction turned off, because correction would replace the irregular RR intervals
that define AF.
- RR irregularity: SDNN, RMSSD, pNN50, pNN20, CV, RMSSD/mean RR, Poincaré SD1/SD2/ratio, MAD, IQR, turning-point ratio, sample entropy, and COSEn (Lake & Moorman, designed for short AF series).
- Atrial activity: P-wave presence fraction, P/R amplitude ratio and its variability, PR-interval SD/CV (DWT delineation), and a delineation-free P-region template correlation.
- QRS consistency, mainly for the four-class task.
- No frequency-domain HRV, because LF/HF are not interpretable on 9–60 s recordings.
- Signal quality (`q_*`, not model inputs): NeuroKit2 averageQRS (used for abstention), Zhao 2018, kSQI, pSQI, basSQI.

**Tuning.** 5-fold CV on training data only, selected by AUPRC. `StratifiedGroupKFold` keeps the noisy copies of a
record in the same fold. All learners use class weighting. Platt scaling is fitted on the out-of-fold predictions; it is
monotone, so AUROC and AUPRC do not change, and it corrects the probability distortion from class weighting. The decision
threshold maximizes F1 on the calibrated out-of-fold predictions, so no threshold is ever set on test data.

**CNN.** Six residual blocks on z-scored 9 s windows. Each epoch uses one random crop per record, with random polarity
flips and gradient clipping, over a full 60-epoch one-cycle learning-rate schedule; the best epoch on an inner 15% split
is kept. At test time it averages probabilities over windows with a 3 s stride. The peak learning rate is chosen once by
5-fold CV (binary task, standard training, seed 0) and reused. Per-seed 5-fold out-of-fold prediction would cost about
6× more on a CPU, so the CNN's Platt calibration and threshold come from the inner 15% split
(`models.cnn.calibration: holdout`; set `oof` on a GPU).

Two earlier CNN versions were discarded before the test set was unlocked, and both are archived in `outputs/dev_archive/`.
The first (cosine schedule, 30 epochs) was still improving at its last epoch. In the second, early stopping fired during a
transient divergence near the peak learning rate. `scripts/check_cnn_converged.py` now refuses to unlock the test set
unless every CNN's validation curve has plateaued.

**Noise** (`src/ecgrobust/noise.py`). Power-based SNR ∈ {24, 18, 12, 6, 0, −6} dB. Each NSTDB record is split in time:
the first half is used only for training augmentation and the second half only for test corruption. For a given record,
noise type and realization, the same noise segment is used at every SNR with only its gain changed, and every model sees
the same corrupted signals, so comparisons are paired.

**Beat detection under noise.** R-peaks on the noisy signal are matched (±150 ms, AAMI EC57) to the peaks found on the
clean signal, which serve as a pseudo-reference because CinC has no beat annotations.

**Augmentation.** Feature models get one noisy copy of each training record (random noise type, SNR ~ U[−6, 24] dB),
generated from a deterministic table. The CNN gets on-the-fly corruption with p = 0.5 from the same noise partition.

**Abstention.** The report gives two views. The first is a coverage curve that discards the lowest-quality recordings
first within each condition. The second uses fixed thresholds set in advance at the 1st, 5th and 10th percentile of
training quality and reports how many recordings each noise level pushes into "inconclusive", along with accuracy on the
rest. A device designer would deploy the second kind.

**Statistics.** Five seeds per model. The point estimate is the mean of the per-seed metrics, ± their SD. The 95% CI
comes from 1,000 bootstrap replicates of the test records, averaging the per-seed metrics within each replicate. All
models and conditions share the same replicate indices, so differences (model vs model, noisy vs clean, augmented vs
standard) are paired bootstrap tests, Holm-adjusted within each family.

## Outputs

`outputs/tables/` holds the tables listed at the top of `src/ecgrobust/report.py`: cohorts, main results, failure modes
(sensitivity and specificity per condition), external subgroups, the four-class score, noise degradation, paired tests,
augmentation effect, beat detection, performance stratified by beat-detection quality, abstention, calibration, and SHAP
importance and rank stability, plus `summary.md`.

| File in `outputs/figures/` | Content |
|---|---|
| `fig1_noise_{auroc,auprc,f1}.png` | Metric vs SNR, one panel per noise type, 95% CI bands |
| `fig2_beat_detection.png` | NeuroKit2 R-peak F1 vs SNR; classifier AUROC vs beat-detection F1 |
| `fig3_augmentation_auroc.png` | Standard (solid) vs noise-augmented (dashed) training |
| `fig4_abstention.png` | F1 on retained recordings vs fraction abstained |
| `fig5_calibration.png` | Reliability curves, clean vs electrode motion |
| `fig6_shap.png` | Gradient-boosting SHAP importance, and how it shifts with noise |

## Browser demo

`docs/demo/` is a static page. The beat detector, the single-rule model and the seed-0 CNN run in JavaScript; LightGBM
answers are computed in advance by the study code. The page has 12 recordings, a seeded random draw (four per rhythm label)
of 30 s recordings from the test split. `scripts/build_demo.py` exports the data and needs the trained models.
`scripts/test_demo.py` checks that the JavaScript gives the same beats and answers as the Python pipeline on all 228
combinations of recording and noise.

The ECGs, labels and noise in `docs/demo/assets/` come from the CinC 2017 and NSTDB databases, which PhysioNet distributes
under the Open Data Commons Attribution License 1.0. The noise is resampled to 300 Hz.

## Compute

Measured on an 8-core laptop CPU (no GPU), plugged in:
- Feature extraction: 45 min.
- Feature models: ~45 min.
- CNN: 21 fits at ~25–37 min each, ≈ 11 h.
- Evaluation: 82 min.
- Report: 2.6 h.

A GPU should shorten the CNN stage considerably (not measured here). Laptops with Modern Standby pause the run whenever the
screen turns off; `scripts/keep_display_on.py` keeps the display on until the run finishes. Every stage is resumable, and
CNN cross-validation folds are checkpointed.

## Reproducibility

Every random process is seeded from `configs/default.yaml`. Exact package versions are in `requirements.txt` and
`pip-freeze.txt`, and each run writes `environment_*.json`. A tagged release archived on Zenodo (`.zenodo.json`,
`CITATION.cff`) gives the code a DOI.

## Data availability

All data are openly available from PhysioNet: the PhysioNet/Computing in Cardiology Challenge 2017
(https://doi.org/10.13026/D3D0-0F49), PTB-XL v1.0.3 (https://doi.org/10.13026/KFZX-AW45), and the MIT-BIH Noise
Stress Test Database (https://doi.org/10.13026/C2HS3T). No new data were collected.

The manuscript isn't included here. `scripts/build_manuscript_docx.py` and
`scripts/build_supplement_docx.py` build the submission Word files, `scripts/docx_to_pdf.ps1` exports them to PDF, and
`scripts/make_flow_diagram.py` draws the participant flow diagram (`fig0_flow.png`). The TRIPOD+AI reporting
checklist, the submission checklist and a medRxiv form guide are in `docs/`.
