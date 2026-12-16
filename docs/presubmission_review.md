# Pre-submission review: "Stress-testing wearable ECG atrial fibrillation classifiers with real recorded noise"

Target journal: Physiological Measurement (IOP). Review date: 2026-11-20. Three simulated reviewer perspectives, each
written as a critical referee would. Every point lists what was done about it. "Fixed" means the manuscript, supplement
or analysis changed; "Answered" means the existing text already handles it and the location is given; "Open" means it
needs the author.

## Reviewer 1: signal processing and measurement

**Summary judgement.** The noise model is well specified and the beat-detection analysis is now the paper's strongest
part. Main concerns were the realism of additive noise, the SNR definition and whether the CinC pseudo-reference is
valid.

| # | Issue | Severity | Resolution |
|---|---|---|---|
| 1.1 | Additive NSTDB noise on clean signals does not reproduce saturation, contact loss or noise that interacts with the signal. | Major | Answered and partly fixed: naturally noisy AFDB Holter recordings added (section 3.7); limitation states what additive noise cannot represent (4.1). |
| 1.2 | Power-based SNR differs from the QRS-amplitude scaling of the original NSTDB tool, so the −6 dB condition may not match the literature. | Major | Fixed: QRS-amplitude scaling and burst noise run as alternative generators (2.4, 3.2, table S10); conclusions unchanged. |
| 1.3 | Beat detection on CinC was measured against detections on the clean signal, not against annotations. | Major | Fixed: seven detectors scored against cardiologist annotations on the MIT-BIH Arrhythmia Database; pseudo-reference agrees with the expert reference within 0.004 F1 under heavy noise (3.4, table S11). |
| 1.4 | Results may be specific to the NeuroKit2 detector. | Major | Fixed: feature models refitted on Hamilton, Elgendi and Pan–Tompkins detections; same loss of specificity (3.5, table S12b). |
| 1.5 | Several detectors mark a point 50–65 ms after the annotated R peak; is the ±150 ms tolerance hiding errors? | Minor | Answered: constant offsets are reported (table S11) and do not change beat counts or RR intervals (supplementary methods). |
| 1.6 | Baseline wander: the CNN reads the unfiltered waveform, so "baseline wander is harmless" may not hold for it. | Major | Fixed: the text now reports that baseline wander left AUROC almost unchanged but lowered CNN sensitivity at the fixed threshold (0.849 to 0.696 internal; 0.863 to 0.766 PTB-XL), and the practical advice was corrected (3.2, 3.3, 4). |
| 1.7 | Noise was recorded from chest electrodes and applied to lead I and handheld recordings. | Minor | Answered in Limitations (4.1). |

## Reviewer 2: machine learning and validation

**Summary judgement.** Design and reporting are careful. Main concerns were post hoc hypotheses, resampling units,
multiplicity and whether the model comparison is fair.

| # | Issue | Severity | Resolution |
|---|---|---|---|
| 2.1 | Hypotheses were formed after seeing the internal results; testing them on the same data is circular. | Major | Fixed: internal primary comparisons use only the four fresh noise draws; table 1 labels every analysis as planned or post hoc; confirmatory claims rest on fresh draws, PTB-XL and AFDB (2.11, table 1, 4.1). |
| 2.2 | Bootstrap units: repeated measures of one recording across noise levels, seeds and draws must stay together. | Major | Answered: recordings (CinC) or patients (PTB-XL, MIT-BIH) are resampled with all their predictions; exactness of the call-rate estimator is stated (2.11). |
| 2.3 | Multiplicity across many conditions. | Major | Fixed: six designated primary comparisons, Holm-adjusted; everything else is labelled exploratory and interpreted by effect size (2.11, table 4). |
| 2.4 | Comparing sensitivity of two models at different thresholds may reflect threshold choice, not robustness. | Major | Fixed: the text shows both models start at almost the same clean operating point (3.3), and reports a sensitivity-target threshold (3.9). |
| 2.5 | How much of the variability comes from the noise segment, the training seed and the test sample? | Minor | Fixed: variance components reported; seed variability is largest (3.2, table S9, figure S3). |
| 2.6 | Leakage, duplicates and label definitions. | Major | Fixed: audit added (2.2, supplementary methods); duplicates within development set only; flutter exclusion changes metrics by < 0.01. |
| 2.7 | External AUROC may be inflated by an easy majority class. | Minor | Fixed: performance by rhythm statement added (3.1, table S8). |
| 2.8 | Only one CNN architecture; CNN extra draws limited to 0 and −6 dB; CNN ablation with three seeds. | Minor | Answered in Limitations (4.1) and Methods (2.4, 2.8). |
| 2.9 | Revision analyses ran under a different scikit-learn version. | Minor | Answered: stored models re-scored exactly; elastic-net setting disclosed (2.12, supplementary methods). |
| 2.10 | Claim that the CNN's failure is "mostly a threshold shift" (earlier draft). | Major | Fixed: noise-specific threshold recovers only part of sensitivity, AUROC falls, and regional noise locates the loss outside the QRS complexes (3.5, table S13). |

## Reviewer 3: clinical

**Summary judgement.** The clinical framing is now restrained. Main concerns were whether −6 dB is realistic, how
flutter is handled, and whether predictive values are presented responsibly.

| # | Issue | Severity | Resolution |
|---|---|---|---|
| 3.1 | How common are 0 and −6 dB conditions in real consumer recordings? | Major | Fixed: limitation added that the frequency is unknown and natural Holter noise was mostly milder, so the severest conditions are a stress test (4.1). |
| 3.2 | Atrial flutter is usually managed like AF; labelling it non-AF may distort results. | Minor | Answered: CinC labelling followed; flutter-only records reported separately and their exclusion changes metrics by < 0.01 (2.1, 3.1). |
| 3.3 | PPV depends on prevalence; test-set PPV misleads for screening. | Major | Fixed: hypothetical PPV and NPV at 0.5–10% prevalence, clearly labelled as illustrations (2.10, 3.9, table S18). |
| 3.4 | "Inconclusive" results: does abstention drop AF patients disproportionately, and does it differ by sex or age? | Major | Fixed: AF rejection ratio reported for seven measures; subgroup withholding by sex and age reported (3.8, table S16). |
| 3.5 | Which error is clinically worse depends on the setting; the paper should not decide it. | Minor | Fixed: Discussion states that the clinical judgement is outside the scope of a bench study (4). |
| 3.6 | No clinician involved. | Major | Open: the author plans to send the manuscript to cardiologists before submission (brief in docs/clinician_review_brief.md). Limitation states the absence (4.1). |
| 3.7 | Absolute language such as "costs nothing" or "can only be as robust as its detector". | Minor | Fixed: removed; claims are now conditional on the data shown. |

## Editorial and compliance checks

| Check | Status |
|---|---|
| Structured abstract (Objective, Approach, Main results, Significance), ≤ 250 words including headings | 248 words |
| Harvard references; every in-text citation listed and every listed reference cited | Checked by script after build |
| Double-anonymous version without author name, links or funding | Built by `--anonymous` |
| AI disclosure names every AI tool used | Unchanged |
| Novelty statement with comparison table | Introduction and table S5 |
| Data and code availability | All PhysioNet DOIs listed; code link present |

## Items the author must handle

1. **Code archive.** Done: release v1.0.6 with every revision script is archived at
   https://doi.org/10.5281/zenodo.24403832 and cited in the manuscript.
2. **Two references** could not be verified online and should be checked against the original sources: Elgendi et al
   (2010) and Engelse and Zeelenberg (1979). Moody and Mark (1983) follows PhysioNet's recommended citation for the
   AFDB.
3. **Clinical review** by cardiologists (see the brief); update the acknowledgements or author list afterwards.

## Analyses ready for the revision

**Noise-induced false alarms by sex and age (PTB-XL).** Exploratory, run after submission on the stored predictions
(`scripts/subgroup_false_alarms.py`; tables `outputs/tables/subgroup_false_alarms*.csv`). Use it if a reviewer asks
about fairness or the SAGER statement, for example as an extension of table S2. Gradient boosting, non-AF recordings,
−6 dB electrode motion:

- Sex: no difference (false-positive rate 14.0% in women, 13.9% in men; difference 0.1 points [−0.8, 1.0]).
- Age: 15.5% at ≥ 65 years against 12.8% below 65 (2.7 points [1.8, 3.5]). Most of the gap is present on clean data
  (1.9% against 0.3%); the noise-induced excess differs by 1.1 points [0.2, 2.0].
- Older patients did not receive more spurious beats (8.5 against 9.7 net extra beats per minute), but at the same
  number of extra beats their recordings were called AF more often (30.6% against 26.2% above 10 per minute). The age
  gap remains in sinus-rhythm recordings (2.4 points [1.5, 3.4]).
- Logistic regression shows the same age pattern; the rule shows the reverse; the CNN has almost no noise-induced false
  alarms. Missed AF by subgroup (the CNN's failure) has not been analysed yet.
- Caveats: not planned before the study, about 60 unadjusted comparisons, one noise draw per condition, and net extra
  beats only approximate spurious beats.

**Follow-up plan, fixed on 2026-12-13 before the new noise draws were generated.**

- *Primary comparison (the only one tested at α = 0.05 without adjustment):* gradient boosting, non-AF PTB-XL
  recordings, −6 dB electrode motion. Difference between patients aged ≥ 65 and < 65 in the noise-induced excess
  false-positive rate (noisy minus clean FPR of the same recording), averaged over four new noise draws (r1–r4).
  Draw r0 is excluded because the age hypothesis came from it. 95% CI and two-sided p from 1,000 patient-level
  bootstrap resamples.
- *Stability:* the same estimate for each draw r0–r4 separately, with its range and standard deviation.
- *Secondary (Holm-adjusted as one family):* every other comparison: sex, the other models and conditions, the
  r0-only estimates, and the mechanism checks (clean AF scores and RR irregularity by age, and the age gap after
  removing recordings coded with premature beats or sinus arrhythmia).

**Follow-up results (2026-12-13; `scripts/subgroup_noise_draws.py`, `scripts/subgroup_followup.py`,
`outputs/tables/subgroup_followup_*.csv`).** Regenerating draw r0 for 60 recordings reproduced the stored features
exactly before the new draws were made.

- Primary: the age gap in the noise-induced excess was 1.10 points [0.53, 1.67] (p < 0.001) on draws r1–r4
  (excess 14.2% at ≥ 65 against 13.1% below 65), the same size as on r0 (1.13).
- Stability: per-draw gaps 1.13, 1.12, 0.86, 1.61 and 0.80 points for r0–r4 (SD 0.37 across r1–r4); all positive.
- Mechanism: 13.7% of older and 8.0% of younger non-AF recordings carry a premature-beat or irregular-rhythm code
  (PVC, PAC, BIGU, TRIGU, SARRH, SVARR). Older patients' clean AF scores and RR irregularity were higher on average,
  but the medians were similar (irregularity median slightly lower in the older group), so the difference comes from
  a tail of irregular recordings. Without the coded recordings the excess gap halved to 0.58 points [−0.00, 1.14]
  and the clean gap fell from 1.6 to 0.9 points.
- Multiplicity: with 1,000 resamples the smallest bootstrap p is 0.001, so Holm over 64 secondary comparisons cannot
  go below 0.064 and nothing passes as planned. Rerun on 2026-12-16 with 10,000 resamples (`--resamples 10000`,
  `outputs/tables/subgroup_b10000/`): 32 of 64 survive Holm. For gradient boosting no sex comparison survives, and
  neither does the excess gap without coded recordings (0.58 points [0.02, 1.15], Holm p = 1). For the rule, four sex
  comparisons do survive: it raised fewer false alarms in women (3.9 points fewer at −6 dB electrode motion). The
  primary result is unchanged (1.10 points [0.53, 1.66], p = 0.0002).

## Correction needed: quality-threshold transfer is mostly recording length

Found on 2026-12-16, after submission (`scripts/filter_score_check.py`, `outputs/tables/filter_score_check.csv`). The
average-QRS index rescales beat distances within each recording, so its mean depends on the number of beats. CinC
recordings last 30 s at the median and PTB-XL recordings 10 s. Share withheld at the CinC 5th-percentile threshold:

| Measure | CinC test, whole | CinC test, cut to 10 s | PTB-XL clean, as submitted | PTB-XL clean, length-matched threshold |
|---|---|---|---|---|
| Average QRS | 5.2% | 46.0% | 51.5% | 5.5% |
| Two-detector agreement | 4.1% | 11.7% | 21.6% | 10.5% |
| Relative QRS-band power | 5.5% | 6.5% | 13.2% | 12.1% |
| Kurtosis | 5.3% | 11.2% | 2.1% | 0.8% |
| Baseline power | 5.5% | 3.7% | 2.8% | 3.1% |
| Learned | 4.3% | 6.6% | 3.0% | 1.7% |
| Fuzzy (Zhao) | 0.0% | 0.0% | 0.0% | 0.0% |

The reported numbers are right; the explanation "does not transfer between devices" is mostly wrong. It appears in the
abstract, H4, sections 3.8, 4 and 5, the novelty claim (table S5) and the cover letter. The error-direction and
beat-detection findings do not depend on it.

Two smaller points to fix in the same revision: state that the clean-signal R-peak experiment is a diagnostic test and
not a remedy, and report in the text that noise-augmented gradient boosting lost internal sensitivity at −6 dB
electrode motion (0.759 to 0.659), because the abstract says augmentation "reduced both errors".

## Two further exploratory checks (2026-12-16)

- **Mean averageQRS on short recordings** (`scripts/averageqrs_check.py`). On PTB-XL it hardly separates clean recordings
  from the same ones at −6 dB: AUROC 0.593 for electrode motion and 0.496 for muscle artifact, against 0.954 and 0.926
  for a beat-shape correlation that is not rescaled. On CinC it reaches 0.802 and 0.669. If a reviewer asks why this
  index helped abstention less than two-detector agreement, this is a likely reason. Not in the manuscript.
- **Second beat detector as a check on alarms** (`scripts/second_detector_check.py`). At −6 dB electrode motion the
  false-positive rate of gradient boosting fell from 18.2% to 6.7–8.6%, and sensitivity from 0.759 to 0.547–0.651. A
  stricter threshold at the same sensitivity gave 6.3–10.5%, and every interval for the difference included zero. The
  CNN as second opinion was better at −6 dB electrode motion only (1.0% against 2.3%, difference −1.3 points [−2.9,
  −0.2], unadjusted), at a sensitivity of 0.400. No remedy is claimed.
