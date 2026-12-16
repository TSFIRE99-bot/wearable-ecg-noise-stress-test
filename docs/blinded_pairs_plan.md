# Blinded pairs: can a person see what the quality filter sees?

Plan fixed on 2026-12-16, before anyone judged a pair.

## Question

The average-QRS filter, with its threshold set on CinC 2017, withholds 51.5% of clean PTB-XL recordings. Can a reader
tell a recording it just accepted from one it just rejected?

## Design

- **20 boundary pairs.** Pair 1 is the lowest-scoring accepted recording against the highest-scoring rejected one. Pair
  k uses the k-th of each. The scores within a pair differ by less than 0.0005 on a 0–1 scale.
- **20 wide pairs (positive control).** One recording drawn at random from the top 10% of scores and one from the bottom
  10%. Without these, a chance result on the boundary pairs could simply mean that the reader cannot judge ECG quality.
- Pair 1 comes first and the other 39 are shuffled. Which side is the rejected recording is random. No patient appears
  twice. The page shows no record names or scores.
- For every pair the reader picks the recording they think was rejected, even when guessing, says how sure they are
  (can't tell, leaning, sure), and can note what they went by.

## Analysis

- **Primary:** number correct among the 20 boundary pairs, exact two-sided binomial test against 50%. Fifteen or more
  correct, or five or fewer, gives p < 0.05.
- **Secondary:** the same for the wide pairs; accuracy by confidence; which measured features differ between the
  accepted and rejected recordings (noise level, baseline drift, beat spacing, beat count, beat shape, signal height;
  sign tests, unadjusted, descriptive).
- The result is reported whichever way it comes out.

## Limits

One reader who is not a clinician and who built the study. With 20 pairs, only a true accuracy of about 80% or more
would be detected reliably, so a chance result means "no large visible difference", not "no difference". The reader
knows the question being asked, but not the answers.

## Steps

1. Open `outputs/filter_pairs/blinded_pairs.html` in a browser and judge all 40 pairs. Do not open `key.csv`.
2. Download the answers and score them:

   ```
   python scripts/filter_pairs.py score --config configs/local.yaml --answers <path to filter_pairs_my_answers.csv>
   ```

3. The results are written to `outputs/tables/filter_pairs_*.csv`.
