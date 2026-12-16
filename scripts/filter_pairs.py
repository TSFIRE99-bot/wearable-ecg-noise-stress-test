"""Blinded test: can a person see what the average-QRS quality filter sees?

    python scripts/filter_pairs.py make  --config configs/local.yaml
    python scripts/filter_pairs.py score --config configs/local.yaml --answers <downloaded answers csv>

The filter withholds a recording when its NeuroKit2 average-QRS score is below the 5th percentile of the clean CinC
2017 training recordings. On clean PTB-XL lead I it withholds about half of all recordings.

Plan, fixed before anyone judged a pair (see docs/blinded_pairs_plan.md):
  * 20 boundary pairs. Pair 1 is the lowest-scoring accepted recording against the highest-scoring rejected one;
    pair k uses the k-th of each. No patient appears twice.
  * 20 wide pairs, the positive control: one recording drawn at random from the top 10% of all scores, one from the
    bottom 10%. If these cannot be told apart either, the score does not track anything the reader can see.
  * Pair 1 comes first; the other 39 are shuffled. Sides are random. The page holds no record names, scores or answers.
  * For each pair the reader says which recording the filter rejected, how sure they are and what they went by.
  * Primary result: the number correct among the 20 boundary pairs, exact two-sided binomial test against 50%.
    Secondary: the same for the wide pairs, accuracy by confidence, and which measured features separate the two
    sides. A result near 50% is reported as it is.

`make` writes outputs/filter_pairs/blinded_pairs.html and outputs/filter_pairs/key.csv (do not open the key first).
`score` writes outputs/tables/filter_pairs_{answers,result,features}.csv.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecgrobust.data import load_dataset  # noqa: E402
from ecgrobust.utils import Paths, load_config  # noqa: E402

N_PAIRS = 20
SEED = 20261216
TEMPLATE = Path(__file__).with_name("filter_pairs_page.html")


def scores_and_threshold(paths):
    q = pd.read_parquet(paths.root / "revision" / "quality_scores.parquet", columns=["condition", "record_id", "avgqrs"])
    thr = float(np.nanpercentile(q[q.condition == "internal__train_clean"].avgqrs, 5))
    s = q[q.condition == "external__clean"].set_index("record_id").avgqrs.dropna()
    return s, thr


def choose_pairs(s, thr, patient):
    rng = np.random.default_rng(SEED)
    used = set()

    def take(ids):
        for r in ids:
            if patient[r] not in used:
                used.add(patient[r])
                yield r

    acc = take(s[s >= thr].sort_values(ascending=True).index)
    rej = take(s[s < thr].sort_values(ascending=False).index)
    rows = [dict(block="boundary", rank=k + 1, accepted=next(acc), rejected=next(rej)) for k in range(N_PAIRS)]
    top = take(rng.permutation(s.index[s >= s.quantile(0.9)]))
    low = take(rng.permutation(s.index[s <= s.quantile(0.1)]))
    rows += [dict(block="wide", rank=k + 1, accepted=next(top), rejected=next(low)) for k in range(N_PAIRS)]
    order = np.concatenate([[0], 1 + rng.permutation(len(rows) - 1)])
    key = pd.DataFrame(rows).iloc[order].reset_index(drop=True)
    key.insert(0, "pair", np.arange(1, len(key) + 1))
    key["rejected_side"] = rng.choice(["A", "B"], len(key))
    key["score_accepted"], key["score_rejected"] = s[key.accepted].to_numpy(), s[key.rejected].to_numpy()
    key["threshold"] = thr
    return key


def make(cfg, paths, outdir):
    ext = load_dataset(cfg, "external")
    s, thr = scores_and_threshold(paths)
    key = choose_pairs(s, thr, ext["meta"].patient_id)
    pairs = []
    for r in key.itertuples():
        a, b = (r.rejected, r.accepted) if r.rejected_side == "A" else (r.accepted, r.rejected)
        enc = []
        for rid in (a, b):
            x = np.nan_to_num(np.asarray(ext["signals"][rid], float))
            x = np.clip(np.round((x - np.median(x)) * 1000), -32767, 32767).astype("<i2")   # microvolts
            enc.append(base64.b64encode(x.tobytes()).decode())
        pairs.append({"pair": int(r.pair), "A": enc[0], "B": enc[1]})
    outdir.mkdir(parents=True, exist_ok=True)
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/", json.dumps({"fs": ext["fs"], "pairs": pairs}))
    (outdir / "blinded_pairs.html").write_text(html, encoding="utf-8")
    key.to_csv(outdir / "key.csv", index=False)
    print(f"{len(key)} pairs written to {outdir / 'blinded_pairs.html'}")


def visible_features(x, fs):
    """Noise level and baseline drift in millivolts, measured without using the filter's score."""
    x = np.nan_to_num(np.asarray(x, float))
    hf = sosfiltfilt(butter(4, 40, "highpass", fs=fs, output="sos"), x)
    lf = sosfiltfilt(butter(2, 0.5, "lowpass", fs=fs, output="sos"), x - x.mean())
    return {"noise level (40+ Hz, uV)": 1000 * 1.4826 * np.median(np.abs(hf - np.median(hf))),
            "baseline drift (below 0.5 Hz, peak to peak, uV)": 1000 * np.ptp(lf),
            "signal height (2nd-98th percentile, uV)": 1000 * (np.percentile(x, 98) - np.percentile(x, 2))}


def score(cfg, paths, outdir, tables, answers):
    key = pd.read_csv(outdir / "key.csv")
    ans = pd.read_csv(answers)
    df = key.merge(ans, on="pair", how="left", validate="one_to_one")
    if df.choice.isna().any():
        sys.exit(f"{int(df.choice.isna().sum())} pairs have no answer. Finish the page and download the file again.")
    df["correct"] = df.choice == df.rejected_side
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / "filter_pairs_answers.csv", index=False)

    rows = []
    for name, g in [("boundary (primary)", df[df.block == "boundary"]), ("wide (positive control)", df[df.block == "wide"])] + \
                   [(f"confidence: {c}", g) for c, g in df.groupby("confidence")]:
        t = binomtest(int(g.correct.sum()), len(g), 0.5)
        ci = t.proportion_ci(method="exact")
        rows.append(dict(group=name, n=len(g), correct=int(g.correct.sum()), share=g.correct.mean(), ci_lo=ci.low,
                         ci_hi=ci.high, p=t.pvalue, median_seconds=g.seconds.median()))
    res = pd.DataFrame(rows)
    res.to_csv(tables / "filter_pairs_result.csv", index=False)

    ext = load_dataset(cfg, "external")
    f = pd.read_parquet(paths.features / "external__clean.parquet")
    table = pd.DataFrame({r: visible_features(ext["signals"][r], ext["fs"]) for r in [*df.accepted, *df.rejected]}).T
    table["beat spacing (RMSSD / mean RR)"] = f.rr_rmssd_norm.reindex(table.index)
    table["beats found in 10 s"] = f.rr_n_beats.reindex(table.index)
    table["beat-shape agreement (mean correlation)"] = f.qrs_corr_mean.reindex(table.index)
    feat = []
    for block, g in df.groupby("block"):
        for c in table:
            a, r = table.loc[g.accepted, c].to_numpy(), table.loc[g.rejected, c].to_numpy()
            ok = np.isfinite(a) & np.isfinite(r) & (a != r)
            hi = int((r[ok] > a[ok]).sum())
            feat.append(dict(block=block, feature=c, median_accepted=np.nanmedian(a), median_rejected=np.nanmedian(r),
                             pairs_rejected_higher=hi, pairs_compared=int(ok.sum()),
                             p_sign_test=binomtest(hi, int(ok.sum()), 0.5).pvalue if ok.any() else np.nan))
    feat = pd.DataFrame(feat)
    feat.to_csv(tables / "filter_pairs_features.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 20)
    first = df[df.pair == 1].iloc[0]
    print(f"Pair 1 (lowest accepted {first.score_accepted:.5f}, highest rejected {first.score_rejected:.5f}): "
          f"{'correct' if first.correct else 'wrong'}, confidence: {first.confidence}\n")
    print(res.round(3).to_string(index=False), "\n\nFeatures (12 unadjusted sign tests, descriptive):\n",
          feat.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "score"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--answers")
    ap.add_argument("--outdir", type=Path)
    ap.add_argument("--tables", type=Path)
    a = ap.parse_args()
    cfg = load_config(a.config)
    paths = Paths.from_cfg(cfg)
    outdir = a.outdir or paths.root / "filter_pairs"
    if a.step == "make":
        make(cfg, paths, outdir)
    else:
        if not a.answers:
            ap.error("score needs --answers")
        score(cfg, paths, outdir, a.tables or paths.tables, a.answers)


if __name__ == "__main__":
    main()
