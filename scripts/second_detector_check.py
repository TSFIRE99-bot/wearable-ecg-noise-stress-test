"""Can a second beat detector catch false AF alarms that come from falsely detected beats?

    python scripts/second_detector_check.py --config configs/local.yaml

Exploratory (post hoc, 2026-12-16; uses the internal test set of the main study). Gradient boosting, standard training.
An alarm is kept only if the model also calls AF when its features come from a second R-peak detector (each detector has
its own refitted model, from scripts/detector_ablation.py). Nothing is tuned: both must exceed their own threshold.

Requiring two positives always removes alarms, so fewer false alarms alone proves nothing. The comparison is with the
original model made stricter until its sensitivity equals that of the two-detector check *in the same condition*. That
threshold is read off the test data, which favours the comparison. A further row asks the convolutional network, which
uses no beat detector, for the second opinion.

Intervals: 2,000 bootstrap resamples of recordings within AF and non-AF, seeds averaged; unadjusted.
Writes outputs/tables/second_detector_check.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecgrobust.utils import Paths, load_config  # noqa: E402

CONDITIONS = ["internal__clean", "internal__em__+0dB__r0", "internal__em__-6dB__r0", "internal__ma__-6dB__r0"]
SECOND = ["hamilton2002", "elgendi2010", "pantompkins1985", "cnn"]
B = 2000


def wide(d, ids):
    """Probability and own threshold, seeds x recordings."""
    p = d.pivot(index="seed", columns="record_id", values="prob")[ids]
    return p.to_numpy(), d.groupby("seed").threshold.first().loc[p.index].to_numpy()[:, None]


def fpr_at(p, pos, neg, target):
    """False-positive rate of the single model where its sensitivity equals target (linear between ROC points)."""
    s, n = np.sort(p[pos])[::-1], np.sort(p[neg])
    thr = np.unique(p[np.concatenate([pos, neg])])[::-1]
    tpr = np.searchsorted(-s, -thr, side="right") / len(s)
    fpr = 1 - np.searchsorted(n, thr, side="left") / len(n)
    u, last = np.unique(np.r_[0, tpr][::-1], return_index=True)  # first in reversed order = largest FPR at that TPR
    first = np.r_[0, fpr][np.searchsorted(np.r_[0, tpr], u, side="left")]  # smallest FPR at that TPR
    return float(np.interp(target, u, first))


def stats(a, ta, b, tb, pos, neg):
    both, one = (a >= ta) & (b >= tb), a >= ta
    r = {"sens_one": one[:, pos].mean(), "fpr_one": one[:, neg].mean(), "sens_both": both[:, pos].mean(),
         "fpr_both": both[:, neg].mean()}
    r["fpr_stricter"] = np.mean([fpr_at(a[i], pos, neg, both[i, pos].mean()) for i in range(len(a))])
    r["diff_both_minus_stricter"] = r["fpr_both"] - r["fpr_stricter"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    paths = Paths.from_cfg(load_config(ap.parse_args().config))
    det = pd.read_parquet(paths.root / "revision" / "predictions" / "detector_ablation.parquet")
    det = det[det.model == "lgbm"]
    cnn = pd.read_parquet(paths.predictions / "binary__standard__cnn.parquet", columns=[
        "record_id", "seed", "condition", "prob", "threshold"], filters=[("condition", "in", CONDITIONS)])
    rows = []
    for cond in CONDITIONS:
        base = det[(det.detector == "neurokit") & (det.condition == cond)]
        y = base.drop_duplicates("record_id").set_index("record_id").y
        ids, y = list(y.index), y.to_numpy()
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        a, ta = wide(base, ids)
        for s in SECOND:
            d = cnn[cnn.condition == cond] if s == "cnn" else det[(det.detector == s) & (det.condition == cond)]
            b, tb = wide(d, ids)
            est = stats(a, ta, b, tb, pos, neg)
            rng = np.random.default_rng(20261216)
            bs = pd.DataFrame([stats(a, ta, b, tb, rng.choice(pos, len(pos)), rng.choice(neg, len(neg)))
                               for _ in range(B)])
            lo, hi = bs.diff_both_minus_stricter.quantile([0.025, 0.975])
            rows.append({"condition": cond, "second_opinion": s, "n_af": len(pos), "n_non_af": len(neg), **est,
                         "diff_lo": lo, "diff_hi": hi})
    out = pd.DataFrame(rows)
    out.to_csv(paths.tables / "second_detector_check.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
