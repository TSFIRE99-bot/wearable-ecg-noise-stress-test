"""Do quality thresholds fail to transfer because of the device, or because PTB-XL recordings are shorter?

    python scripts/filter_score_check.py --config configs/local.yaml

CinC 2017 recordings are mostly about 30 s long, PTB-XL recordings are 10 s. NeuroKit2's averageQRS measures each
beat's distance from the recording's own mean beat and rescales those distances to 0-1 *within the recording*, so the
worst beat always scores 0 and the best always 1. Its mean can therefore depend on how many beats there are.

Exploratory (post hoc, 2026-12-16). For the seven measures of scripts/selective_prediction.py, plus a beat-shape score
that is not rescaled (qrs_corr_mean, the mean correlation of each QRS with the recording's median QRS):

  * whole-recording threshold: 5th percentile of clean CinC training recordings, as in the paper;
  * length-matched threshold: the same percentile after cutting every CinC recording to its middle 10 s.

Each is applied to CinC test recordings (whole and cut) and to PTB-XL (clean, and at -6 dB electrode motion and muscle
artifact). If length explained a transfer failure, cutting CinC alone would reproduce it and the length-matched
threshold would remove it.

Writes outputs/tables/filter_score_check.csv and caches the cut recordings' scores in
outputs/revision/quality_scores_cinc_10s.parquet.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from selective_prediction import LEARNED_INPUTS, MEASURES, fit_learned_quality, two_detector_agreement  # noqa: E402

from ecgrobust.data import load_dataset  # noqa: E402
from ecgrobust.features import extract_one  # noqa: E402
from ecgrobust.pipeline import binary_ids, feature_path  # noqa: E402
from ecgrobust.splits import load_split  # noqa: E402
from ecgrobust.utils import Paths, load_config  # noqa: E402

ALL = [*MEASURES, "qrs_corr"]


def score_one(x, fs, fcfg):
    f = extract_one(x, fs, fcfg)
    f["beats_per_s"] = f["rr_n_beats"] / (len(x) / fs)
    f["bsqi"] = two_detector_agreement(x, fs)
    return {k: f[k] for k in [*LEARNED_INPUTS, "bsqi"]}


def cut_scores(cfg, paths, internal, ids):
    """Every measure on the middle 10 s of each recording (recordings shorter than 10 s are used whole)."""
    cache = paths.root / "revision" / "quality_scores_cinc_10s.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    fs = internal["fs"]
    n = 10 * fs

    segs = []
    for r in ids:
        x = np.asarray(internal["signals"][r])
        i = max(0, (len(x) - n) // 2)
        segs.append(x[i:i + n].copy())
    d = pd.DataFrame(Parallel(n_jobs=cfg["features"]["n_jobs"], batch_size=32)(
        delayed(score_one)(x, fs, cfg["features"]) for x in segs), index=ids)
    out = pd.DataFrame({"avgqrs": d.q_avgqrs, "zhao": d.q_zhao, "ksqi": d.q_ksqi, "psqi": d.q_psqi,
                        "bassqi": d.q_bassqi, "bsqi": d.bsqi, "qrs_corr": d.qrs_corr_mean})
    out["learned"] = 1 - fit_learned_quality(cfg, paths, internal).predict_proba(d[LEARNED_INPUTS])[:, 1]
    out.to_parquet(cache)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    cfg = load_config(ap.parse_args().config)
    paths = Paths.from_cfg(cfg)
    internal, split = load_dataset(cfg, "internal"), load_split(cfg)
    train, test = binary_ids(internal["meta"], split["train"]), binary_ids(internal["meta"], split["test"])
    q = pd.read_parquet(paths.root / "revision" / "quality_scores.parquet")

    def whole(qkey, fkey):
        d = q[q.condition == qkey].set_index("record_id")[MEASURES]
        corr = pd.read_parquet(feature_path(paths, fkey), columns=["qrs_corr_mean"]).qrs_corr_mean
        return d.assign(qrs_corr=corr.reindex(d.index))

    tr_whole, te_whole = whole("internal__train_clean", "internal__clean"), whole("internal__clean", "internal__clean")
    cut = cut_scores(cfg, paths, internal, [*train, *test])
    ext = {"PTB-XL clean": whole("external__clean", "external__clean"),
           "PTB-XL EM -6 dB": whole("external__em__-6dB__r0", "external__em__-6dB__r0"),
           "PTB-XL MA -6 dB": whole("external__ma__-6dB__r0", "external__ma__-6dB__r0")}
    rows = []
    for m in ALL:
        for name, ref in [("whole recordings (as in the paper)", tr_whole), ("cut to 10 s (length-matched)", cut.loc[train])]:
            thr = float(np.nanpercentile(ref[m], 5))
            rows.append({"measure": m, "threshold_from": name, "threshold": thr,
                         **{f"withheld: {k}": float(1 - (d[m].fillna(-np.inf) >= thr).mean()) for k, d in
                            {"CinC test whole": te_whole, "CinC test cut to 10 s": cut.loc[test], **ext}.items()}})
    out = pd.DataFrame(rows)
    out.to_csv(paths.tables / "filter_score_check.csv", index=False)
    dur = internal["meta"].duration_s
    print(f"CinC median duration {dur.median():.0f} s; {100 * (dur >= 29).mean():.0f}% last 29 s or more")
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
