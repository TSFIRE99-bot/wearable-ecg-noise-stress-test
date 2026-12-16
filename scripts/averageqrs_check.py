"""What does the mean of NeuroKit2's averageQRS quality index measure?

    python scripts/averageqrs_check.py                                  # simulated ECGs only, no data needed
    python scripts/averageqrs_check.py --config configs/local.yaml      # also the recordings of the study

Exploratory (post hoc, 2026-12-16). averageQRS rescales beat distances to 0-1 within each recording, and the NeuroKit2
documentation says that the index is relative. This script measures what follows for someone who averages it over a
recording and compares recordings:

  simulated   the same simulated ECG cut to 10, 30 and 60 s, and 30 s ECGs at three noise amplitudes, for averageQRS and
              for templatematch, which is not rescaled (40 seeds each)
  recorded    how well each score separates the clean recordings of the study from the same recordings at -6 dB (AUROC,
              0.5 = chance). qrs_corr is the study's own score that is not rescaled (mean correlation of each QRS with
              the recording's median QRS); bsqi is two-detector agreement.

Writes outputs/tables/averageqrs_simulated.csv and averageqrs_separation.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import neurokit2 as nk
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FS = 300


def mean_quality(duration, noise, seed, method, seconds=None):
    ecg = nk.ecg_simulate(duration=duration, sampling_rate=FS, heart_rate=70, noise=noise, random_state=seed)
    ecg = nk.ecg_clean(ecg, sampling_rate=FS)[: (seconds or duration) * FS]
    return float(np.nanmean(nk.ecg_quality(ecg, sampling_rate=FS, method=method)))


def simulated():
    rows = []
    for method in ["averageQRS", "templatematch"]:
        for what, value, kw in [*(("length_s", s, dict(duration=60, noise=0.05, seconds=s)) for s in (10, 30, 60)),
                                *(("noise_amplitude", n, dict(duration=30, noise=n)) for n in (0.05, 0.3, 1.0))]:
            v = [mean_quality(seed=s, method=method, **kw) for s in range(40)]
            rows.append({"method": method, "varied": what, "value": value, "mean": np.mean(v), "sd": np.std(v)})
    return pd.DataFrame(rows)


def recorded(config):
    sys.path.insert(0, str(ROOT / "src"))
    from sklearn.metrics import roc_auc_score

    from ecgrobust.pipeline import feature_path
    from ecgrobust.utils import Paths, load_config
    paths = Paths.from_cfg(load_config(config))
    q = pd.read_parquet(paths.root / "revision" / "quality_scores.parquet")

    def get(key):
        d = q[q.condition == key].set_index("record_id")
        return d.assign(qrs_corr=pd.read_parquet(feature_path(paths, key), columns=["qrs_corr_mean"]).qrs_corr_mean)

    rows = []
    for data, name in [("internal", "CinC test"), ("external", "PTB-XL")]:
        clean = get(f"{data}__clean")
        for noise in ["em", "ma"]:
            noisy = get(f"{data}__{noise}__-6dB__r0").reindex(clean.index)
            for m in ["avgqrs", "qrs_corr", "bsqi"]:
                a, b = clean[m].fillna(0), noisy[m].fillna(0)  # no score = worst quality
                rows.append({"data": name, "noise_at_-6dB": noise, "measure": m, "n": len(a),
                             "auroc_clean_vs_noisy": roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]),
                             "median_clean": a.median(), "median_noisy": b.median()})
    return pd.DataFrame(rows), paths.tables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    config, tables = ap.parse_args().config, ROOT / "outputs" / "tables"
    print("neurokit2", nk.__version__)
    if config:
        rec, tables = recorded(config)
        rec.to_csv(tables / "averageqrs_separation.csv", index=False)
        print(rec.round(3).to_string(index=False))
    sim = simulated()
    tables.mkdir(parents=True, exist_ok=True)
    sim.to_csv(tables / "averageqrs_simulated.csv", index=False)
    print(sim.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
