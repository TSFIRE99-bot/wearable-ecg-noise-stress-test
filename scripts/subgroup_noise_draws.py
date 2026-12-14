"""Four more noise draws of -6 dB electrode motion on PTB-XL lead I, for the subgroup false-alarm follow-up.

    python scripts/subgroup_noise_draws.py --config configs/local.yaml

The external noise grid used one noise draw per condition (realization 0). This script adds realizations 1-4 of
electrode motion at -6 dB with the same NSTDB test-partition noise, seeding and feature pipeline, and scores the
stored feature-based models (rule, logistic regression, gradient boosting; standard training, all five seeds).
Nothing is retrained and no threshold changes. The CNN is not scored here.

Before generating new draws it regenerates realization 0 for a sample of recordings and stops unless the features
match the stored ones, so the new draws come from the same pipeline.

Outputs
  outputs/features/external__em__-6dB__r<1-4>.parquet
  outputs/predictions/subgroup_draws__standard__<model>.parquet
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecgrobust import models as M  # noqa: E402
from ecgrobust.data import load_dataset  # noqa: E402
from ecgrobust.features import extract_many  # noqa: E402
from ecgrobust.noise import Condition, NoiseBank, corrupt_for_test  # noqa: E402
from ecgrobust.pipeline import feature_path  # noqa: E402
from ecgrobust.utils import Paths, load_config, load_pickle, setup_logging, single_instance  # noqa: E402

import sklearn  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

if tuple(int(v) for v in sklearn.__version__.split(".")[:2]) < (1, 8):   # see external_noise.py
    LogisticRegression.multi_class = "deprecated"

LOG = logging.getLogger("subgroup_noise_draws")
MODELS = ["rule", "logreg", "lgbm"]
REALIZATIONS = [1, 2, 3, 4]


def check_r0(cfg, paths, bank, ext, ref, n=60) -> None:
    ids = list(ext["meta"].index)[:n]
    cond = Condition("external", "em", -6.0, 0)
    sigs = {r: corrupt_for_test(ext["signals"][r], r, cond, bank, cfg["noise"]["seed"]) for r in ids}
    new = extract_many(sigs, cfg["fs"], cfg["features"], ref_peaks={r: ref[r] for r in ids}, desc="check r0")
    old = pd.read_parquet(feature_path(paths, cond.key)).loc[ids]
    shared = [c for c in new.columns if c in old.columns]   # newer code adds diagnostic columns (beat_offset_ms)
    LOG.info("columns only in the new extraction: %s", [c for c in new.columns if c not in old.columns])
    new, old = new[shared], old[shared]
    num = new.select_dtypes("number").columns
    d = float(np.nanmax((new[num] - old[num]).abs().to_numpy()))
    LOG.info("realization-0 check on %d recordings: max |feature difference| = %.2e", n, d)
    if not d < 1e-6:
        raise SystemExit("realization-0 features do not match the stored ones; stopping")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    setup_logging()
    cfg = load_config(a.config)
    paths = Paths.from_cfg(cfg)
    (paths.root / "revision").mkdir(exist_ok=True)
    single_instance(paths.root / "revision" / "subgroup_noise_draws.lock")
    bank = NoiseBank(load_dataset(cfg, "nstdb"), cfg["noise"]["train_fraction"])
    ext = load_dataset(cfg, "external")
    meta, ids = ext["meta"], list(ext["meta"].index)
    ref = load_pickle(paths.features / "external__refpeaks.pkl")
    check_r0(cfg, paths, bank, ext, ref)

    for r in REALIZATIONS:
        cond = Condition("external", "em", -6.0, r)
        out = feature_path(paths, cond.key)
        if out.exists():
            LOG.info("%s exists, skipping feature extraction", cond.key)
            continue
        sigs = {rid: corrupt_for_test(ext["signals"][rid], rid, cond, bank, cfg["noise"]["seed"]) for rid in ids}
        extract_many(sigs, cfg["fs"], cfg["features"], ref_peaks={rid: ref[rid] for rid in ids},
                     desc=cond.key).to_parquet(out)
        LOG.info("wrote %s", out)

    for model in MODELS:
        out = paths.predictions / f"subgroup_draws__standard__{model}.parquet"
        bs = [load_pickle(paths.models / "binary" / "standard" / f"{model}_seed{s}.pkl") for s in cfg["seeds"]]
        rows = []
        for r in REALIZATIONS:
            cond = Condition("external", "em", -6.0, r)
            feats = pd.read_parquet(feature_path(paths, cond.key)).loc[ids]
            for b in bs:
                raw = M.raw_scores(b, X=feats, signals=None, cfg=cfg, cnn_model=None)
                df = pd.DataFrame({"record_id": ids, "patient_id": meta.loc[ids, "patient_id"].to_numpy(),
                                   "y": meta.loc[ids, "af"].to_numpy(int)})
                df["variant"], df["model"], df["seed"] = "standard", model, b["seed"]
                df["condition"], df["noise"], df["snr_db"], df["realization"] = cond.key, "em", -6.0, r
                df["prob"], df["threshold"] = b["calibrator"].transform(raw), b["threshold"]
                df["rr_n_beats"] = feats["rr_n_beats"].to_numpy(float)
                rows.append(df)
        pd.concat(rows, ignore_index=True).to_parquet(out)
        LOG.info("wrote %s", out)


if __name__ == "__main__":
    main()
