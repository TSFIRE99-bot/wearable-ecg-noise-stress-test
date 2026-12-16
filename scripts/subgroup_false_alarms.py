"""Exploratory: do noise-induced false alarms on PTB-XL differ by sex or age?

    python scripts/subgroup_false_alarms.py --config configs/local.yaml

Uses only stored outputs (no models are re-run):
  outputs/predictions/external_noise__standard__<model>.parquet   noisy PTB-XL predictions (5 seeds, draw r0)
  outputs/predictions/binary__standard__<model>.parquet           clean PTB-XL predictions (condition external__clean)
  outputs/features/external__clean.parquet                        clean-signal beat counts
  <ptbxl dir>/ptbxl_database.csv                                  age, sex and SCP rhythm codes

Analysis plan, fixed before the group results were seen:
  * Non-AF PTB-XL recordings, standard training. False-positive rate (FPR) = share of seed-level calls with
    prob >= threshold, averaged per recording and then over recordings.
  * Primary: gradient boosting at -6 dB electrode motion (EM). Also clean, EM 0 dB and muscle artifact (MA) -6 dB,
    and the other three models.
  * Groups: sex (PTB-XL code 0 = male, 1 = female) and age < 65 versus >= 65. PTB-XL stores ages above 89 as 300;
    these recordings count as >= 65.
  * Group differences in FPR and in the noise-induced excess (noisy minus clean FPR of the same recording), with 95%
    intervals from 1,000 patient-level bootstrap resamples, as in the paper. p-values are unadjusted.
  * Mechanism: net extra detected beats per minute = (noisy - clean beat count) x 6 for the 10-s recordings. Beats
    missed under noise offset spurious ones, so this approximates the spurious-beat rate.
  * Checks: FPR within bins of extra beats per minute, and the group differences in sinus-rhythm recordings only
    (SCP code SR).

Writes outputs/tables/subgroup_false_alarms.csv, subgroup_false_alarms_mechanism.csv,
subgroup_false_alarms_by_extra_beats.csv and subgroup_false_alarms_sinus.csv.
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecgrobust.utils import Paths, load_config  # noqa: E402

B = 1000
CONDS = {"clean": "external__clean", "EM -6 dB": "external__em__-6dB__r0", "EM 0 dB": "external__em__+0dB__r0",
         "MA -6 dB": "external__ma__-6dB__r0"}
MODELS = {"lgbm": "Gradient boosting", "logreg": "Logistic regression", "rule": "Rule", "cnn": "CNN"}
GROUPS = [("sex", "female", ("female", "male")), ("age", "old", (">=65", "<65"))]


def load_meta(ptbxl_dir: Path) -> pd.DataFrame:
    db = pd.read_csv(ptbxl_dir / "ptbxl_database.csv", index_col="ecg_id")
    db["record_id"] = [f"ptbxl_{i:05d}" for i in db.index]
    db["female"] = db.sex == 1
    db["old"] = db.age >= 65
    db["sinus"] = db.scp_codes.map(lambda s: "SR" in ast.literal_eval(s))
    return db.set_index("record_id")[["patient_id", "female", "old", "sinus", "age"]]


def per_record_calls(paths: Paths, model: str) -> pd.DataFrame:
    """Share of positive seed-level calls per non-AF recording, one column per condition."""
    cols = ["record_id", "condition", "y", "prob", "threshold", "seed", "rr_n_beats"]
    noisy = pd.read_parquet(paths.predictions / f"external_noise__standard__{model}.parquet", columns=cols)
    clean = pd.read_parquet(paths.predictions / f"binary__standard__{model}.parquet", columns=cols)
    p = pd.concat([noisy, clean[clean.condition == "external__clean"]])
    p = p[(p.y == 0) & p.condition.isin(CONDS.values())]
    assert p.groupby("condition").seed.nunique().eq(5).all()
    p["call"] = (p.prob >= p.threshold).astype(float)
    out = p.pivot_table(index="record_id", columns="condition", values="call", aggfunc="mean")
    out = out.rename(columns={v: k for k, v in CONDS.items()})
    em6 = p[p.condition == CONDS["EM -6 dB"]]
    out["beats_em6"] = em6.groupby("record_id").rr_n_beats.mean()
    return out


def boot_diff(values: np.ndarray, group: np.ndarray, patients: np.ndarray, rng) -> tuple:
    """mean(values | group) - mean(values | not group), patient-level bootstrap 95% CI and two-sided p."""
    pats, inv = np.unique(patients, return_inverse=True)
    n = len(pats)
    g1, g0 = group.astype(float), (~group).astype(float)
    s1, c1 = np.bincount(inv, values * g1, n), np.bincount(inv, g1, n)
    s0, c0 = np.bincount(inv, values * g0, n), np.bincount(inv, g0, n)
    est = values[group].mean() - values[~group].mean()
    reps = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        reps[b] = (w @ s1) / (w @ c1) - (w @ s0) / (w @ c0)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    p = min(1.0, 2 * min((reps <= 0).mean(), (reps >= 0).mean()))
    return est, lo, hi, p


def main():
    global B
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--resamples", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--tables", help="write (and read earlier tables) here instead of outputs/tables")
    a = ap.parse_args()
    cfg = load_config(a.config)
    paths = Paths.from_cfg(cfg)
    B = a.resamples
    tables = Path(a.tables) if a.tables else paths.tables
    tables.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2017)
    meta = load_meta(Path(cfg["data"]["ptbxl"]["dir"]))

    rows, gb = [], None
    for m, mname in MODELS.items():
        df = meta.join(per_record_calls(paths, m), how="inner")
        for cond in CONDS:
            for gname, gcol, (la, lb) in GROUPS:
                g, pid = df[gcol].to_numpy(), df.patient_id.to_numpy()
                series = {cond: df[cond].to_numpy()}
                if cond != "clean":
                    series[f"{cond} minus clean"] = (df[cond] - df["clean"]).to_numpy()
                for label, v in series.items():
                    est, lo, hi, p = boot_diff(v, g, pid, rng)
                    rows.append(dict(model=mname, condition=label, grouping=gname, group_a=la, group_b=lb,
                                     n_a=int(g.sum()), n_b=int((~g).sum()), fpr_a=v[g].mean(), fpr_b=v[~g].mean(),
                                     diff=est, ci_lo=lo, ci_hi=hi, p_unadjusted=p))
        if m == "lgbm":
            gb = df
    res = pd.DataFrame(rows)
    res.to_csv(tables / "subgroup_false_alarms.csv", index=False)

    clean_beats = pd.read_parquet(paths.features / "external__clean.parquet", columns=["rr_n_beats"]).rr_n_beats
    assert clean_beats.index[0] == "ptbxl_00001"
    gb = gb.assign(extra_bpm=(gb.beats_em6 - clean_beats.reindex(gb.index)) * 6)
    mech = []
    for gname, gcol, labs in GROUPS:
        for val, lab in [(True, labs[0]), (False, labs[1])]:
            s = gb[gb[gcol] == val]
            mech.append(dict(grouping=gname, group=lab, n=len(s), extra_beats_per_min=s.extra_bpm.mean(),
                             share_extra_gt10=(s.extra_bpm > 10).mean(), fpr_em6=s["EM -6 dB"].mean(),
                             n_sinus=int(s.sinus.sum()), fpr_em6_sinus=s.loc[s.sinus, "EM -6 dB"].mean()))
    pd.DataFrame(mech).to_csv(tables / "subgroup_false_alarms_mechanism.csv", index=False)

    gb["extra_bin"] = pd.cut(gb.extra_bpm, [-np.inf, 5, 10, np.inf], labels=["<=5", "5-10", ">10"])
    bins = []
    for gname, gcol, (la, lb) in GROUPS:
        t = gb.groupby(["extra_bin", gcol], observed=True)["EM -6 dB"].agg(["mean", "size"]).reset_index()
        t["grouping"], t["group"] = gname, np.where(t[gcol], la, lb)
        bins.append(t.drop(columns=gcol).rename(columns={"mean": "fpr_em6", "size": "n"}))
    pd.concat(bins).to_csv(tables / "subgroup_false_alarms_by_extra_beats.csv", index=False)

    sin = gb[gb.sinus]
    srows = []
    for gname, gcol, (la, lb) in GROUPS:
        est, lo, hi, p = boot_diff(sin["EM -6 dB"].to_numpy(), sin[gcol].to_numpy(), sin.patient_id.to_numpy(), rng)
        srows.append(dict(grouping=gname, group_a=la, group_b=lb, diff=est, ci_lo=lo, ci_hi=hi, p_unadjusted=p))
    pd.DataFrame(srows).to_csv(tables / "subgroup_false_alarms_sinus.csv", index=False)

    prim = res[(res.model == "Gradient boosting") & res.condition.isin(["clean", "EM -6 dB", "EM -6 dB minus clean"])]
    print(prim.assign(**{c: (100 * prim[c]).round(1) for c in ["fpr_a", "fpr_b", "diff", "ci_lo", "ci_hi"]})
          .drop(columns="model").to_string(index=False))
    print("wrote", tables / "subgroup_false_alarms*.csv")


if __name__ == "__main__":
    main()
