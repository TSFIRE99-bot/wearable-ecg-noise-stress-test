"""Follow-up of the PTB-XL false-alarm-by-age finding: fresh noise draws, mechanism checks and multiplicity.

    python scripts/subgroup_followup.py --config configs/local.yaml

Run scripts/subgroup_false_alarms.py and scripts/subgroup_noise_draws.py first. The plan below was written into
docs/presubmission_review.md on 2026-12-13, before the new noise draws existed.

Primary comparison (alpha = 0.05, no adjustment): gradient boosting, non-AF PTB-XL recordings, -6 dB electrode
motion. Difference between patients aged >= 65 and < 65 in the noise-induced excess false-positive rate (noisy minus
clean FPR of the same recording), averaged over the new draws r1-r4. r0 is excluded because the hypothesis came
from it. 95% CI and p from 1,000 patient-level bootstrap resamples (patients, not recordings, are resampled: PTB-XL
has 18,869 patients for 21,799 recordings).

Stability: the same estimate for each draw r0-r4 separately.

Secondary family, Holm-adjusted together: every comparison in subgroup_false_alarms.csv and
subgroup_false_alarms_sinus.csv, the sex version of the primary comparison on r1-r4, and the mechanism checks:
  * clean gradient-boosting AF probability (relative to each seed's threshold) of non-AF recordings, by age;
  * clean RR irregularity (RMSSD / mean RR) of non-AF recordings, by age;
  * the age gap in clean FPR, in r1-r4 FPR and in the noise-induced excess after removing recordings coded with
    premature beats or irregular rhythm (SCP PVC, PAC, BIGU, TRIGU, SARRH, SVARR).
Bootstrap p-values are floored at 0.001, the smallest attainable with 1,000 resamples.

Writes outputs/tables/subgroup_followup_primary.csv, subgroup_followup_by_draw.csv, subgroup_followup_mechanism.csv
and subgroup_followup_holm.csv.
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecgrobust.utils import Paths, load_config  # noqa: E402

B = 1000
IRREGULAR_CODES = {"PVC", "PAC", "BIGU", "TRIGU", "SARRH", "SVARR"}


def boot_diff(values, group, patients, rng):
    """mean(values | group) - mean(values | not group); patient-level bootstrap 95% CI and two-sided p."""
    values, group = np.asarray(values, float), np.asarray(group, bool)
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
    p = max(1 / B, min(1.0, 2 * min((reps <= 0).mean(), (reps >= 0).mean())))
    return est, lo, hi, p


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def calls(df):
    df = df[df.y == 0].copy()
    df["call"] = (df.prob >= df.threshold).astype(float)
    return df


def main():
    global B
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--resamples", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--tables", help="write (and read earlier tables) here instead of outputs/tables")
    a = ap.parse_args()
    cfg = load_config(a.config)
    paths = Paths.from_cfg(cfg)
    B = a.resamples
    tables = Path(a.tables) if a.tables else paths.tables
    tables.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261213)

    db = pd.read_csv(Path(cfg["data"]["ptbxl"]["dir"]) / "ptbxl_database.csv", index_col="ecg_id")
    db.index = [f"ptbxl_{i:05d}" for i in db.index]
    codes = db.scp_codes.map(lambda s: set(ast.literal_eval(s)))
    meta = pd.DataFrame({"patient_id": db.patient_id, "old": db.age >= 65, "female": db.sex == 1,
                         "irregular": codes.map(lambda c: bool(c & IRREGULAR_CODES))})

    cols = ["record_id", "condition", "y", "seed", "prob", "threshold"]
    clean = calls(pd.read_parquet(paths.predictions / "binary__standard__lgbm.parquet", columns=cols))
    clean = clean[clean.condition == "external__clean"]
    r0 = calls(pd.read_parquet(paths.predictions / "external_noise__standard__lgbm.parquet", columns=cols))
    r0 = r0[r0.condition == "external__em__-6dB__r0"].assign(realization=0)
    new = calls(pd.read_parquet(paths.predictions / "subgroup_draws__standard__lgbm.parquet",
                                columns=cols + ["realization"]))
    assert sorted(new.realization.unique()) == [1, 2, 3, 4]
    noisy = pd.concat([r0, new])

    rec = meta.join(clean.groupby("record_id").call.mean().rename("fpr_clean"), how="inner")
    by_draw = noisy.groupby(["record_id", "realization"]).call.mean().unstack()
    rec = rec.join(by_draw.add_prefix("fpr_r"))
    rec["fpr_new"] = rec[[f"fpr_r{r}" for r in (1, 2, 3, 4)]].mean(axis=1)
    rec["excess_new"] = rec.fpr_new - rec.fpr_clean
    pid = rec.patient_id.to_numpy()

    # ---- primary
    est, lo, hi, p = boot_diff(rec.excess_new, rec.old, pid, rng)
    prim = pd.DataFrame([dict(comparison="age >=65 minus <65, excess FPR at EM -6 dB, draws r1-r4, gradient boosting",
                              n_old=int(rec.old.sum()), n_young=int((~rec.old).sum()),
                              excess_old=rec.excess_new[rec.old].mean(), excess_young=rec.excess_new[~rec.old].mean(),
                              diff=est, ci_lo=lo, ci_hi=hi, p=p)])
    prim.to_csv(tables / "subgroup_followup_primary.csv", index=False)

    # ---- stability across draws
    draws = []
    for r in range(5):
        ex = rec[f"fpr_r{r}"] - rec.fpr_clean
        draws.append(dict(realization=r, fpr_old=rec[f"fpr_r{r}"][rec.old].mean(),
                          fpr_young=rec[f"fpr_r{r}"][~rec.old].mean(),
                          excess_diff=ex[rec.old].mean() - ex[~rec.old].mean()))
    draws = pd.DataFrame(draws)
    draws.to_csv(tables / "subgroup_followup_by_draw.csv", index=False)

    # ---- secondary family
    sec = []
    est, lo, hi, p = boot_diff(rec.excess_new, rec.female, pid, rng)
    sec.append(dict(comparison="sex female minus male, excess FPR at EM -6 dB, draws r1-r4, gradient boosting",
                    diff=est, ci_lo=lo, ci_hi=hi, p=p, a=rec.excess_new[rec.female].mean(),
                    b=rec.excess_new[~rec.female].mean()))

    seedwise = clean.assign(rel=clean.prob / clean.threshold).groupby("record_id").rel.mean()
    rec = rec.join(seedwise.rename("clean_prob_rel"))
    feats = pd.read_parquet(paths.features / "external__clean.parquet", columns=["rr_rmssd", "rr_mean"])
    rec = rec.join((feats.rr_rmssd / feats.rr_mean).rename("rmssd_rr"))
    mech_rows = []
    for name, col in [("clean AF probability / threshold", "clean_prob_rel"), ("clean RMSSD / mean RR", "rmssd_rr")]:
        v = rec[col]
        ok = v.notna().to_numpy()
        est, lo, hi, p = boot_diff(v[ok], rec.old[ok], pid[ok], rng)
        row = dict(comparison=f"age >=65 minus <65, mean {name}", diff=est, ci_lo=lo, ci_hi=hi, p=p,
                   a=v[rec.old].mean(), b=v[~rec.old].mean(),
                   median_a=v[rec.old].median(), median_b=v[~rec.old].median())
        sec.append(row); mech_rows.append(row)
    keep = ~rec.irregular
    sub = rec[keep]
    for name, col in [("clean FPR", "fpr_clean"), ("FPR at EM -6 dB, draws r1-r4", "fpr_new"),
                      ("excess FPR at EM -6 dB, draws r1-r4", "excess_new")]:
        est, lo, hi, p = boot_diff(sub[col], sub.old, sub.patient_id.to_numpy(), rng)
        row = dict(comparison=f"age >=65 minus <65, {name}, without premature-beat or irregular-rhythm codes",
                   diff=est, ci_lo=lo, ci_hi=hi, p=p, a=sub[col][sub.old].mean(), b=sub[col][~sub.old].mean(),
                   n_a=int(sub.old.sum()), n_b=int((~sub.old).sum()))
        sec.append(row); mech_rows.append(row)
    mech = pd.DataFrame(mech_rows)
    mech["share_irregular_old"] = rec.irregular[rec.old].mean()
    mech["share_irregular_young"] = rec.irregular[~rec.old].mean()
    mech.to_csv(tables / "subgroup_followup_mechanism.csv", index=False)

    earlier = pd.read_csv(tables / "subgroup_false_alarms.csv")
    for _, r in earlier.iterrows():
        sec.append(dict(comparison=f"r0: {r.model}, {r.condition}, {r.group_a} minus {r.group_b}", diff=r["diff"],
                        ci_lo=r.ci_lo, ci_hi=r.ci_hi, p=max(1 / B, r.p_unadjusted), a=r.fpr_a, b=r.fpr_b))
    sinus = pd.read_csv(tables / "subgroup_false_alarms_sinus.csv")
    for _, r in sinus.iterrows():
        sec.append(dict(comparison=f"r0 sinus only: gradient boosting, EM -6 dB, {r.group_a} minus {r.group_b}",
                        diff=r["diff"], ci_lo=r.ci_lo, ci_hi=r.ci_hi, p=max(1 / B, r.p_unadjusted)))
    sec = pd.DataFrame(sec)
    sec["p_holm"] = holm(sec.p)
    sec["p_normal"] = 2 * norm.sf(np.abs(sec["diff"] / ((sec.ci_hi - sec.ci_lo) / (2 * 1.96))))   # post hoc
    sec["p_normal_holm"] = holm(sec.p_normal)
    sec.to_csv(tables / "subgroup_followup_holm.csv", index=False)

    pct = lambda d, cs: d.assign(**{c: (100 * d[c]).round(2) for c in cs if c in d})
    pd.set_option("display.width", 220, "display.max_colwidth", 110)
    print("PRIMARY (percentage points):\n", pct(prim, ["excess_old", "excess_young", "diff", "ci_lo", "ci_hi"]).T)
    print("\nBY DRAW (r0 = original draw):\n", pct(draws, ["fpr_old", "fpr_young", "excess_diff"]).to_string(index=False))
    d = draws.excess_diff * 100
    print(f"  r1-r4 excess gap: range {d[1:].min():.2f} to {d[1:].max():.2f}, SD {d[1:].std(ddof=1):.2f}; "
          f"all five: range {d.min():.2f} to {d.max():.2f}, SD {d.std(ddof=1):.2f}")
    print("\nMECHANISM (first two rows are ratios/irregularity, not percentages):\n", mech.round(4).to_string(index=False))
    print(f"\nSECONDARY: {len(sec)} comparisons; Holm-significant (p_holm < 0.05): {(sec.p_holm < 0.05).sum()}")
    print(sec.sort_values("p").head(25)[["comparison", "diff", "ci_lo", "ci_hi", "p", "p_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
