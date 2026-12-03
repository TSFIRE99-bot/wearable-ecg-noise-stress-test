"""Export everything the browser demo in docs/demo needs, plus reference outputs to test it against.

Writes docs/demo/assets/{signals.bin,cnn.bin,demo.json}. The records are a seeded random draw from the locked test
split, so nothing was picked for how it looks. Reference outputs come from the study's own code and stored seed-0
models; scripts/test_demo.py checks that the JavaScript reproduces them.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfilt_zi

from ecgrobust.features import FEATURES, extract_one
from ecgrobust.models import load_cnn, raw_scores
from ecgrobust.noise import Condition, NoiseBank, corrupt_for_test
from ecgrobust.utils import load_config, load_pickle, stable_seed

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo" / "assets"
PER_CLASS, DRAW_SEED, N = 4, 2026, 9000  # 30 s at 300 Hz, the most common length in the dataset


def fold_bn(conv, bn):
    """A convolution followed by batch norm in eval mode is one convolution with a bias."""
    k = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
    return conv.weight.detach() * k[:, None, None], (bn.bias - bn.running_mean * k).detach()


def main():
    cfg = load_config(ROOT / "configs" / "local.yaml")
    OUT.mkdir(parents=True, exist_ok=True)
    internal = load_pickle(Path(cfg["paths"]["processed_dir"]) / "internal.pkl")
    bank = NoiseBank(load_pickle(Path(cfg["paths"]["processed_dir"]) / "nstdb.pkl"), cfg["noise"]["train_fraction"])
    split = json.loads((ROOT / "outputs" / "splits.json").read_text())
    meta, sig = internal["meta"], internal["signals"]
    meta = meta.set_index("record_id") if "record_id" in meta.columns else meta
    print(meta.columns.tolist(), meta.loc[split["test"][0]].to_dict())

    rng = np.random.default_rng(DRAW_SEED)
    chosen = []
    for label in ("A", "N", "O"):
        pool = sorted(r for r in split["test"] if meta.loc[r, "label4"] == label and len(sig[r]) == N)
        chosen += [(r, label) for r in rng.choice(pool, PER_CLASS, replace=False)]

    bundles = {m: load_pickle(ROOT / f"outputs/models/binary/standard/{m}_seed0.pkl") for m in ("rule", "lgbm", "cnn")}
    net = load_cnn(bundles["cnn"], cfg)
    blob, records = [], []
    for rid, label in chosen:
        s = np.asarray(sig[rid], np.float32)
        blob.append(s)
        ref = {}
        for noise in cfg["noise"]["types"]:
            r = np.random.default_rng(stable_seed(cfg["noise"]["seed"], "test", rid, noise, 0))
            blob.append(bank.segment(noise, N, r, "test").astype(np.float32))
        conds = [Condition("internal")] + [Condition("internal", n, float(d)) for n in cfg["noise"]["types"] for d in cfg["noise"]["snr_db"]]
        for c in conds:
            x = corrupt_for_test(s, rid, c, bank, cfg["noise"]["seed"])
            f = extract_one(x, cfg["fs"], cfg["features"], return_peaks=True)
            X = pd.DataFrame([f])[FEATURES].astype(float)
            o = {"peaks": [int(p) for p in f["_peaks"]]}
            for m, b in bundles.items():
                raw = raw_scores(b, X=X, signals=[x], cfg=cfg, cnn_model=net if m == "cnn" else None)
                o[m] = round(float(b["calibrator"].transform(raw)[0]), 6)
            ref["clean" if c.is_clean else f"{c.noise}_{c.snr_db:g}"] = o
        records.append({"id": rid, "label": label, "ref": ref})
        print(rid, label, {k: ref["clean"][k] for k in bundles}, {k: ref["em_-6"][k] for k in bundles})
    np.concatenate(blob).astype("<f4").tofile(OUT / "signals.bin")

    weights, layout = [], []

    def add(w, b):
        layout.append({"w": list(w.shape), "at": int(sum(a.size for a in weights))})
        weights.extend([w.numpy().astype("<f4").ravel(), b.numpy().astype("<f4").ravel()])

    add(*fold_bn(net.stem[0], net.stem[1]))
    for blk in net.blocks:
        add(*fold_bn(blk.body[0], blk.body[1]))
        add(*fold_bn(blk.body[4], blk.body[5]))
        if not isinstance(blk.skip, torch.nn.Identity):
            add(*fold_bn(blk.skip[0], blk.skip[1]))
    lin = net.head[3]
    add(lin.weight.detach(), lin.bias.detach())
    np.concatenate(weights).tofile(OUT / "cnn.bin")

    sos = butter(5, 0.5, btype="highpass", output="sos", fs=cfg["fs"])
    cal = {m: {"a": float(b["calibrator"].lr_.coef_[0, 0]), "b": float(b["calibrator"].lr_.intercept_[0]),
               "mu": b["calibrator"].mu_, "sd": b["calibrator"].sd_, "threshold": float(b["threshold"])} for m, b in bundles.items()}
    demo = {"fs": cfg["fs"], "n": N, "noise": cfg["noise"]["types"], "snr": cfg["noise"]["snr_db"],
            "stem_pool": cfg["models"]["cnn"]["stem_pool"], "window_s": cfg["models"]["cnn"]["window_s"],
            "stride_s": cfg["models"]["cnn"]["stride_s"], "strides": [int(b.body[0].stride[0]) for b in net.blocks],
            "skip": [not isinstance(b.skip, torch.nn.Identity) for b in net.blocks], "layers": layout,
            "sos": sos.tolist(), "zi": sosfilt_zi(sos).tolist(), "calibration": cal,
            "rule_fill": bundles["rule"]["estimator"].fill_,
            "rr": {k: cfg["features"][k] for k in ("rr_min_ms", "rr_max_ms", "min_beats", "beat_match_tolerance_ms")},
            "records": records}
    (OUT / "demo.json").write_text(json.dumps(demo, separators=(",", ":")) + "\n")
    print({p.name: p.stat().st_size for p in OUT.iterdir()})


if __name__ == "__main__":
    main()
