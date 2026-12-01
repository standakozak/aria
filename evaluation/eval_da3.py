"""DA3 depth vs. ground-truth depth (EVALUATION_PLAN.md, section 4).

DA3 depth (<data_root>/<scene>/depth_da3, prepare_da3.py; DA3NESTED-GIANT-LARGE-1.1 with COLMAP scale alignment)
against the depth raycast from the laser-scan mesh, at the evaluation resolution (936x696), on pixels where both are
valid and the ground truth is within fusion.max_depth. Variants:
    raw         DA3 metric depth as predicted
    median      per-frame median scaling to the ground truth
    lsq         per-frame least-squares scale and shift
    conf        raw depth, only pixels with DA3 confidence >= fusion.da3_conf_threshold (coverage reported)
Metrics: AbsRel, SqRel, RMSE, RMSE-log, delta < 1.25 / 1.25^2 / 1.25^3, coverage. Reported for all posed frames and
for the test frames of the split (comparable with eval_depth.py of the splatting methods).
Writes <results_root>/<scene>/da3/metrics_da3.json.

Run in the eval-fusion environment:
    python evaluation/eval_da3.py [--scenes ...]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from common.config import load_config, load_split  # noqa: E402
from common.export_utils import load_depth  # noqa: E402

VARIANTS = ("raw", "median", "lsq", "conf")


def metrics(d, g):
    d = np.maximum(d, 1e-3)
    ratio = np.maximum(d / g, g / d)
    return {"abs_rel": float(np.mean(np.abs(d - g) / g)), "sq_rel": float(np.mean((d - g) ** 2 / g)),
            "rmse": float(np.sqrt(np.mean((d - g) ** 2))),
            "rmse_log": float(np.sqrt(np.mean((np.log(d) - np.log(g)) ** 2))),
            "delta1": float(np.mean(ratio < 1.25)), "delta2": float(np.mean(ratio < 1.25**2)),
            "delta3": float(np.mean(ratio < 1.25**3))}


def frame_metrics(d, g, conf, max_depth, conf_thr):
    gv = (g > 0) & (g <= max_depth)
    m = gv & (d > 0)
    out = {}
    if not m.any():
        return out
    dm, gm = d[m].astype(np.float64), g[m].astype(np.float64)
    out["raw"] = metrics(dm, gm) | {"coverage": float(m.sum() / gv.sum())}
    out["median"] = metrics(dm * np.median(gm) / np.median(dm), gm) | {"coverage": out["raw"]["coverage"]}
    A = np.stack([dm, np.ones_like(dm)], 1)
    s, t = np.linalg.lstsq(A, gm, rcond=None)[0]
    out["lsq"] = metrics(dm * s + t, gm) | {"coverage": out["raw"]["coverage"], "scale": float(s), "shift": float(t)}
    if conf is not None:
        mc = m & (conf >= conf_thr)
        if mc.any():
            out["conf"] = metrics(d[mc].astype(np.float64), g[mc].astype(np.float64)) | {
                "coverage": float(mc.sum() / gv.sum())}
    return out


def mean_over(rows):
    res = {}
    for v in VARIANTS:
        vals = [r[v] for r in rows if v in r]
        if vals:
            res[v] = {k: float(np.mean([x[k] for x in vals])) for k in vals[0]}
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--scenes", nargs="*")
    a = p.parse_args()
    cfg = load_config(a.config)
    root = a.results_root or cfg["paths"]["results_root"]
    max_depth, thr = cfg["fusion"]["max_depth"], cfg["fusion"]["da3_conf_threshold"]
    scenes = a.scenes or sorted(d.name for d in root.iterdir()
                                if (cfg["paths"]["data_root"] / d.name / "depth_da3").is_dir())
    for scene in scenes:
        data = cfg["paths"]["data_root"] / scene
        test = {Path(n).stem for n in load_split(cfg, scene)["test"]}
        per = {}
        for f in sorted((data / "depth_da3").glob("*.png")):
            g = load_depth(data / "depth_gt" / f.name)
            c = data / "conf_da3" / f"{f.stem}.npy"
            per[f.stem] = frame_metrics(load_depth(f), g, np.load(c).astype(np.float32) if c.exists() else None,
                                        max_depth, thr)
        res = {"conf_threshold": thr, "max_depth": max_depth,
               "all": mean_over(list(per.values())), "test": mean_over([per[s] for s in per if s in test]),
               "n_all": len(per), "n_test": len(test & set(per)), "per_image": per}
        out = root / scene / "da3" / "metrics_da3.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        r = res["all"]
        print(f"{scene:<12} raw AbsRel {r['raw']['abs_rel']:.3f} d1 {r['raw']['delta1']:.3f} | median "
              f"{r['median']['abs_rel']:.3f} | lsq {r['lsq']['abs_rel']:.3f} | conf {r['conf']['abs_rel']:.3f} "
              f"(cov {r['conf']['coverage']:.2f})", flush=True)


if __name__ == "__main__":
    main()
