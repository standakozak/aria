"""Qualitative comparison of DA3 depth with the laser-scan ground truth (EVALUATION_PLAN.md, section 9).

One row per selected test view:
    RGB | depth (laser scan) | DA3 depth | AbsRel error of DA3 | DA3 depth with confidence >= threshold
Depth uses one shared range per row (2nd-98th percentile of the ground truth), AbsRel the range 0..--max-relerr.
Both use the single-hue ramp of figures.py (light = near / small error); invalid or rejected pixels are dark grey.
The view per scene is the test frame whose raw DA3 AbsRel is closest to the scene median over the test frames
(metrics_da3.json of eval_da3.py), or an explicit scene:frame.

Run in the eval-fusion environment after eval_da3.py:
    python evaluation/da3_figures.py --views c5439f4607:frame_001440 --scenes 286b55a2bf 7831862f02
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from common.config import load_config, load_split  # noqa: E402
from common.export_utils import load_depth  # noqa: E402
from figures import colorize, grid, tile  # noqa: E402


def typical_view(metrics, test):
    vals = {n: r["raw"]["abs_rel"] for n, r in metrics["per_image"].items() if n in test and "raw" in r}
    med = np.median(list(vals.values()))
    return min(vals, key=lambda n: abs(vals[n] - med))


def view_row(cfg, root, scene, view, max_relerr):
    data = cfg["paths"]["data_root"] / scene
    max_depth, thr = cfg["fusion"]["max_depth"], cfg["fusion"]["da3_conf_threshold"]
    m = json.loads((root / scene / "da3" / "metrics_da3.json").read_text())["per_image"][view]
    rgb = cv2.imread(str(data / "images" / f"{view}.png"))
    g = load_depth(data / "depth_gt" / f"{view}.png")
    d = load_depth(data / "depth_da3" / f"{view}.png")
    conf = np.load(data / "conf_da3" / f"{view}.npy").astype(np.float32)
    gv = (g > 0) & (g <= max_depth)
    lo, hi = np.percentile(g[gv], [2, 98])
    both = gv & (d > 0)
    relerr = np.zeros_like(g)
    relerr[both] = np.abs(d[both] - g[both]) / g[both]
    keep = (d > 0) & (conf >= thr)
    return [
        tile(rgb, f"{scene}", view),
        tile(colorize(g, lo, hi, gv), "Depth (laser scan)", f"{lo:.1f}-{hi:.1f} m"),
        tile(colorize(d, lo, hi, d > 0), "DA3", f"AbsRel {m['raw']['abs_rel']:.3f}"),
        tile(colorize(relerr, 0, max_relerr, both), "DA3 rel. error", f"scale 0-{max_relerr:.2f}"),
        tile(colorize(d, lo, hi, keep), f"DA3, conf >= {thr:g}",
             f"AbsRel {m['conf']['abs_rel']:.3f}, {100 * m['conf']['coverage']:.0f}%"),
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--scenes", nargs="*", default=[], help="Scenes with an automatically chosen typical test view")
    p.add_argument("--views", nargs="*", default=[], help="Explicit views as scene:frame (placed first)")
    p.add_argument("--max-relerr", type=float, default=0.10, help="AbsRel shown as the darkest colour")
    p.add_argument("--out", type=Path, default=EVAL_DIR / "reports/fusion/figures/da3_depth.jpg")
    a = p.parse_args()
    cfg = load_config(a.config)
    root = a.results_root or cfg["paths"]["results_root"]
    jobs = [tuple(v.split(":")) for v in a.views]
    for s in a.scenes:
        test = {Path(n).stem for n in load_split(cfg, s)["test"]}
        jobs.append((s, typical_view(json.loads((root / s / "da3" / "metrics_da3.json").read_text()), test)))
    rows = [view_row(cfg, root, s, v, a.max_relerr) for s, v in jobs]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), grid(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    for s, v in jobs:
        print(f"{s}: {v}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
