"""Sanity summary of method runs (not the final evaluation): completeness of the exported files, a quick PSNR on the
test renders, depth AbsRel against depth_gt, timings and memory from meta.json.

Run in the eval-fusion environment:
    python evaluation/methods/summarize_runs.py [--results-root evaluation/results_test] [--scenes 1ada7a0617]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))
from common.config import load_config, load_split  # noqa: E402
from common.export_utils import load_depth  # noqa: E402


def summarize(cfg, scene, mdir):
    data = cfg["paths"]["data_root"] / scene
    split = load_split(cfg, scene)
    meta = json.loads((mdir / "meta.json").read_text()) if (mdir / "meta.json").exists() else {}
    ex = meta.get("export", {})
    st = meta.get("stages", {})
    row = {"method": mdir.name, "gaussians": ex.get("n_gaussians"), "fps": ex.get("render_fps")}
    for s in ("train", "export", "mesh"):
        row[f"{s}_s"] = st.get(s, {}).get("time_s")
        row[f"{s}_gpu"] = st.get(s, {}).get("peak_gpu_mem_gb")

    missing = []
    for sub, names in (("renders/test", split["test"]), ("normals/test", split["test"]),
                       ("depth/test", split["test"]), ("depth/train", split["train"])):
        have = {p.stem for p in (mdir / sub).glob("*.png")}
        n = len({Path(x).stem for x in names} - have)
        if n:
            missing.append(f"{sub}:{n}")
    row["complete"] = "yes" if not missing else ",".join(missing)

    psnr = []
    for n in split["test"]:
        r = mdir / "renders/test" / f"{Path(n).stem}.png"
        if r.exists():
            a = cv2.imread(str(r)).astype(np.float64) / 255
            b = cv2.imread(str(data / "images" / n)).astype(np.float64) / 255
            psnr.append(-10 * np.log10(((a - b) ** 2).mean()))
    row["psnr"] = float(np.mean(psnr)) if psnr else None

    absrel, cov = [], []
    for n in split["test"]:
        f = mdir / "depth/test" / f"{Path(n).stem}.png"
        if f.exists():
            d, g = load_depth(f), load_depth(data / "depth_gt" / f"{Path(n).stem}.png")
            m = (d > 0) & (g > 0)
            absrel.append(np.mean(np.abs(d[m] - g[m]) / g[m]))
            cov.append(m.sum() / max((g > 0).sum(), 1))
    row["absrel"] = float(np.mean(absrel)) if absrel else None
    row["depth_cov"] = float(np.mean(cov)) if cov else None
    row["mesh"] = "yes" if (mdir / "native_mesh.ply").exists() else "-"
    return row


def fmt(v, f):
    return "-" if v is None else format(v, f)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--scenes", nargs="*")
    a = p.parse_args()
    cfg = load_config(a.config)
    root = a.results_root or cfg["paths"]["results_root"]
    scenes = a.scenes or sorted(d.name for d in root.iterdir() if d.is_dir())
    cols = ("method", "complete", "psnr", "absrel", "depth_cov", "gaussians", "fps", "train_s", "train_gpu",
            "export_s", "mesh_s", "mesh_gpu", "mesh")
    for scene in scenes:
        print(f"\n{scene}  (PSNR on test renders, AbsRel/coverage of test depth vs. depth_gt; time in s, GPU in GB)")
        print("  ".join(f"{c:>10}" for c in cols))
        for mdir in sorted(d for d in (root / scene).iterdir() if d.is_dir()):
            r = summarize(cfg, scene, mdir)
            vals = [r["method"], r["complete"], fmt(r["psnr"], ".2f"), fmt(r["absrel"], ".3f"),
                    fmt(r["depth_cov"], ".3f"), fmt(r["gaussians"], "d"), fmt(r["fps"], ".0f"),
                    fmt(r["train_s"], ".0f"), fmt(r["train_gpu"], ".2f"), fmt(r["export_s"], ".0f"),
                    fmt(r["mesh_s"], ".0f"), fmt(r["mesh_gpu"], ".2f"), r["mesh"]]
            print("  ".join(f"{v:>10}" for v in vals))


if __name__ == "__main__":
    main()
