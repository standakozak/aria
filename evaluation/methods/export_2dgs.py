"""Export a trained gsplat 2DGS model to the shared result format.

Renders exactly like Runner.eval() in gsplat's examples/simple_trainer_2dgs.py (rasterization_2dgs, "RGB+ED",
black background, near/far planes of the training config), using gsplat's COLMAP Parser/Dataset:
  * renders/test: RGB
  * depth/{train,test}: expected z-depth (alpha-normalized "ED"); invalid where alpha < min_alpha
  * depth_median/{train,test}: median depth of 2DGS (for the mean vs. median comparison)
  * normals/test: from the expected depth map (same definition for all methods)

Run in the "eval-2dgs" environment from gsplat's examples directory.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, os.getcwd())  # the method's repository (run from there), for its non-installed modules
from common.export_utils import (check_split, normals_from_depth, save_depth, save_normals, save_rgb,  # noqa: E402
                                 write_stats)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cfg", type=Path, required=True, help="cfg.json written by simple_trainer_2dgs.py")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-alpha", type=float, default=0.5)
    a = p.parse_args()

    from datasets.colmap import Dataset, Parser
    from gsplat.rendering import rasterization_2dgs

    cfg = json.loads(a.cfg.read_text())  # vars() of the training Config
    if cfg.get("normalize_world_space", True):
        raise RuntimeError("normalize_world_space must be false to export metric depth")
    parser = Parser(data_dir=str(a.data), factor=cfg["data_factor"], normalize=False, test_every=cfg["test_every"])
    datasets = {"train": Dataset(parser, split="train"), "test": Dataset(parser, split="val")}
    names = {k: [parser.image_names[i] for i in ds.indices] for k, ds in datasets.items()}
    check_split(names, json.loads(a.split.read_text()))

    ckpt = torch.load(a.checkpoint, map_location="cuda", weights_only=False)
    s = ckpt["splats"]
    means, quats = s["means"], s["quats"]
    scales, opacities = torch.exp(s["scales"]), torch.sigmoid(s["opacities"])
    colors = torch.cat([s["sh0"], s["shN"]], 1)

    times = []
    for key, ds in datasets.items():
        for i in range(len(ds)):
            data = ds[i]
            name = Path(names[key][i]).stem
            c2w = data["camtoworld"][None].cuda()
            K = data["K"][None].cuda()
            h, w = data["image"].shape[:2]
            with torch.no_grad():
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                rc, ra, _, _, _, rmed, _ = rasterization_2dgs(
                    means=means, quats=quats, scales=scales, opacities=opacities, colors=colors,
                    viewmats=torch.linalg.inv(c2w), Ks=K, width=w, height=h, packed=cfg["packed"],
                    sh_degree=cfg["sh_degree"], near_plane=cfg["near_plane"], far_plane=cfg["far_plane"],
                    render_mode="RGB+ED")
                torch.cuda.synchronize()
                if key == "test":
                    times.append(time.perf_counter() - t0)
            alpha = ra[0, ..., 0]
            valid = alpha >= a.min_alpha
            depth = torch.where(valid, rc[0, ..., 3], torch.zeros_like(alpha)).cpu().numpy()
            median = torch.where(valid, rmed[0, ..., 0], torch.zeros_like(alpha)).cpu().numpy()
            save_depth(a.out / "depth" / key / f"{name}.png", depth)
            save_depth(a.out / "depth_median" / key / f"{name}.png", median)
            if key == "test":
                save_rgb(a.out / "renders/test" / f"{name}.png", rc[0, ..., :3].clamp(0, 1).cpu().numpy())
                save_normals(a.out / "normals/test" / f"{name}.png", normals_from_depth(depth, K[0].cpu().numpy()))

    t = np.array(times[1:] if len(times) > 1 else times)
    write_stats(a.out, {
        "method_family": "gsplat",
        "model_type": cfg["model_type"],
        "n_gaussians": int(means.shape[0]),
        "iterations": int(ckpt["step"]) + 1,
        "depth_type": "expected (alpha-normalized), z-depth; depth_median: median depth",
        "min_alpha": a.min_alpha,
        "render_fps": float(1.0 / t.mean()) if len(t) else None,
        "render_ms_mean": float(t.mean() * 1000) if len(t) else None,
        "resolution": [int(w), int(h)],
        "n_train": len(names["train"]), "n_test": len(names["test"]),
    })


if __name__ == "__main__":
    main()
