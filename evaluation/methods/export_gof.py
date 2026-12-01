"""Export a trained Gaussian Opacity Fields model to the shared result format.

Loads the model like GOF's render.py (Scene + gaussian_renderer.render with the training kernel size, black
background) and renders the train and test cameras of GOF's own COLMAP loader (--eval, llffhold = 8):
  * renders/test: RGB (channels 0-2 of the GOF rasterizer output)
  * depth/{train,test}: GOF's depth channel (6), the median depth (z of the ray-Gaussian intersection where the
    transmittance falls below 0.5, as used by GOF for its depth-normal loss); invalid where alpha (7) < min_alpha
  * normals/test: from the depth map (same definition for all methods)

Run in the "eval-gof" environment from the GOF directory.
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
from common.colmap_io import read_model  # noqa: E402
from common.export_utils import (check_split, normals_from_depth, save_depth, save_normals, save_rgb,  # noqa: E402
                                 write_stats)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="GOF model directory (-m of train.py)")
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-alpha", type=float, default=0.5)
    a = p.parse_args()

    from argparse import ArgumentParser

    from arguments import ModelParams, PipelineParams, get_combined_args
    from gaussian_renderer import GaussianModel, render
    from scene import Scene

    # GOF's own argument handling: cfg_args of the training run + overrides
    sys.argv = [sys.argv[0], "-m", str(a.model), "-s", str(a.data)]
    gp = ArgumentParser()
    model_params, pipe_params = ModelParams(gp, sentinel=True), PipelineParams(gp)
    args = get_combined_args(gp)
    dataset, pipe = model_params.extract(args), pipe_params.extract(args)
    if not dataset.eval:
        raise RuntimeError("GOF was not trained with --eval (no held-out test images)")

    cams, imgs, _ = read_model(a.data / "sparse/0", read_points=False)
    K_by_name = {Path(im.name).stem: cams[im.camera_id].K() for im in imgs.values()}

    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=a.iteration, shuffle=False)
        background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32,
                                  device="cuda")
        views = {"train": scene.getTrainCameras(), "test": scene.getTestCameras()}
        names = {k: [v.image_name for v in vs] for k, vs in views.items()}
        check_split(names, json.loads(a.split.read_text()))

        times = []
        for key, vs in views.items():
            for view in vs:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = render(view, gaussians, pipe, background, kernel_size=dataset.kernel_size)["render"]
                torch.cuda.synchronize()
                if key == "test":
                    times.append(time.perf_counter() - t0)
                alpha = out[7]
                depth = torch.where(alpha >= a.min_alpha, out[6], torch.zeros_like(alpha)).cpu().numpy()
                save_depth(a.out / "depth" / key / f"{view.image_name}.png", depth)
                if key == "test":
                    save_rgb(a.out / "renders/test" / f"{view.image_name}.png",
                             out[:3].clamp(0, 1).permute(1, 2, 0).cpu().numpy())
                    save_normals(a.out / "normals/test" / f"{view.image_name}.png",
                                 normals_from_depth(depth, K_by_name[view.image_name]))

    t = np.array(times[1:] if len(times) > 1 else times)
    write_stats(a.out, {
        "method_family": "gof",
        "n_gaussians": int(gaussians.get_xyz.shape[0]),
        "iterations": int(scene.loaded_iter),
        "kernel_size": float(dataset.kernel_size),
        "depth_type": "median (transmittance 0.5), z-depth",
        "min_alpha": a.min_alpha,
        "render_fps": float(1.0 / t.mean()) if len(t) else None,
        "render_ms_mean": float(t.mean() * 1000) if len(t) else None,
        "resolution": [int(depth.shape[1]), int(depth.shape[0])],
        "n_train": len(names["train"]), "n_test": len(names["test"]),
    })


if __name__ == "__main__":
    main()
