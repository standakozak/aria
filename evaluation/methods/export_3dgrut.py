"""Export a trained 3DGRUT model (3DGRT / 3DGUT, +- MCMC, +- PPISP) to the shared result format.

Loads the checkpoint with 3DGRUT's own Renderer.from_checkpoint (same render overrides as 3DGRUT's evaluation),
then renders with 3DGRUT's ColmapDataset for the train and test splits:
  * renders/test: RGB; with PPISP the novel-view mode (controller, frame_idx = -1) is used and the raw radiance
    without PPISP is written to renders_noppisp/test
  * depth/{train,test}: expected z-depth = (sum_i w_i t_i / sum_i w_i) * d_z, where t_i is the hit distance along
    the unit ray and d_z the z-component of the camera-frame ray; invalid where the opacity is < min_alpha
  * normals/test: from the depth map (3DGUT returns no normals, so the same definition is used for all methods)

Run in the "aria" environment from the 3DGRUT directory.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))
from common.colmap_io import read_model  # noqa: E402
from common.export_utils import (check_split, normals_from_depth, save_depth, save_normals, save_rgb,  # noqa: E402
                                 write_stats)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="Prepared scene directory")
    p.add_argument("--split", type=Path, required=True, help="Split JSON")
    p.add_argument("--out", type=Path, required=True, help="Method result directory")
    p.add_argument("--min-alpha", type=float, default=0.5)
    a = p.parse_args()

    from threedgrut.datasets.dataset_colmap import ColmapDataset
    from threedgrut.render import Renderer
    from threedgrut.utils.render import apply_post_processing

    renderer = Renderer.from_checkpoint(checkpoint_path=str(a.checkpoint), path=str(a.data),
                                        out_dir=str(a.out / "train" / "renderer"), save_gt=False,
                                        computes_extra_metrics=False)
    model, conf, pp = renderer.model, renderer.conf, renderer.post_processing

    cams, imgs, _ = read_model(a.data / "sparse/0", read_points=False)
    K_by_name = {Path(im.name).stem: cams[im.camera_id].K() for im in imgs.values()}
    split = json.loads(a.split.read_text())

    datasets = {
        name: ColmapDataset(conf.path, split=split_name, downsample_factor=conf.dataset.downsample_factor,
                            test_split_interval=conf.dataset.test_split_interval,
                            camera_names=conf.dataset.get("camera_names", None),
                            camera_ids=conf.dataset.get("camera_ids", None),
                            normalize_world_space=conf.dataset.get("normalize_world_space", False))
        for name, split_name in (("train", "train"), ("test", "val"))
    }
    if conf.dataset.get("normalize_world_space", False):
        raise RuntimeError("normalize_world_space must be false to export metric depth")
    names = {k: [Path(x).stem for x in ds.image_paths] for k, ds in datasets.items()}
    check_split(names, split)

    times = []
    for key, ds in datasets.items():
        loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=None)
        for i, batch in enumerate(loader):
            name = names[key][i]
            with torch.no_grad():
                gpu_batch = ds.get_gpu_batch_with_intrinsics(batch)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model(gpu_batch)
                torch.cuda.synchronize()
                if key == "test":
                    times.append(time.perf_counter() - t0)
                opacity = out["pred_opacity"][0, ..., 0]
                dist = out["pred_dist"][0, ..., 0] / opacity.clamp_min(1e-6)
                depth = dist * gpu_batch.rays_dir[0, ..., 2]
                depth = torch.where(opacity >= a.min_alpha, depth, torch.zeros_like(depth)).cpu().numpy()
                save_depth(a.out / "depth" / key / f"{name}.png", depth)
                if key == "test":
                    raw = out["pred_features"][0].clip(0, 1)
                    if pp is not None:
                        pp_out = apply_post_processing(pp, dict(out), gpu_batch, training=False)
                        save_rgb(a.out / "renders/test" / f"{name}.png", pp_out["pred_features"][0].cpu().numpy())
                        save_rgb(a.out / "renders_noppisp/test" / f"{name}.png", raw.cpu().numpy())
                    else:
                        save_rgb(a.out / "renders/test" / f"{name}.png", raw.cpu().numpy())
                    save_normals(a.out / "normals/test" / f"{name}.png", normals_from_depth(depth, K_by_name[name]))

    t = np.array(times[1:] if len(times) > 1 else times)  # first frame as warm-up
    write_stats(a.out, {
        "method_family": "3dgrut",
        "render_method": conf.render.method,
        "strategy": conf.strategy.method,
        "post_processing": conf.post_processing.method,
        "n_gaussians": int(model.num_gaussians),
        "iterations": int(renderer.global_step),
        "depth_type": "expected (alpha-normalized), z-depth",
        "min_alpha": a.min_alpha,
        "render_fps": float(1.0 / t.mean()) if len(t) else None,
        "render_ms_mean": float(t.mean() * 1000) if len(t) else None,
        "resolution": [int(depth.shape[1]), int(depth.shape[0])],
        "n_train": len(names["train"]), "n_test": len(names["test"]),
    })


if __name__ == "__main__":
    main()
