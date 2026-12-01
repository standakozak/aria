"""Depth and normal metrics of the held-out test views (EVALUATION_PLAN.md, section 6).

Rendered depth (results/<scene>/<method>/depth/test) against the ground-truth depth raycast from the laser-scan
mesh (<data_root>/<scene>/depth_gt), on pixels where both are valid and the ground truth is within
fusion.max_depth:
    abs_rel  mean |d - d_gt| / d_gt          rmse     sqrt(mean (d - d_gt)^2) [m]
    delta1   fraction with max(d/d_gt, d_gt/d) < 1.25
    coverage fraction of valid ground-truth pixels that have a rendered depth (opacity >= min_alpha)
Normals: computed from the rendered depth with common/export_utils.normals_from_depth over +-NORMAL_STEP pixels (the
stored depth is quantized to 1 mm, which makes +-1 pixel differences noisy), compared with the exact normals of the
laser-scan mesh (raycast, camera frame, facing the camera): mean / median angular error in degrees and the fraction
below 11.25 / 30 deg. As a noise floor of this protocol, the same is computed for the ground-truth depth itself
(quantized to mm like the rendered depth) and written to results/<scene>/normal_noise_floor.json.
Per-image values and scene means go to results/<scene>/<method>/metrics_depth.json.

Run in the eval-fusion environment:
    python evaluation/eval_depth.py [--scenes ...] [--methods ...] [--overwrite]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from common.colmap_io import read_model  # noqa: E402
from common.config import load_config, load_split  # noqa: E402
from common.export_utils import load_depth, normals_from_depth  # noqa: E402

NORMAL_STEP = 2


def mesh_normals(scene, cam, image):
    """Exact camera-frame normals of the mesh (facing the camera) for a PINHOLE camera; 0 where nothing is hit."""
    fx, fy, cx, cy = cam.params
    u, v = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
    d_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1).reshape(-1, 3)
    c2w = image.cam_to_world()
    d = d_cam @ c2w[:3, :3].T
    o = np.broadcast_to(c2w[:3, 3], d.shape)
    r = scene.cast_rays(o3d.core.Tensor(np.concatenate([o, d], 1).astype(np.float32)))
    hit = np.isfinite(r["t_hit"].numpy())
    n = r["primitive_normals"].numpy() @ c2w[:3, :3]  # world -> camera
    n[(n * d_cam).sum(-1) > 0] *= -1
    n[~hit] = 0
    return n.reshape(cam.height, cam.width, 3)


def depth_metrics(d, g, max_depth):
    gv = (g > 0) & (g <= max_depth)
    m = gv & (d > 0)
    if not m.any():
        return {"abs_rel": None, "rmse": None, "delta1": None, "coverage": 0.0}
    dm, gm = d[m].astype(np.float64), g[m].astype(np.float64)
    ratio = np.maximum(dm / gm, gm / dm)
    return {"abs_rel": float(np.mean(np.abs(dm - gm) / gm)), "rmse": float(np.sqrt(np.mean((dm - gm) ** 2))),
            "delta1": float(np.mean(ratio < 1.25)), "coverage": float(m.sum() / gv.sum())}


def normal_metrics(n, ng):
    m = (np.linalg.norm(n, axis=-1) > 0.5) & (np.linalg.norm(ng, axis=-1) > 0.5)
    if not m.any():
        return {"normal_mean_deg": None, "normal_median_deg": None, "normal_11.25": None, "normal_30": None}
    cos = np.clip((n[m] * ng[m]).sum(-1), -1, 1)
    ang = np.degrees(np.arccos(cos))
    return {"normal_mean_deg": float(ang.mean()), "normal_median_deg": float(np.median(ang)),
            "normal_11.25": float((ang < 11.25).mean()), "normal_30": float((ang < 30).mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--scenes", nargs="*")
    p.add_argument("--methods", nargs="*")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config)
    root = a.results_root or cfg["paths"]["results_root"]
    max_depth = cfg["fusion"]["max_depth"]
    scenes = a.scenes or sorted(d.name for d in root.iterdir() if d.is_dir())

    for scene in scenes:
        split = load_split(cfg, scene)
        data = cfg["paths"]["data_root"] / scene
        cams, imgs, _ = read_model(data / "sparse/0", read_points=False)
        by_name = {Path(im.name).stem: im for im in imgs.values()}
        K = {s: cams[im.camera_id].K() for s, im in by_name.items()}
        rc = o3d.t.geometry.RaycastingScene()
        rc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.io.read_triangle_mesh(str(data / "gt_mesh.ply"))))
        gt, floor = {}, {}
        for n in split["test"]:
            s = Path(n).stem
            g = load_depth(data / "depth_gt" / f"{s}.png")
            gt[s] = (g, mesh_normals(rc, cams[by_name[s].camera_id], by_name[s]))
            floor[s] = normal_metrics(normals_from_depth(g, K[s], NORMAL_STEP), gt[s][1])
        floor_mean = {k: float(np.mean([r[k] for r in floor.values() if r[k] is not None])) for k in
                      next(iter(floor.values()))}
        (root / scene / "normal_noise_floor.json").write_text(json.dumps(
            {"description": "normals from the mm-quantized ground-truth depth vs. exact mesh normals",
             "normal_step": NORMAL_STEP, "mean": floor_mean, "per_image": floor}, indent=1))
        for mdir in sorted(d for d in (root / scene).iterdir() if d.is_dir()):
            if a.methods and mdir.name not in a.methods:
                continue
            out = mdir / "metrics_depth.json"
            if (out.exists() and not a.overwrite) or not (mdir / "depth/test").is_dir():
                continue
            per_image = {}
            for s, (g, ng) in gt.items():
                d = load_depth(mdir / "depth/test" / f"{s}.png")
                row = depth_metrics(d, g, max_depth)
                row.update(normal_metrics(normals_from_depth(d, K[s], NORMAL_STEP), ng))
                per_image[s] = row
            mean = {k: float(np.mean([r[k] for r in per_image.values() if r[k] is not None]))
                    for k in next(iter(per_image.values()))}
            out.write_text(json.dumps({"n_images": len(per_image), "max_depth": max_depth,
                                       "normal_step": NORMAL_STEP, "mean": mean,
                                       "per_image": per_image}, indent=1))
            print(f"{scene:<12}{mdir.name:<18}AbsRel {mean['abs_rel']:.3f}  RMSE {mean['rmse']:.3f}  "
                  f"d1 {mean['delta1']:.3f}  cov {mean['coverage']:.3f}  normal {mean['normal_mean_deg']:.1f} deg",
                  flush=True)


if __name__ == "__main__":
    main()
