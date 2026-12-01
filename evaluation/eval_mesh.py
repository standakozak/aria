"""Mesh metrics against the laser-scan mesh (EVALUATION_PLAN.md, section 6).

Ground truth (computed once per scene and cached in results/<scene>/fusion/_gt_points.npz):
    n_points samples on gt_mesh.ply (area-uniform, with triangle normals), kept only where they are visible in at
    least one training view: inside the image, and their depth agrees with the ground-truth depth map of that view
    within max(2 cm, 1 %), i.e. not occluded. Surfaces no training camera saw are not evaluated.
Prediction:
    n_points samples on the mesh, kept inside the ground-truth bounding box (+5 cm) and inside at least one training
    view frustum (depth in [min_depth, max_depth]); no occlusion test, so floaters in front of the surface count.
Metrics (distances to the nearest sample of the other set):
    accuracy     mean pred -> gt distance [m]      completeness  mean gt -> pred distance [m]
    chamfer      (accuracy + completeness) / 2
    precision@t  fraction of pred samples within t of gt,  recall@t  fraction of gt samples within t of pred,
    fscore@t     harmonic mean, for t in mesh_eval.thresholds (2 cm, 5 cm)
    normal_consistency  mean |n_pred . n_gt| of nearest neighbours, averaged over both directions
Writes <mesh>.metrics.json next to every evaluated mesh.

Run in the eval-fusion environment:
    python evaluation/eval_mesh.py [--scenes ...] [--overwrite]      # all fused meshes + GOF native meshes
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from common.colmap_io import read_model  # noqa: E402
from common.config import load_config, load_split  # noqa: E402
from common.export_utils import load_depth  # noqa: E402

SEED = 0


def sample(mesh, n):
    o3d.utility.random.seed(SEED)
    mesh.compute_triangle_normals()
    pc = mesh.sample_points_uniformly(number_of_points=n, use_triangle_normal=True)
    return np.asarray(pc.points), np.asarray(pc.normals)


def project(points, cam, im):
    """Pixel coordinates and depth of world points in an image (COLMAP convention, pixel centres at +0.5)."""
    pc = points @ im.R().T + im.tvec
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam.params[0] * pc[:, 0] / z + cam.params[2]
        v = cam.params[1] * pc[:, 1] / z + cam.params[3]
    return u, v, z


def train_views(cfg, scene):
    data = cfg["paths"]["data_root"] / scene
    cams, imgs, _ = read_model(data / "sparse/0", read_points=False)
    by_name = {Path(im.name).stem: im for im in imgs.values()}
    return data, [(cams[by_name[Path(n).stem].camera_id], by_name[Path(n).stem], Path(n).stem)
                  for n in load_split(cfg, scene)["train"]]


def gt_points(cfg, scene, cache):
    if cache.exists():
        z = np.load(cache)
        return z["points"], z["normals"], z["bbox_min"], z["bbox_max"]
    data, views = train_views(cfg, scene)
    mesh = o3d.io.read_triangle_mesh(str(data / "gt_mesh.ply"))
    pts, nrm = sample(mesh, cfg["mesh_eval"]["n_points"])
    visible = np.zeros(len(pts), bool)
    for cam, im, stem in views:
        u, v, z = project(pts, cam, im)
        inside = (z > 0) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        idx = np.nonzero(inside & ~visible)[0]
        if not len(idx):
            continue
        d = load_depth(data / "depth_gt" / f"{stem}.png")
        dz = d[v[idx].astype(int), u[idx].astype(int)]
        ok = (dz > 0) & (np.abs(z[idx] - dz) < np.maximum(0.02, 0.01 * dz))
        visible[idx[ok]] = True
    bmin, bmax = mesh.get_min_bound(), mesh.get_max_bound()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, points=pts[visible], normals=nrm[visible], bbox_min=bmin, bbox_max=bmax,
                        n_sampled=len(pts))
    return pts[visible], nrm[visible], bmin, bmax


def evaluate(cfg, scene, mesh_path, gt, views):
    gp, gn, bmin, bmax = gt
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if len(mesh.triangles) == 0:
        return {"n_pred_points": 0}
    pp, pn = sample(mesh, cfg["mesh_eval"]["n_points"])
    keep = np.all((pp >= bmin - 0.05) & (pp <= bmax + 0.05), 1)
    in_view = np.zeros(len(pp), bool)
    lo, hi = cfg["fusion"]["min_depth"], cfg["fusion"]["max_depth"]
    for cam, im, _ in views:
        idx = np.nonzero(keep & ~in_view)[0]
        if not len(idx):
            break
        u, v, z = project(pp[idx], cam, im)
        in_view[idx[(z >= lo) & (z <= hi) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)]] = True
    pp, pn = pp[keep & in_view], pn[keep & in_view]
    if len(pp) == 0:
        return {"n_pred_points": 0}
    d_pg, i_pg = cKDTree(gp).query(pp, workers=-1)
    d_gp, i_gp = cKDTree(pp).query(gp, workers=-1)
    res = {"n_pred_points": int(len(pp)), "n_gt_points": int(len(gp)),
           "accuracy": float(d_pg.mean()), "completeness": float(d_gp.mean()),
           "accuracy_median": float(np.median(d_pg)), "completeness_median": float(np.median(d_gp))}
    res["chamfer"] = (res["accuracy"] + res["completeness"]) / 2
    for t in cfg["mesh_eval"]["thresholds"]:
        p, r = float((d_pg < t).mean()), float((d_gp < t).mean())
        k = f"{int(round(t * 100))}cm"
        res[f"precision_{k}"], res[f"recall_{k}"] = p, r
        res[f"fscore_{k}"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    nc1 = np.abs((pn * gn[i_pg]).sum(1)).mean()
    nc2 = np.abs((gn * pn[i_gp]).sum(1)).mean()
    res["normal_consistency"] = float((nc1 + nc2) / 2)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--scenes", nargs="*")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config)
    root = a.results_root or cfg["paths"]["results_root"]
    scenes = a.scenes or sorted(d.name for d in root.iterdir() if (d / "fusion").is_dir())
    for scene in scenes:
        meshes = sorted((root / scene / "fusion").glob("*/*.ply"))
        if (root / scene / "gof/native_mesh.ply").exists():
            meshes.append(root / scene / "gof/native_mesh.ply")
        todo = [m for m in meshes if a.overwrite or not m.with_suffix(".metrics.json").exists()]
        if not todo:
            continue
        gt = gt_points(cfg, scene, root / scene / "fusion" / "_gt_points.npz")
        _, views = train_views(cfg, scene)
        for m in todo:
            res = evaluate(cfg, scene, m, gt, views)
            m.with_suffix(".metrics.json").write_text(json.dumps(res, indent=1))
            if res.get("n_pred_points"):
                print(f"{scene:<12}{m.parent.name + '/' + m.stem:<34}acc {res['accuracy'] * 100:6.2f} cm  "
                      f"comp {res['completeness'] * 100:6.2f} cm  F@2cm {res['fscore_2cm']:.3f}  "
                      f"F@5cm {res['fscore_5cm']:.3f}  NC {res['normal_consistency']:.3f}", flush=True)
            else:
                print(f"{scene:<12}{m.parent.name + '/' + m.stem:<34}empty mesh", flush=True)


if __name__ == "__main__":
    main()
