"""Qualitative figures of the fused meshes: each mesh is raycast from one test camera of the scene.

    meshes_<scene>.jpg   rows = depth sources (+ GOF native mesh), columns = backends at --voxel; Lambertian shading
    errors_<scene>.jpg   same layout, every surface point coloured by its distance to the laser-scan mesh
                         (single-hue ramp, light = 0, dark >= --max-error)
The first column of each row shows the laser-scan mesh from the same camera. Rays start at a near plane of --near
(0.3 m) for every mesh, so surfaces directly in front of the camera (e.g. floaters) do not hide the scene.

Run in the eval-fusion environment:
    python evaluation/fusion_figures.py --scenes c5439f4607 [--voxel 0.02] [--view frame_XXXXXX]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from common.colmap_io import read_model  # noqa: E402
from common.config import load_config, load_split  # noqa: E402
from figures import LUT, grid, tile  # noqa: E402

BACKENDS = ["vdb_carve", "vdb", "o3d_cpu", "o3d_cuda"]
BLABEL = {"vdb_carve": "VDB+carving", "vdb": "VDBFusion", "o3d_cpu": "Open3D CPU", "o3d_cuda": "Open3D CUDA",
          "native": "Marching tetra"}
ROWS = ["gt", "da3", "da3_conf", "3dgut_mcmc", "2dgs", "gof"]
SLABEL = {"3dgut": "3DGUT", "gt": "GT depth", "da3": "DA3", "da3_conf": "DA3 conf>=6", "3dgut_mcmc": "3DGUT+MCMC", "2dgs": "2DGS",
          "gof": "GOF", "native": "GOF native mesh"}


def rays(cam, im, near=0.0):
    fx, fy, cx, cy = cam.params
    u, v = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
    d = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1).reshape(-1, 3)
    c2w = im.cam_to_world()
    dw = d @ c2w[:3, :3].T
    dw /= np.linalg.norm(dw, axis=1, keepdims=True)
    # rays start at `near` along the viewing direction (a near clipping plane for the visualization)
    origin = c2w[:3, 3] + dw * (near * np.linalg.norm(d, axis=1, keepdims=True))  # z = near in camera frame
    return np.concatenate([origin, dw], 1).astype(np.float32)


def render(mesh_path, R, shape, gt_scene, max_err):
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    h, w = shape
    if len(mesh.triangles) == 0:
        blank = np.full((h, w, 3), 40, np.uint8)
        return blank, blank
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    r = sc.cast_rays(o3d.core.Tensor(R))
    t = r["t_hit"].numpy()
    hit = np.isfinite(t)
    n = r["primitive_normals"].numpy()
    shade = np.abs((n * R[:, 3:]).sum(1))
    gray = np.where(hit, 40 + 200 * shade, 252).astype(np.uint8)
    shaded = np.repeat(gray.reshape(h, w, 1), 3, 2)
    pts = R[:, :3] + R[:, 3:] * np.where(hit, t, 0)[:, None]
    err = np.zeros(len(pts), np.float32)
    if hit.any():
        err[hit] = gt_scene.compute_distance(o3d.core.Tensor(pts[hit].astype(np.float32))).numpy()
    col = LUT[(np.clip(err / max_err, 0, 1) * 255).astype(np.uint8)]
    col[~hit] = (252, 252, 252)
    return shaded, col.reshape(h, w, 3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--voxel", type=float, default=0.02)
    p.add_argument("--view", default=None, help="Test frame (default: the middle test frame)")
    p.add_argument("--max-error", type=float, default=0.10)
    p.add_argument("--rows", nargs="+", default=ROWS + ["native"], help="Depth sources (rows); 'native' = GOF mesh")
    p.add_argument("--tag", default="", help="Suffix of the output file names")
    p.add_argument("--near", type=float, default=0.3, help="Near clipping plane of the renders [m]")
    p.add_argument("--out", type=Path, default=EVAL_DIR / "reports/fusion/figures")
    a = p.parse_args()
    cfg = load_config(a.config)
    root = a.results_root or cfg["paths"]["results_root"]
    a.out.mkdir(parents=True, exist_ok=True)
    vname = f"{int(round(a.voxel * 100))}cm"
    for scene in a.scenes:
        data = cfg["paths"]["data_root"] / scene
        cams, imgs, _ = read_model(data / "sparse/0", read_points=False)
        by = {Path(i.name).stem: i for i in imgs.values()}
        test = [Path(n).stem for n in load_split(cfg, scene)["test"]]
        view = a.view or test[len(test) // 2]
        im = by[view]
        cam = cams[im.camera_id]
        R = rays(cam, im, a.near)
        gt_mesh = o3d.io.read_triangle_mesh(str(data / "gt_mesh.ply"))
        gt_scene = o3d.t.geometry.RaycastingScene()
        gt_scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(gt_mesh))
        gt_shaded, _ = render(data / "gt_mesh.ply", R, (cam.height, cam.width), gt_scene, a.max_error)
        rows_s, rows_e = [], []
        for src in a.rows:
            ts, te = [tile(gt_shaded, SLABEL[src], "laser scan")], [tile(gt_shaded, SLABEL[src], "laser scan")]
            items = [("native", root / scene / "gof/native_mesh.ply")] if src == "native" else \
                [(b, root / scene / "fusion" / src / f"{b}_{vname}.ply") for b in BACKENDS]
            for b, path in items:
                if not path.exists():
                    continue
                mj = path.with_suffix(".metrics.json")
                sub = ""
                if mj.exists():
                    m = json.loads(mj.read_text())
                    if m.get("n_pred_points"):
                        sub = f"F5 {m['fscore_5cm']:.2f} CD {100 * m['chamfer']:.1f}cm"
                shaded, err = render(path, R, (cam.height, cam.width), gt_scene, a.max_error)
                label = BLABEL[b]
                ts.append(tile(shaded, label, sub))
                te.append(tile(err, label, sub))
            if len(ts) > 1:
                rows_s.append(ts)
                rows_e.append(te)
        cv2.imwrite(str(a.out / f"meshes_{scene}{a.tag}.jpg"), grid(rows_s), [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(a.out / f"errors_{scene}{a.tag}.jpg"), grid(rows_e), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{scene}: view {view}, {len(rows_s)} rows")


if __name__ == "__main__":
    main()
