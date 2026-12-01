"""Data checks for the ScanNet++ evaluation (EVALUATION_PLAN.md, section 2, step 1).

For every scene:
  * counts of iPhone images, posed iPhone images (COLMAP) and ground-truth depth maps (render_depth)
  * camera models and image sizes
  * whether the camera centres lie inside the ground-truth mesh bounding box (poses in the mesh frame)
  * depth units and camera model of render_depth: the mesh is raycast from sampled iPhone poses with
    (a) the distorted OPENCV camera and (b) the pinhole camera without distortion, and both are compared
    with render_depth / depth_scale. The hypothesis with the smaller error is reported.
  * number of SfM points with at least two iPhone observations (render_rgb images are mesh renders and dropped)

Run in the eval-fusion environment:
    python evaluation/check_scannetpp.py /home/stani/projects/scannet/scannetpp --output evaluation/reports/data_check.json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image as PILImage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.colmap_io import read_model  # noqa: E402

SUBDIR = "merge_dslr_iphone"
COLMAP = "colmap/sparse_render_rgb"


def ray_directions(cam, distorted, stride):
    """Camera-frame ray directions (z = 1) for the pixel centres of a (strided) image grid."""
    u, v = np.meshgrid(np.arange(0, cam.width, stride) + 0.5, np.arange(0, cam.height, stride) + 0.5)
    pix = np.stack([u, v], -1).reshape(-1, 1, 2).astype(np.float64)
    K = cam.K()
    if distorted:
        # pixel -> normalized undistorted coordinates through the OPENCV distortion model
        xy = cv2.undistortPointsIter(pix, K, cam.opencv_dist(), None, None,
                                     (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-10)).reshape(-1, 2)
    else:
        xy = (pix.reshape(-1, 2) - K[:2, 2]) / np.diag(K)[:2]
    return np.concatenate([xy, np.ones((len(xy), 1))], 1), u.shape


def raycast_depth(scene, image, cam, distorted, stride):
    """z-depth of the mesh seen from an image (inf where no hit)."""
    d_cam, shape = ray_directions(cam, distorted, stride)
    c2w = image.cam_to_world()
    d_world = d_cam @ c2w[:3, :3].T  # z = 1 in the camera frame, so t_hit is the z-depth
    o = np.broadcast_to(c2w[:3, 3], d_world.shape)
    rays = o3d.core.Tensor(np.concatenate([o, d_world], 1).astype(np.float32))
    return scene.cast_rays(rays)["t_hit"].numpy().reshape(shape)


def compare(ray, gt, border):
    """Errors between raycast depth and ground truth for all valid pixels and for the image border."""
    valid = np.isfinite(ray) & (gt > 0)
    out = {}
    for key, mask in (("all", valid), ("border", valid & border)):
        if mask.sum() == 0:
            continue
        diff = np.abs(ray[mask] - gt[mask])
        out[key] = {
            "median_abs_err_m": float(np.median(diff)),
            "inlier_1cm": float((diff < 0.01).mean()),
            "median_ratio_gt_over_ray": float(np.median(gt[mask] / ray[mask])),
        }
    return out


def check_scene(scene_dir, n_frames, stride, depth_scale):
    root = scene_dir / SUBDIR
    rep = {"scene": scene_dir.name}
    iphone = sorted(p.stem for p in (root / "images/iphone").glob("*.jpg"))
    depth = sorted(p.stem for p in (root / "render_depth").glob("*.png"))
    cams, imgs, pts = read_model(root / COLMAP)
    posed = {Path(im.name).stem: im for im in imgs.values() if im.name.startswith("iphone/")}
    rep["n_iphone_images"] = len(iphone)
    rep["n_posed_iphone"] = len(posed)
    rep["n_depth"] = len(depth)
    rep["n_posed_with_depth"] = len(set(posed) & set(depth))
    rep["n_depth_without_pose"] = len(set(depth) - set(posed))
    rep["n_posed_without_image"] = len(set(posed) - set(iphone))
    rep["n_render_rgb_images"] = sum(im.name.startswith("render_rgb/") for im in imgs.values())
    iphone_cam_ids = sorted({im.camera_id for im in posed.values()})
    rep["iphone_cameras"] = {cid: {"model": cams[cid].model, "size": [cams[cid].width, cams[cid].height],
                                   "params": np.round(cams[cid].params, 5).tolist()} for cid in iphone_cam_ids}

    # SfM points that would survive when only iPhone images are kept
    iphone_ids = {im.id for im in posed.values()}
    n_obs = np.array([np.isin(p.image_ids, list(iphone_ids)).sum() for p in pts.values()])
    rep["n_points3D"] = len(pts)
    rep["n_points3D_min2_iphone"] = int((n_obs >= 2).sum())

    mesh = o3d.io.read_triangle_mesh(str(scene_dir / "scans/mesh_aligned_0.05.ply"))
    bmin, bmax = mesh.get_min_bound(), mesh.get_max_bound()
    centers = np.array([im.center() for im in posed.values()])
    rep["mesh"] = {"n_vertices": len(mesh.vertices), "n_triangles": len(mesh.triangles),
                   "bbox_min": bmin.tolist(), "bbox_max": bmax.tolist()}
    rep["cameras_inside_mesh_bbox"] = float(np.all((centers >= bmin - 0.1) & (centers <= bmax + 0.1), 1).mean())

    # depth units / camera model of render_depth
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    names = sorted(set(posed) & set(depth))
    sample = [names[i] for i in np.linspace(0, len(names) - 1, min(n_frames, len(names))).astype(int)]
    per_frame = []
    for name in sample:
        im = posed[name]
        cam = cams[im.camera_id]
        raw = np.array(PILImage.open(root / "render_depth" / f"{name}.png"))
        if raw.shape != (cam.height, cam.width):
            per_frame.append({"frame": name, "error": f"depth shape {raw.shape} != camera {cam.height}x{cam.width}"})
            continue
        gt = raw[::stride, ::stride].astype(np.float64) / depth_scale
        h, w = gt.shape
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
        border = r > 0.8  # distortion is largest near the corners
        res = {"frame": name, "dtype": str(raw.dtype), "max_raw": int(raw.max()), "valid_frac": float((raw > 0).mean())}
        for label, distorted in (("distorted", True), ("pinhole", False)):
            res[label] = compare(raycast_depth(scene, im, cam, distorted, stride), gt, border)
        per_frame.append(res)
    rep["depth_frames"] = per_frame

    ok = [f for f in per_frame if "distorted" in f]
    if ok:
        agg = {}
        for label in ("distorted", "pinhole"):
            for key in ("all", "border"):
                vals = [f[label][key] for f in ok if key in f[label]]
                if vals:
                    agg[f"{label}_{key}"] = {m: float(np.median([v[m] for v in vals])) for m in vals[0]}
        rep["depth_summary"] = agg
        d, p = agg["distorted_border"]["median_abs_err_m"], agg["pinhole_border"]["median_abs_err_m"]
        rep["render_depth_camera"] = "distorted" if d < p else "pinhole"
        rep["depth_scale_ok"] = abs(agg[f"{rep['render_depth_camera']}_all"]["median_ratio_gt_over_ray"] - 1) < 0.01
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data_root", type=Path)
    p.add_argument("--scenes", nargs="*", help="Scene ids (default: all)")
    p.add_argument("--frames", type=int, default=5, help="Frames per scene for the depth check")
    p.add_argument("--stride", type=int, default=2, help="Pixel stride for raycasting")
    p.add_argument("--depth-scale", type=float, default=1000.0, help="render_depth units per metre (hypothesis)")
    p.add_argument("--output", type=Path, default=Path(__file__).parent / "reports/data_check.json")
    a = p.parse_args()

    scenes = a.scenes or sorted(d.name for d in a.data_root.iterdir() if (d / SUBDIR).is_dir())
    reports = []
    hdr = f"{'scene':<12}{'iphone':>7}{'posed':>7}{'depth':>7}{'pose+d':>7}{'pts>=2':>8}{'in_bbox':>8}  depth_cam  err_dist/err_pin(border, mm)  scale_ok"
    print(hdr)
    for s in scenes:
        r = check_scene(a.data_root / s, a.frames, a.stride, a.depth_scale)
        reports.append(r)
        ds = r.get("depth_summary", {})
        e = (f"{ds['distorted_border']['median_abs_err_m'] * 1000:6.1f} / {ds['pinhole_border']['median_abs_err_m'] * 1000:6.1f}"
             if ds else "n/a")
        print(f"{s:<12}{r['n_iphone_images']:>7}{r['n_posed_iphone']:>7}{r['n_depth']:>7}{r['n_posed_with_depth']:>7}"
              f"{r['n_points3D_min2_iphone']:>8}{r['cameras_inside_mesh_bbox']:>8.2f}  {r.get('render_depth_camera', 'n/a'):<10} "
              f"{e:<29} {r.get('depth_scale_ok')}", flush=True)

    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(reports, indent=1))
    print(f"Report written to {a.output}")


if __name__ == "__main__":
    main()
