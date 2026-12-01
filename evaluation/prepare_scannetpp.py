"""Prepare the ScanNet++ iPhone data for the evaluation (EVALUATION_PLAN.md, section 2).

For every scene:
  1. Keep only the posed iPhone images of colmap/sparse_render_rgb (render_rgb/* are mesh renders and dropped).
  2. Undistort them to a pinhole camera with the *same* intrinsics (as used for render_depth, see
     reports/data_check.json), crop `crop_px` on every side to remove the invalid border, and downscale by
     `downscale` (INTER_AREA). Images are written losslessly (PNG).
  3. Write a COLMAP model (sparse/0, binary, PINHOLE) with renumbered images in sorted name order, 2D observations
     transformed the same way as the images, and only the SfM points seen by >= `min_point_views` iPhone images.
  4. Raycast the ground-truth mesh with the final pinhole cameras: depth_gt/<frame>.png (uint16, mm, 0 = no hit).
     The result is compared with the provided render_depth as a sanity check (stored in meta.json).
  5. Write the split (sorted names, index % test_every == 0 -> test) to <splits_dir>/<scene>.json.

Output layout (standard COLMAP layout read by 3DGRUT, gsplat and GOF):
    <data_root>/<scene>/images/frame_XXXXXX.png
                        sparse/0/{cameras,images,points3D}.bin
                        depth_gt/frame_XXXXXX.png
                        gt_mesh.ply -> <raw scene>/scans/mesh_aligned_0.05.ply
                        meta.json

Run in the eval-fusion environment:
    python evaluation/prepare_scannetpp.py [--scenes 286b55a2bf ...] [--overwrite]
"""

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image as PILImage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.colmap_io import Camera, Image, Point3D, read_model, write_model  # noqa: E402
from common.config import load_config, scene_ids  # noqa: E402


class CameraTransform:
    """Undistortion (same K), crop and downscale of one COLMAP camera.

    COLMAP pixel coordinates have the origin at the corner of the top-left pixel (pixel centres at +0.5);
    OpenCV uses pixel centres at integer coordinates, so the principal point is shifted by 0.5 for OpenCV.
    """

    def __init__(self, cam: Camera, crop: int, scale: int):
        self.cam, self.crop, self.scale = cam, crop, scale
        self.K = cam.K()
        self.dist = cam.opencv_dist()
        self.K_cv = self.K.copy()
        self.K_cv[:2, 2] -= 0.5
        self.map_x, self.map_y = cv2.initUndistortRectifyMap(self.K_cv, self.dist, None, self.K_cv,
                                                             (cam.width, cam.height), cv2.CV_32FC1)
        mx = self.map_x[crop:cam.height - crop, crop:cam.width - crop]
        my = self.map_y[crop:cam.height - crop, crop:cam.width - crop]
        n_bad = int(((mx < 0) | (my < 0) | (mx > cam.width - 1) | (my > cam.height - 1)).sum())
        if n_bad:
            raise ValueError(f"crop_px={crop} leaves {n_bad} invalid pixels for camera {cam.id}; increase crop_px")
        cw, ch = cam.width - 2 * crop, cam.height - 2 * crop
        if cw % scale or ch % scale:
            raise ValueError(f"cropped size {cw}x{ch} is not divisible by downscale={scale}")
        self.width, self.height = cw // scale, ch // scale
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        self.params = np.array([fx / scale, fy / scale, (cx - crop) / scale, (cy - crop) / scale])

    def new_camera(self, cid: int) -> Camera:
        return Camera(cid, "PINHOLE", self.width, self.height, self.params.copy())

    def image(self, img: np.ndarray) -> np.ndarray:
        und = cv2.remap(img, self.map_x, self.map_y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        c = self.crop
        und = und[c:und.shape[0] - c, c:und.shape[1] - c]
        return cv2.resize(und, (self.width, self.height), interpolation=cv2.INTER_AREA)

    def points(self, xy: np.ndarray) -> np.ndarray:
        """Distorted COLMAP pixel coordinates -> coordinates in the final image."""
        if len(xy) == 0:
            return xy
        und = cv2.undistortPointsIter((xy - 0.5).reshape(-1, 1, 2), self.K_cv, self.dist, None, self.K_cv,
                                      (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-10)).reshape(-1, 2)
        return (und + 0.5 - self.crop) / self.scale


def raycast_depth(scene, cam: Camera, image: Image) -> np.ndarray:
    """z-depth (metres) of the mesh for a PINHOLE camera; 0 where no surface is hit."""
    fx, fy, cx, cy = cam.params
    u, v = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
    d_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1).reshape(-1, 3)
    c2w = image.cam_to_world()
    d = d_cam @ c2w[:3, :3].T
    o = np.broadcast_to(c2w[:3, 3], d.shape)
    t = scene.cast_rays(o3d.core.Tensor(np.concatenate([o, d], 1).astype(np.float32)))["t_hit"].numpy()
    t[~np.isfinite(t)] = 0
    return t.reshape(cam.height, cam.width)


def prepare_scene(cfg, scene_id, overwrite):
    dcfg = cfg["data"]
    raw = cfg["paths"]["raw_root"] / scene_id / dcfg["source_subdir"]
    out = cfg["paths"]["data_root"] / scene_id
    if (out / "meta.json").exists() and not overwrite:
        print(f"{scene_id}: already prepared (use --overwrite)")
        return json.loads((out / "meta.json").read_text())
    if out.exists():
        shutil.rmtree(out)
    for d in ("images", "sparse/0", "depth_gt"):
        (out / d).mkdir(parents=True)
    t0 = time.time()

    cams, imgs, pts = read_model(raw / dcfg["colmap_model"])
    iphone = sorted((im for im in imgs.values() if im.name.startswith("iphone/")), key=lambda im: im.name)
    transforms = {cid: CameraTransform(cams[cid], dcfg["crop_px"], dcfg["downscale"])
                  for cid in sorted({im.camera_id for im in iphone})}
    new_cam_id = {cid: i + 1 for i, cid in enumerate(transforms)}
    new_cams = {new_cam_id[cid]: tf.new_camera(new_cam_id[cid]) for cid, tf in transforms.items()}

    # SfM points seen by enough iPhone images; tracks restricted to iPhone images
    new_img_id = {im.id: i + 1 for i, im in enumerate(iphone)}
    new_pts = {}
    for p in pts.values():
        keep = np.isin(p.image_ids, list(new_img_id))
        if keep.sum() >= dcfg["min_point_views"]:
            new_pts[p.id] = Point3D(p.id, p.xyz, p.rgb, p.error,
                                    np.array([new_img_id[i] for i in p.image_ids[keep]]), p.point2D_idxs[keep])

    ext = dcfg["image_format"]
    new_imgs = {}
    for im in iphone:
        tf = transforms[im.camera_id]
        pid = np.where(np.isin(im.point3D_ids, list(new_pts)), im.point3D_ids, -1)
        name = f"{Path(im.name).stem}.{ext}"
        new_imgs[new_img_id[im.id]] = Image(new_img_id[im.id], im.qvec, im.tvec, new_cam_id[im.camera_id], name,
                                            tf.points(im.xys), pid)
    write_model(new_cams, new_imgs, new_pts, out / "sparse/0")

    def convert(im):
        src = raw / "images" / im.name
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(src)
        cv2.imwrite(str(out / "images" / f"{Path(im.name).stem}.{ext}"), transforms[im.camera_id].image(img))

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(convert, iphone))

    # ground-truth depth from the mesh + sanity check against render_depth
    mesh = o3d.io.read_triangle_mesh(str(cfg["paths"]["raw_root"] / scene_id / dcfg["gt_mesh"]))
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    errs, valid_fracs = [], []
    c, s = dcfg["crop_px"], dcfg["downscale"]
    for im in new_imgs.values():
        cam = new_cams[im.camera_id]
        depth = raycast_depth(rc, cam, im)
        valid_fracs.append(float((depth > 0).mean()))
        mm = np.clip(np.round(depth * 1000.0), 0, 65535).astype(np.uint16)
        PILImage.fromarray(mm).save(out / "depth_gt" / f"{Path(im.name).stem}.png")
        ref_path = raw / dcfg["gt_depth_dir"] / f"{Path(im.name).stem}.png"
        if ref_path.exists():
            # nearest full-resolution pixel to each output pixel centre
            ref = np.array(PILImage.open(ref_path)).astype(np.float64) / dcfg["gt_depth_scale"]
            yy = (np.arange(cam.height) * s + c + s // 2).clip(0, ref.shape[0] - 1)
            xx = (np.arange(cam.width) * s + c + s // 2).clip(0, ref.shape[1] - 1)
            ref = ref[np.ix_(yy, xx)]
            m = (ref > 0) & (depth > 0)
            if m.any():
                errs.append(float(np.median(np.abs(ref[m] - depth[m]))))
    gt_mesh_link = out / "gt_mesh.ply"
    gt_mesh_link.symlink_to(cfg["paths"]["raw_root"] / scene_id / dcfg["gt_mesh"])

    # split
    names = sorted(im.name for im in new_imgs.values())
    te = cfg["split"]["test_every"]
    split = {"scene": scene_id, "test_every": te, "rule": "sorted names, index % test_every == 0 -> test",
             "train": [n for i, n in enumerate(names) if i % te != 0],
             "test": [n for i, n in enumerate(names) if i % te == 0]}
    cfg["paths"]["splits_dir"].mkdir(parents=True, exist_ok=True)
    (cfg["paths"]["splits_dir"] / f"{scene_id}.json").write_text(json.dumps(split, indent=1))

    cam0 = next(iter(new_cams.values()))
    meta = {
        "scene": scene_id,
        "n_images": len(new_imgs), "n_train": len(split["train"]), "n_test": len(split["test"]),
        "n_points3D": len(new_pts), "n_points3D_raw": len(pts),
        "cameras": {cid: {"model": c_.model, "width": c_.width, "height": c_.height, "params": c_.params.tolist()}
                    for cid, c_ in new_cams.items()},
        "source_cameras": {cid: {"model": cams[cid].model, "width": cams[cid].width, "height": cams[cid].height,
                                 "params": cams[cid].params.tolist()} for cid in transforms},
        "crop_px": c, "downscale": s, "image_format": ext,
        "depth_gt": {"units": "mm (uint16), 0 = no hit", "source": "raycast of gt_mesh.ply with the PINHOLE cameras",
                     "median_abs_diff_to_render_depth_m": float(np.median(errs)) if errs else None,
                     "mean_valid_fraction": float(np.mean(valid_fracs))},
        "resolution": [cam0.width, cam0.height],
        "time_s": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--scenes", nargs="*")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config)
    print(f"{'scene':<12}{'images':>7}{'train':>7}{'test':>6}{'points':>8}  res        depth_diff_mm  valid  time_s")
    for s in scene_ids(cfg, a.scenes):
        m = prepare_scene(cfg, s, a.overwrite)
        d = m["depth_gt"]["median_abs_diff_to_render_depth_m"]
        print(f"{s:<12}{m['n_images']:>7}{m['n_train']:>7}{m['n_test']:>6}{m['n_points3D']:>8}  "
              f"{m['resolution'][0]}x{m['resolution'][1]}  {d * 1000 if d is not None else float('nan'):>13.2f}"
              f"  {m['depth_gt']['mean_valid_fraction']:.3f}  {m['time_s']:>6}", flush=True)


if __name__ == "__main__":
    main()
