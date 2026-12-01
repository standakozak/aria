"""Shared output format of the method exports (numpy + OpenCV only, importable from every environment).

results/<scene>/<method>/
    renders/test/<frame>.png      RGB (8 bit)
    depth/{train,test}/<frame>.png  z-depth, uint16 in mm, 0 = no depth
    normals/test/<frame>.png      camera-frame normals from depth, uint16 RGB, (n + 1) / 2 * 65535, 0 = invalid
    export_stats.json             written by the export scripts (render FPS, #Gaussians, depth type, ...)
    meta.json                     written by run_method.py (timings, memory, sizes)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

DEPTH_SCALE = 1000.0  # uint16 units per metre


def _mkparent(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def save_rgb(path, rgb: np.ndarray):
    """rgb: float HxWx3 in [0, 1] (RGB order)."""
    _mkparent(path)
    img = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def save_depth(path, depth: np.ndarray):
    """depth: float HxW z-depth in metres; non-finite or <= 0 is stored as 0 (invalid)."""
    _mkparent(path)
    d = np.where(np.isfinite(depth) & (depth > 0), depth, 0)
    cv2.imwrite(str(path), np.clip(np.round(d * DEPTH_SCALE), 0, 65535).astype(np.uint16))


def load_depth(path) -> np.ndarray:
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(path)
    return d.astype(np.float32) / DEPTH_SCALE


def normals_from_depth(depth: np.ndarray, K: np.ndarray, step: int = 1) -> np.ndarray:
    """Camera-frame unit normals (x right, y down, z forward) from a z-depth map, facing the camera.

    Central differences of the back-projected points over +-step pixels (step=1 as in 2DGS/GOF); pixels with an
    invalid neighbour are 0. step > 1 reduces the noise from the 1 mm depth quantization of the stored depth maps.
    """
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    pts = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    valid = np.isfinite(depth) & (depth > 0)
    n = np.zeros_like(pts)
    k = step
    dx = pts[k:-k, 2 * k:] - pts[k:-k, :-2 * k]
    dy = pts[2 * k:, k:-k] - pts[:-2 * k, k:-k]
    c = np.cross(dx, dy)
    norm = np.linalg.norm(c, axis=-1, keepdims=True)
    ok = (valid[k:-k, 2 * k:] & valid[k:-k, :-2 * k] & valid[2 * k:, k:-k] & valid[:-2 * k, k:-k]
          & valid[k:-k, k:-k] & (norm[..., 0] > 0))
    c = np.where(ok[..., None], c / np.maximum(norm, 1e-12), 0)
    flip = (c * pts[k:-k, k:-k]).sum(-1) > 0  # make normals face the camera
    c[flip] *= -1
    n[k:-k, k:-k] = c
    return n


def save_normals(path, n: np.ndarray):
    """n: HxWx3 unit normals, zero vectors are invalid."""
    _mkparent(path)
    valid = np.linalg.norm(n, axis=-1) > 0.5
    enc = np.clip(np.round((n + 1) / 2 * 65535), 1, 65535).astype(np.uint16)
    enc[~valid] = 0
    cv2.imwrite(str(path), cv2.cvtColor(enc, cv2.COLOR_RGB2BGR))


def load_normals(path) -> np.ndarray:
    enc = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    n = enc.astype(np.float32) / 65535 * 2 - 1
    n[(enc == 0).all(-1)] = 0
    return n


def check_split(names_by_split: dict, split: dict):
    """Assert that the method's loader returns exactly the frames of the split file."""
    for key, method_key in (("train", "train"), ("test", "test")):
        got = sorted(Path(n).stem for n in names_by_split[method_key])
        want = sorted(Path(n).stem for n in split[key])
        if got != want:
            raise RuntimeError(f"{key} split mismatch: {len(got)} frames from the method loader, {len(want)} in the split "
                               f"file (first differences: {sorted(set(got) ^ set(want))[:5]})")


def write_stats(out_dir, stats: dict):
    path = Path(out_dir) / "export_stats.json"
    path.write_text(json.dumps(stats, indent=1))
