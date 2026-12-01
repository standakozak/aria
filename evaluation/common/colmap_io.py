"""Minimal numpy-only reader/writer for COLMAP sparse models (binary and text).

Only depends on numpy so that it can be imported from every evaluation environment.
Poses follow the COLMAP convention: x_cam = R(qvec) @ x_world + tvec.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# model_id: (name, number of parameters)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}
MODEL_IDS = {name: mid for mid, (name, _) in CAMERA_MODELS.items()}


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def K(self) -> np.ndarray:
        """3x3 intrinsic matrix (pinhole part of the model)."""
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE", "FOV"):
            fx = fy = p[0]
            cx, cy = p[1], p[2]
        else:
            fx, fy, cx, cy = p[:4]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    def opencv_dist(self) -> np.ndarray:
        """Distortion coefficients in OpenCV order (k1, k2, p1, p2[, k3, k4, k5, k6])."""
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "PINHOLE"):
            return np.zeros(4)
        if self.model == "SIMPLE_RADIAL":
            return np.array([p[3], 0, 0, 0])
        if self.model == "RADIAL":
            return np.array([p[3], p[4], 0, 0])
        if self.model == "OPENCV":
            return np.array(p[4:8])
        if self.model == "FULL_OPENCV":
            return np.array(p[4:12])
        raise NotImplementedError(f"No OpenCV distortion mapping for {self.model}")


@dataclass
class Image:
    id: int
    qvec: np.ndarray  # w, x, y, z
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    point3D_ids: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))

    def R(self) -> np.ndarray:
        return qvec_to_rotmat(self.qvec)

    def world_to_cam(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R()
        T[:3, 3] = self.tvec
        return T

    def cam_to_world(self) -> np.ndarray:
        return np.linalg.inv(self.world_to_cam())

    def center(self) -> np.ndarray:
        return -self.R().T @ self.tvec


@dataclass
class Point3D:
    id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    image_ids: np.ndarray
    point2D_idxs: np.ndarray


def qvec_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


# ---------------------------------------------------------------- binary


def _read(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def read_cameras_binary(path) -> dict[int, Camera]:
    cams = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            cid, mid, w, h = _read(f, "iiQQ")
            name, k = CAMERA_MODELS[mid]
            cams[cid] = Camera(cid, name, w, h, np.array(_read(f, "d" * k)))
    return cams


def read_images_binary(path) -> dict[int, Image]:
    imgs = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            iid, *qt, cid = _read(f, "idddddddi")
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            (m,) = _read(f, "Q")
            data = np.frombuffer(f.read(24 * m), dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")]))
            imgs[iid] = Image(iid, np.array(qt[:4]), np.array(qt[4:]), cid, name.decode(),
                              np.stack([data["x"], data["y"]], -1), data["id"].copy())
    return imgs


def read_points3D_binary(path) -> dict[int, Point3D]:
    pts = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            pid, x, y, z, r, g, b, err = _read(f, "QdddBBBd")
            (m,) = _read(f, "Q")
            track = np.frombuffer(f.read(8 * m), dtype="<i4").reshape(-1, 2)
            pts[pid] = Point3D(pid, np.array([x, y, z]), np.array([r, g, b], dtype=np.uint8), err,
                               track[:, 0].copy(), track[:, 1].copy())
    return pts


def write_cameras_binary(cams: dict[int, Camera], path):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for c in cams.values():
            f.write(struct.pack("<iiQQ", c.id, MODEL_IDS[c.model], c.width, c.height))
            f.write(struct.pack("<" + "d" * len(c.params), *c.params))


def write_images_binary(imgs: dict[int, Image], path):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(imgs)))
        for im in imgs.values():
            f.write(struct.pack("<idddddddi", im.id, *im.qvec, *im.tvec, im.camera_id))
            f.write(im.name.encode() + b"\0")
            f.write(struct.pack("<Q", len(im.point3D_ids)))
            for (x, y), pid in zip(im.xys, im.point3D_ids):
                f.write(struct.pack("<ddq", x, y, pid))


def write_points3D_binary(pts: dict[int, Point3D], path):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(pts)))
        for p in pts.values():
            f.write(struct.pack("<QdddBBBd", p.id, *p.xyz, *[int(v) for v in p.rgb], p.error))
            f.write(struct.pack("<Q", len(p.image_ids)))
            f.write(np.stack([p.image_ids, p.point2D_idxs], -1).astype("<i4").tobytes())


# ---------------------------------------------------------------- text


def _lines(path):
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            yield line


def read_cameras_text(path) -> dict[int, Camera]:
    cams = {}
    for line in _lines(path):
        e = line.split()
        cams[int(e[0])] = Camera(int(e[0]), e[1], int(e[2]), int(e[3]), np.array(e[4:], dtype=float))
    return cams


def read_images_text(path) -> dict[int, Image]:
    imgs = {}
    # Each image has two lines; the second (2D points) may be empty, so empty lines are kept
    lines = [l for l in Path(path).read_text().splitlines() if not l.startswith("#")]
    for i in range(0, len(lines) - 1, 2):
        e = lines[i].split()
        if not e:
            continue
        pts = np.array(lines[i + 1].split(), dtype=float).reshape(-1, 3)
        imgs[int(e[0])] = Image(int(e[0]), np.array(e[1:5], float), np.array(e[5:8], float), int(e[8]),
                                " ".join(e[9:]), pts[:, :2], pts[:, 2].astype(np.int64))
    return imgs


def read_points3D_text(path) -> dict[int, Point3D]:
    pts = {}
    for line in _lines(path):
        e = line.split()
        track = np.array(e[8:], dtype=np.int64).reshape(-1, 2)
        pts[int(e[0])] = Point3D(int(e[0]), np.array(e[1:4], float), np.array(e[4:7], dtype=np.uint8),
                                 float(e[7]), track[:, 0], track[:, 1])
    return pts


# ---------------------------------------------------------------- model


def read_model(path, read_points=True):
    """Read cameras, images (and points) from a COLMAP model directory (.bin preferred over .txt)."""
    path = Path(path)
    ext = ".bin" if (path / "cameras.bin").exists() else ".txt"
    if ext == ".bin":
        cams = read_cameras_binary(path / "cameras.bin")
        imgs = read_images_binary(path / "images.bin")
        pts = read_points3D_binary(path / "points3D.bin") if read_points else {}
    else:
        cams = read_cameras_text(path / "cameras.txt")
        imgs = read_images_text(path / "images.txt")
        pts = read_points3D_text(path / "points3D.txt") if read_points else {}
    return cams, imgs, pts


def write_model(cams, imgs, pts, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    write_cameras_binary(cams, path / "cameras.bin")
    write_images_binary(imgs, path / "images.bin")
    write_points3D_binary(pts, path / "points3D.bin")
