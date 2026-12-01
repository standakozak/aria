"""Convert the DA3 predictions of run_da3_inference.py to the evaluation format (EVALUATION_PLAN.md, sections 4-5).

run_da3_inference.py (DA3NESTED-GIANT-LARGE-1.1 backend, align_to_input_ext_scale) writes one NPZ per frame with depth
and confidence at the processing resolution (504x378 for the 936x696 images) and the input poses. This script
resamples both onto the evaluation cameras (nearest neighbour through the two pinhole models, so no depth values are
blended across edges) and writes, per scene:
    <data_root>/<scene>/depth_da3/<frame>.png   uint16 mm, 0 = invalid
    <data_root>/<scene>/conf_da3/<frame>.npy    float16 DA3 confidence
It checks that the DA3 poses equal the COLMAP poses (the depth is then in the metric COLMAP/mesh frame).

Run in the eval-fusion environment:
    python evaluation/prepare_da3.py --da3-root workspace/gallery/scannetpp_eval [--scenes ...]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from common.colmap_io import read_model  # noqa: E402
from common.config import load_config, scene_ids  # noqa: E402
from common.export_utils import save_depth  # noqa: E402


def resample_nearest(src, K_src, K_dst, w, h):
    """Nearest-neighbour resampling of a map from camera K_src to camera K_dst (same pose, pixel centres at +0.5)."""
    u = (np.arange(w) + 0.5 - K_dst[0, 2]) / K_dst[0, 0] * K_src[0, 0] + K_src[0, 2]
    v = (np.arange(h) + 0.5 - K_dst[1, 2]) / K_dst[1, 1] * K_src[1, 1] + K_src[1, 2]
    ui = np.clip(np.floor(u).astype(int), 0, src.shape[1] - 1)
    vi = np.clip(np.floor(v).astype(int), 0, src.shape[0] - 1)
    return src[np.ix_(vi, ui)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--da3-root", type=Path, required=True, help="Directory with one DA3 export directory per scene")
    p.add_argument("--scenes", nargs="*")
    a = p.parse_args()
    cfg = load_config(a.config)
    for scene in scene_ids(cfg, a.scenes):
        src_dir = a.da3_root / scene
        if not src_dir.is_dir():
            print(f"{scene}: no DA3 output, skipped")
            continue
        data = cfg["paths"]["data_root"] / scene
        cams, imgs, _ = read_model(data / "sparse/0", read_points=False)
        (data / "depth_da3").mkdir(exist_ok=True)
        (data / "conf_da3").mkdir(exist_ok=True)
        max_pose_err, n = 0.0, 0
        for im in imgs.values():
            stem = Path(im.name).stem
            z = np.load(src_dir / f"{stem}.npz")
            cam = cams[im.camera_id]
            max_pose_err = max(max_pose_err, float(np.abs(z["extrinsics"][:3] - im.world_to_cam()[:3]).max()))
            K_src = z["intrinsics"].astype(np.float64)
            depth = resample_nearest(z["depth"], K_src, cam.K(), cam.width, cam.height)
            save_depth(data / "depth_da3" / f"{stem}.png", depth)
            if "conf" in z:
                conf = resample_nearest(z["conf"], K_src, cam.K(), cam.width, cam.height)
                np.save(data / "conf_da3" / f"{stem}.npy", conf.astype(np.float16))
            n += 1
        if max_pose_err > 1e-4:
            raise RuntimeError(f"{scene}: DA3 poses differ from COLMAP by up to {max_pose_err:.2e}")
        print(f"{scene}: {n} frames, max pose difference to COLMAP {max_pose_err:.1e}")


if __name__ == "__main__":
    main()
