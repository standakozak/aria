"""TSDF fusion of one depth source with one backend and voxel size (EVALUATION_PLAN.md, section 5).

Depth sources (training frames of the split only, identical frame list, poses and intrinsics for every source):
    gt          ground-truth depth raycast from the laser-scan mesh (<data_root>/<scene>/depth_gt)
    da3         DA3 depth (<data_root>/<scene>/depth_da3, prepare_da3.py)
    da3_conf    DA3 depth where the DA3 confidence >= --da3-conf (default 6.0, as in the README of run_tsdf_fusion.py)
    <method>    depth rendered by a splatting method (results/<scene>/<method>/depth/train)
Backends (same depth maps, voxel size, truncation = sdf_trunc_factor * voxel, depth range, minimum weight):
    vdb_carve   VDBFusion with space carving (as in run_tsdf_fusion.py)
    vdb         VDBFusion without space carving
    o3d_cpu     Open3D ScalableTSDFVolume (legacy, CPU)
    o3d_cuda    Open3D VoxelBlockGrid (tensor API, CUDA)
Depth outside [min_depth, max_depth] is invalid. Colour is not integrated (the evaluation is geometric, and VDBFusion's
Python API has no colour). A voxel needs at least one observation to be meshed (VDBFusion min_weight / Open3D
weight_threshold 0.5; the legacy Open3D volume meshes every observed voxel). After marching cubes, connected
components with an area below fusion.min_component_area_m2 are removed (same for all backends).

Writes <out>.ply and <out>.json (integration/extraction/clean-up time, mesh size). Usually called by run_fusion.py,
which also records peak RAM/GPU memory of the process.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from common.colmap_io import read_model  # noqa: E402
from common.config import load_config, load_split  # noqa: E402
from common.export_utils import load_depth  # noqa: E402

BACKENDS = ["vdb_carve", "vdb", "o3d_cpu", "o3d_cuda"]
MIN_WEIGHT = 0.5


def load_frames(cfg, scene, source, da3_conf):
    data = cfg["paths"]["data_root"] / scene
    split = load_split(cfg, scene)
    cams, imgs, _ = read_model(data / "sparse/0", read_points=False)
    by_name = {Path(im.name).stem: im for im in imgs.values()}
    lo, hi = cfg["fusion"]["min_depth"], cfg["fusion"]["max_depth"]
    frames = []
    for n in split["train"]:
        s = Path(n).stem
        im = by_name[s]
        if source == "gt":
            d = load_depth(data / "depth_gt" / f"{s}.png")
        elif source in ("da3", "da3_conf"):
            d = load_depth(data / "depth_da3" / f"{s}.png")
            if source == "da3_conf":
                d = np.where(np.load(data / "conf_da3" / f"{s}.npy").astype(np.float32) >= da3_conf, d, 0)
        else:
            d = load_depth(cfg["paths"]["results_root"] / scene / source / "depth/train" / f"{s}.png")
        d = np.where((d >= lo) & (d <= hi), d, 0).astype(np.float32)
        frames.append((d, cams[im.camera_id].K(), im.world_to_cam(), s))
    return frames


def fuse_vdb(frames, voxel, trunc, carve):
    import vdbfusion

    vol = vdbfusion.VDBVolume(voxel, trunc, space_carving=carve)
    t0 = time.perf_counter()
    for d, K, w2c, _ in frames:
        h, w = d.shape
        v, u = np.nonzero(d > 0)
        z = d[v, u]
        pts = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
        c2w = np.linalg.inv(w2c)
        vol.integrate(np.ascontiguousarray(pts @ c2w[:3, :3].T + c2w[:3, 3], dtype=np.float64),
                      np.ascontiguousarray(c2w[:3, 3], dtype=np.float64))
    t1 = time.perf_counter()
    verts, tris = vol.extract_triangle_mesh(fill_holes=True, min_weight=MIN_WEIGHT)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(tris))
    return mesh, t1 - t0, time.perf_counter() - t1


def fuse_o3d_cpu(frames, voxel, trunc, max_depth):
    integ = o3d.pipelines.integration
    vol = integ.ScalableTSDFVolume(voxel_length=voxel, sdf_trunc=trunc, color_type=integ.TSDFVolumeColorType.NoColor)
    t0 = time.perf_counter()
    for d, K, w2c, _ in frames:
        h, w = d.shape
        # Open3D pixel centres are at integer coordinates, COLMAP's at +0.5
        intr = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2] - 0.5, K[1, 2] - 0.5)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.zeros((h, w, 3), np.uint8)), o3d.geometry.Image(d), depth_scale=1.0,
            depth_trunc=max_depth, convert_rgb_to_intensity=False)
        vol.integrate(rgbd, intr, w2c)
    t1 = time.perf_counter()
    mesh = vol.extract_triangle_mesh()
    return mesh, t1 - t0, time.perf_counter() - t1


def fuse_o3d_cuda(frames, voxel, trunc, max_depth):
    dev = o3d.core.Device("CUDA:0")
    vbg = o3d.t.geometry.VoxelBlockGrid(attr_names=("tsdf", "weight"),
                                        attr_dtypes=(o3d.core.float32, o3d.core.float32), attr_channels=((1), (1)),
                                        voxel_size=voxel, block_resolution=16, block_count=50000, device=dev)
    mult = trunc / voxel
    t0 = time.perf_counter()
    for d, K, w2c, _ in frames:
        if not (d > 0).any():  # e.g. everything removed by the DA3 confidence filter; Open3D CUDA aborts on it
            continue
        Kc = K.copy()
        Kc[:2, 2] -= 0.5  # Open3D pixel centres at integer coordinates
        intr = o3d.core.Tensor(Kc, o3d.core.float64)
        extr = o3d.core.Tensor(w2c, o3d.core.float64)
        depth = o3d.t.geometry.Image(o3d.core.Tensor(d)).to(dev)
        coords = vbg.compute_unique_block_coordinates(depth, intr, extr, depth_scale=1.0, depth_max=max_depth,
                                                      trunc_voxel_multiplier=mult)
        vbg.integrate(coords, depth, intr, extr, depth_scale=1.0, depth_max=max_depth, trunc_voxel_multiplier=mult)
    o3d.core.cuda.synchronize()
    t1 = time.perf_counter()
    mesh = vbg.extract_triangle_mesh(weight_threshold=MIN_WEIGHT).to_legacy()
    o3d.core.cuda.synchronize()
    return mesh, t1 - t0, time.perf_counter() - t1


def remove_small_components(mesh, min_area):
    if len(mesh.triangles) == 0:
        return mesh, 0
    ids, counts, areas = mesh.cluster_connected_triangles()
    ids = np.asarray(ids)
    small = np.asarray(areas) < min_area
    remove = small[ids]
    mesh.remove_triangles_by_mask(remove)
    mesh.remove_unreferenced_vertices()
    return mesh, int(remove.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--scene", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--backend", required=True, choices=BACKENDS)
    p.add_argument("--voxel", type=float, required=True)
    p.add_argument("--out", type=Path, required=True,
                   help="Output path without extension (e.g. results/<scene>/fusion/gt/vdb_2cm); .ply/.json appended")
    p.add_argument("--da3-conf", type=float, default=6.0)
    a = p.parse_args()
    cfg = load_config(a.config)
    fc = cfg["fusion"]
    trunc = fc["sdf_trunc_factor"] * a.voxel

    t_load = time.perf_counter()
    frames = load_frames(cfg, a.scene, a.source, a.da3_conf)
    t_load = time.perf_counter() - t_load
    if a.backend in ("vdb_carve", "vdb"):
        mesh, t_int, t_ext = fuse_vdb(frames, a.voxel, trunc, a.backend == "vdb_carve")
    elif a.backend == "o3d_cpu":
        mesh, t_int, t_ext = fuse_o3d_cpu(frames, a.voxel, trunc, fc["max_depth"])
    else:
        mesh, t_int, t_ext = fuse_o3d_cuda(frames, a.voxel, trunc, fc["max_depth"])
    n_raw = len(mesh.triangles)
    t0 = time.perf_counter()
    mesh, n_removed = remove_small_components(mesh, fc["min_component_area_m2"])
    t_clean = time.perf_counter() - t0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(f"{a.out}.ply", mesh)
    stats = {"scene": a.scene, "source": a.source, "backend": a.backend, "voxel": a.voxel, "sdf_trunc": trunc,
             "n_frames": len(frames), "min_depth": fc["min_depth"], "max_depth": fc["max_depth"],
             "min_weight": MIN_WEIGHT, "da3_conf": a.da3_conf if a.source == "da3_conf" else None,
             "valid_depth_fraction": float(np.mean([(f[0] > 0).mean() for f in frames])),
             "time_load_s": round(t_load, 2), "time_integrate_s": round(t_int, 2),
             "time_extract_s": round(t_ext, 2), "time_cleanup_s": round(t_clean, 2),
             "fps_integrate": round(len(frames) / max(t_int, 1e-9), 2),
             "n_triangles_raw": n_raw, "n_triangles_removed": n_removed,
             "n_vertices": len(mesh.vertices), "n_triangles": len(mesh.triangles)}
    Path(f"{a.out}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
