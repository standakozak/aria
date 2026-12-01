"""Train a method on a prepared ScanNet++ scene and export it to the shared result format (EVALUATION_PLAN.md, §3).

Stages (each one profiled: wall-clock time, peak GPU memory of the process tree via NVML, peak RAM):
  train   the method's own training script in its own conda environment
  export  methods/export_<family>.py: test RGB, train/test depth, test normals, render FPS, #Gaussians
  mesh    the method's native mesh extraction (GOF: marching tetrahedra with binary search), if it has one

Results go to <results_root>/<scene>/<method>/ (see common/export_utils.py); native training outputs to train/,
logs to logs/<stage>.log, and everything is summarised in meta.json.

Methods: 3dgrt, 3dgut, 3dgrt_mcmc, 3dgut_mcmc, 2dgs, gof (main comparison, no PPISP) and 3dgut_ppisp,
3dgut_mcmc_ppisp (separate PPISP report).

With --iterations below 30000 (test runs), the start/end iterations of densification and of the regularisers, the
learning-rate decay and the PPISP distillation are scaled by iterations / 30000 so every code path is exercised.
Frequencies (densification interval, opacity reset, SH degree increase) are kept: scaling them would densify far too
often for the optimiser to keep up.

Run in the eval-fusion environment:
    python evaluation/methods/run_method.py --method 3dgut_mcmc --scene 286b55a2bf [--iterations 30000]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))
from common.config import load_config  # noqa: E402
from common.profiler import run_profiled  # noqa: E402

FULL = 30000  # schedule reference of all methods

# 3DGRUT app configs and post-processing
GRUT_METHODS = {
    "3dgrt": ("apps/colmap_3dgrt.yaml", None),
    "3dgut": ("apps/colmap_3dgut.yaml", None),
    "3dgrt_mcmc": ("apps/colmap_3dgrt_mcmc.yaml", None),
    "3dgut_mcmc": ("apps/colmap_3dgut_mcmc.yaml", None),
    "3dgut_ppisp": ("apps/colmap_3dgut.yaml", "ppisp"),
    "3dgut_mcmc_ppisp": ("apps/colmap_3dgut_mcmc.yaml", "ppisp"),
}
METHODS = list(GRUT_METHODS) + ["2dgs", "gof"]


def family(method):
    return "3dgrut" if method in GRUT_METHODS else method


def sc(value, s):
    """Scale an iteration count."""
    return max(1, int(round(value * s)))


def env_for(cfg, method):
    """Environment of a conda env without `conda run` (whose overhead would be included in the timings):
    its bin/ first on PATH (ninja for JIT builds) and the CUDA toolchain of the activation hooks."""
    import subprocess

    base = subprocess.run(["conda", "info", "--base"], capture_output=True, text=True).stdout.strip()
    prefix = Path(base) / "envs" / cfg["envs"][family(method)]
    env = dict(os.environ)
    env.update({
        "PATH": f"{prefix / 'bin'}:{env['PATH']}",
        "CONDA_PREFIX": str(prefix),
        "CUDA_HOME": env.get("CUDA_HOME", "/usr"),
        "CC": env.get("CC", "/usr/bin/gcc-11"),
        "CXX": env.get("CXX", "/usr/bin/g++-11"),
        "TORCH_CUDA_ARCH_LIST": env.get("TORCH_CUDA_ARCH_LIST", "8.9"),
        "PYTHONUNBUFFERED": "1",
    })
    return prefix / "bin/python", env


def grut_commands(cfg, method, data, split, out, iters):
    app, pp = GRUT_METHODS[method]
    s = iters / FULL
    t = cfg["training"]
    train = [
        "train.py", "--config-name", app,
        f"path={data}", f"out_dir={out / 'train'}", f"experiment_name={method}",
        f"n_iterations={iters}", f"seed_initialization={t['seed']}",
        "dataset.downsample_factor=1", f"dataset.test_split_interval={cfg['split']['test_every']}",
        "dataset.normalize_world_space=false", "dataset.load_exif=false",
        "model.background.color=black", f"model.progressive_training.max_n_features={t['sh_degree']}",
        "test_last=false", "val_frequency=999999999", f"checkpoint.iterations=[{iters}]",
        "with_gui=false", "use_wandb=false",
        f"scheduler.positions.max_steps={iters}", f"scheduler.features.max_steps={iters}",
    ]
    if "mcmc" in method:
        train += [f"strategy.relocate.end_iteration={sc(25000, s)}", f"strategy.add.end_iteration={sc(25000, s)}",
                  f"strategy.perturb.end_iteration={sc(27500, s)}",
                  f"strategy.relocate.start_iteration={sc(500, s)}", f"strategy.add.start_iteration={sc(500, s)}"]
    else:
        train += [f"strategy.densify.start_iteration={sc(500, s)}", f"strategy.densify.end_iteration={sc(15000, s)}",
                  f"strategy.prune.start_iteration={sc(500, s)}", f"strategy.prune.end_iteration={sc(15000, s)}"]
    if pp:
        train += [f"post_processing.method={pp}",
                  f"post_processing.n_distillation_steps={sc(t['ppisp_distillation_steps'], s)}"]

    def export(run_dir):
        ckpt = sorted(Path(run_dir).glob("**/ckpt_last.pt"), key=os.path.getmtime)
        if not ckpt:
            raise FileNotFoundError(f"no ckpt_last.pt in {run_dir}")
        return [str(EVAL_DIR / "methods/export_3dgrut.py"), "--checkpoint", str(ckpt[-1]), "--data", str(data),
                "--split", str(split), "--out", str(out), "--min-alpha", str(t["min_alpha"])]

    return {"cwd": cfg["paths"]["grut_dir"], "train": train, "export": lambda: export(out / "train"), "mesh": None,
            "model_files": lambda: sorted((out / "train").glob("**/ckpt_last.pt"))}


def gsplat_2dgs_commands(cfg, method, data, split, out, iters):
    s = iters / FULL
    t = cfg["training"]
    train = [
        "simple_trainer_2dgs.py", "--disable-viewer", "--data-dir", str(data), "--result-dir", str(out / "train"),
        "--data-factor", "1", "--test-every", str(cfg["split"]["test_every"]), "--no-normalize-world-space",
        "--model-type", "2dgs", "--sh-degree", str(t["sh_degree"]),
        "--normal-loss", "--dist-loss",  # the 2DGS regularisers (off by default in gsplat)
        "--max-steps", str(iters), "--eval-steps", "-1", "--save-steps", str(iters),
        "--normal-start-iter", str(sc(7000, s)), "--dist-start-iter", str(sc(3000, s)),
        "--refine-start-iter", str(sc(500, s)), "--refine-stop-iter", str(sc(15000, s)),
    ]
    ckpt = out / "train/ckpts" / f"ckpt_{iters - 1}.pt"
    export = [str(EVAL_DIR / "methods/export_2dgs.py"), "--checkpoint", str(ckpt), "--cfg", str(out / "train/cfg.json"),
              "--data", str(data), "--split", str(split), "--out", str(out), "--min-alpha", str(t["min_alpha"])]
    return {"cwd": cfg["paths"]["gsplat_dir"] / "examples", "train": train, "export": lambda: export, "mesh": None,
            "model_files": lambda: [ckpt]}


def gof_commands(cfg, method, data, split, out, iters):
    s = iters / FULL
    t = cfg["training"]
    model = out / "train"
    train = [
        "train.py", "-s", str(data), "-m", str(model), "--eval", "-r", "1", "--sh_degree", str(t["sh_degree"]),
        "--iterations", str(iters), "--save_iterations", str(iters), "--test_iterations", str(iters),
        "--position_lr_max_steps", str(iters),
        "--densify_from_iter", str(sc(500, s)), "--densify_until_iter", str(sc(15000, s)),
        "--distortion_from_iter", str(sc(15000, s)), "--depth_normal_from_iter", str(sc(15000, s)),
        "--port", "0",
        # keep the training images in CPU memory: with them on the GPU, training peaked at 22 of 24 GB on a
        # 159-image scene (286b55a2bf), and the other scenes have up to 2.5x more images
        "--data_device", "cpu",
    ]
    export = [str(EVAL_DIR / "methods/export_gof.py"), "--model", str(model), "--iteration", str(iters),
              "--data", str(data), "--split", str(split), "--out", str(out), "--min-alpha", str(t["min_alpha"])]
    # GOF's extract_mesh.py with a chunked frustum mask (the original needs n_views x 9 x n_gaussians x 16 B at once)
    mesh = [str(EVAL_DIR / "methods/gof_extract_mesh.py"), "-m", str(model), "-s", str(data), "--iteration", str(iters)]

    def collect_mesh():
        src = model / "test" / f"ours_{iters}" / "fusion" / "mesh_binary_search_7.ply"
        dst = out / "native_mesh.ply"
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        shutil.move(str(src), dst)
        cells = src.parent / "cells.pt"  # tetrahedralisation cache, not needed afterwards
        if cells.exists():
            cells.unlink()

    return {"cwd": cfg["paths"]["gof_dir"], "train": train, "export": lambda: export, "mesh": mesh,
            "collect_mesh": collect_mesh,
            "model_files": lambda: [model / "point_cloud" / f"iteration_{iters}" / "point_cloud.ply"]}


def build(cfg, method, data, split, out, iters):
    if method in GRUT_METHODS:
        return grut_commands(cfg, method, data, split, out, iters)
    if method == "2dgs":
        return gsplat_2dgs_commands(cfg, method, data, split, out, iters)
    if method == "gof":
        return gof_commands(cfg, method, data, split, out, iters)
    raise ValueError(method)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--scene", required=True)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--iterations", type=int, default=None, help="Default: training.iterations of the config")
    p.add_argument("--results-root", type=Path, default=None, help="Default: paths.results_root of the config")
    p.add_argument("--stages", nargs="+", default=["train", "export", "mesh"], choices=["train", "export", "mesh"])
    p.add_argument("--overwrite", action="store_true", help="Delete existing results of this method/scene first")
    a = p.parse_args()

    cfg = load_config(a.config)
    iters = a.iterations or cfg["training"]["iterations"]
    data = cfg["paths"]["data_root"] / a.scene
    split = cfg["paths"]["splits_dir"] / f"{a.scene}.json"
    out = ((a.results_root or cfg["paths"]["results_root"]) / a.scene / a.method).resolve()
    if not (data / "meta.json").exists() or not split.exists():
        sys.exit(f"Scene {a.scene} is not prepared (run prepare_scannetpp.py)")
    if a.overwrite and out.exists() and "train" in a.stages:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    spec = build(cfg, a.method, data, split, out, iters)
    python, env = env_for(cfg, a.method)
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({"method": a.method, "scene": a.scene, "iterations": iters, "data": str(data),
                 "environment": cfg["envs"][family(a.method)], "stages": meta.get("stages", {})})

    for stage in a.stages:
        if stage == "mesh" and spec["mesh"] is None:
            continue
        if stage == "export":
            for d in ("renders", "renders_noppisp", "depth", "depth_median", "normals"):
                shutil.rmtree(out / d, ignore_errors=True)
        cmd = {"train": lambda: spec["train"], "export": spec["export"], "mesh": lambda: spec["mesh"]}[stage]()
        print(f"[{a.method} | {a.scene}] {stage} ...", flush=True)
        stats = run_profiled([str(python)] + [str(c) for c in cmd], out / "logs" / f"{stage}.log",
                             cwd=spec["cwd"], env=env)
        stats["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        meta["stages"][stage] = stats
        if stats["returncode"] == 0 and stage == "mesh":
            spec["collect_mesh"]()
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"[{a.method} | {a.scene}] {stage}: {stats}", flush=True)
        if stats["returncode"] != 0:
            sys.exit(f"{stage} failed, see {out / 'logs' / f'{stage}.log'}")

    files = [f for f in spec["model_files"]() if Path(f).exists()]
    meta["model_size_mb"] = round(sum(Path(f).stat().st_size for f in files) / 1024**2, 2) if files else None
    stats_file = out / "export_stats.json"
    if stats_file.exists():
        meta["export"] = json.loads(stats_file.read_text())
    if (out / "native_mesh.ply").exists():
        meta["native_mesh_mb"] = round((out / "native_mesh.ply").stat().st_size / 1024**2, 2)
    meta_path.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
