"""Run the TSDF fusion sweep (EVALUATION_PLAN.md, section 5): scenes x depth sources x backends x voxel sizes.

Every fusion is a separate fuse.py process, profiled like the training runs (wall-clock time, peak RAM as PSS, peak
GPU memory via NVML). Outputs: results/<scene>/fusion/<source>/<backend>_<voxel>cm.{ply,json}; the profile is added
to the JSON together with the number of concurrently running fusion jobs.

VDBFusion is multi-threaded (~7 cores), so timings are only comparable between jobs that ran alone. Scenes given
with --timing-scenes are therefore processed first with one job at a time; the remaining jobs may run with
--workers parallel processes (their timings are recorded but flagged with concurrent_jobs > 1).

Voxel sizes: fusion.voxel_sizes for every source, fusion.voxel_sizes_gt_only additionally for the ground truth.
Completed fusions (JSON with a profile) are skipped.

Run in the eval-fusion environment:
    python evaluation/run_fusion.py --scenes ... [--timing-scenes 286b55a2bf] [--workers 3]
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from common.config import load_config  # noqa: E402
from common.profiler import run_profiled  # noqa: E402
from fuse import BACKENDS  # noqa: E402

SPLAT = ["3dgrt", "3dgut", "3dgrt_mcmc", "3dgut_mcmc", "2dgs", "gof"]
SOURCES = ["gt", "da3", "da3_conf"] + SPLAT


def name(backend, voxel):
    return f"{backend}_{int(round(voxel * 100))}cm"


def jobs_for(cfg, scene, sources, backends):
    fc = cfg["fusion"]
    out = []
    for src in sources:
        voxels = list(fc["voxel_sizes"]) + (list(fc.get("voxel_sizes_gt_only", [])) if src == "gt" else [])
        for v in sorted(voxels):
            for b in backends:
                out.append((scene, src, b, v))
    return out


def done(path):
    js = Path(f"{path}.json")
    return js.exists() and "profile" in json.loads(js.read_text()) and Path(f"{path}.ply").exists()


def run_job(cfg, root, job, concurrent, log):
    scene, src, backend, voxel = job
    out = root / scene / "fusion" / src / name(backend, voxel)
    if done(out):
        return job, "skip"
    cmd = [sys.executable, str(EVAL_DIR / "fuse.py"), "--scene", scene, "--source", src, "--backend", backend,
           "--voxel", str(voxel), "--out", str(out), "--da3-conf", str(cfg["fusion"]["da3_conf_threshold"])]
    prof = run_profiled(cmd, root / scene / "fusion" / "logs" / f"{src}_{name(backend, voxel)}.log")
    status = "ok" if prof["returncode"] == 0 and Path(f"{out}.json").exists() else "FAILED"
    if status == "ok":
        stats = json.loads(Path(f"{out}.json").read_text())
        stats["profile"] = {**prof, "concurrent_jobs": concurrent}
        Path(f"{out}.json").write_text(json.dumps(stats, indent=1))
    with open(log, "a") as f:
        f.write(json.dumps({"job": list(job), "status": status, **prof, "concurrent_jobs": concurrent,
                            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    print(f"{time.strftime('%H:%M:%S')} {status:<6} {scene} {src:<11} {name(backend, voxel):<15} "
          f"{prof['time_s']:7.1f} s  GPU {prof['peak_gpu_mem_gb']:5.2f} GB  RAM {prof['peak_ram_gb']:5.2f} GB",
          flush=True)
    return job, status


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--timing-scenes", nargs="*", default=[], help="Scenes run first, one job at a time")
    p.add_argument("--sources", nargs="+", default=SOURCES)
    p.add_argument("--backends", nargs="+", default=BACKENDS, choices=BACKENDS)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    cfg = load_config(a.config)
    root = (a.results_root or cfg["paths"]["results_root"]).resolve()
    log = root / "fusion_log.jsonl"

    timing = [j for s in a.timing_scenes for j in jobs_for(cfg, s, a.sources, a.backends)]
    rest = [j for s in a.scenes if s not in a.timing_scenes for j in jobs_for(cfg, s, a.sources, a.backends)]
    print(f"{len(timing)} timing jobs (sequential), {len(rest)} jobs with {a.workers} workers", flush=True)
    for j in timing:
        run_job(cfg, root, j, 1, log)
    if a.workers <= 1:
        for j in rest:
            run_job(cfg, root, j, 1, log)
    else:
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(lambda j: run_job(cfg, root, j, a.workers, log), rest))


if __name__ == "__main__":
    main()
