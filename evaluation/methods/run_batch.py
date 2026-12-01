"""Run run_method.py for several scenes x methods, sequentially (one GPU).

Completed runs (all stages of meta.json with return code 0, native mesh present for GOF) are skipped, so the batch can
be restarted after an interruption; a failed run is retried from scratch. A failed run does not stop the batch.
The batch stops when the free disk space drops below --min-free-gb.

Run in the eval-fusion environment:
    python evaluation/methods/run_batch.py --scenes 286b55a2bf 09c1414f1b --methods all
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))
from common.config import load_config  # noqa: E402
from methods.run_method import METHODS  # noqa: E402

ORDER = ["3dgut", "3dgut_mcmc", "3dgrt", "3dgrt_mcmc", "2dgs", "gof", "3dgut_ppisp", "3dgut_mcmc_ppisp"]


def is_complete(out: Path, method: str) -> bool:
    meta = out / "meta.json"
    if not meta.exists():
        return False
    stages = json.loads(meta.read_text()).get("stages", {})
    needed = ["train", "export"] + (["mesh"] if method == "gof" else [])
    ok = all(stages.get(s, {}).get("returncode") == 0 for s in needed)
    return ok and (method != "gof" or (out / "native_mesh.ply").exists())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--methods", nargs="+", default=["all"])
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--min-free-gb", type=float, default=20.0)
    a = p.parse_args()

    cfg = load_config(a.config)
    root = (a.results_root or cfg["paths"]["results_root"]).resolve()
    methods = ORDER if a.methods == ["all"] else a.methods
    for m in methods:
        if m not in METHODS:
            sys.exit(f"unknown method {m}")

    log = root / "batch_log.jsonl"
    root.mkdir(parents=True, exist_ok=True)
    for scene in a.scenes:
        for method in methods:
            out = root / scene / method
            if is_complete(out, method):
                print(f"skip {scene}/{method} (complete)", flush=True)
                continue
            free = shutil.disk_usage(root).free / 1024**3
            if free < a.min_free_gb:
                sys.exit(f"only {free:.1f} GB free, stopping")
            cmd = [sys.executable, str(EVAL_DIR / "methods/run_method.py"), "--method", method, "--scene", scene,
                   "--results-root", str(root), "--overwrite"]
            if a.config:
                cmd += ["--config", str(a.config)]
            if a.iterations:
                cmd += ["--iterations", str(a.iterations)]
            t0 = time.time()
            print(f"=== {time.strftime('%H:%M:%S')} {scene}/{method}", flush=True)
            code = subprocess.run(cmd).returncode
            entry = {"scene": scene, "method": method, "returncode": code, "time_s": round(time.time() - t0, 1),
                     "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "free_gb": round(free, 1)}
            with open(log, "a") as f:
                f.write(json.dumps(entry) + "\n")
            print(f"=== {scene}/{method}: {'ok' if code == 0 else 'FAILED'} in {entry['time_s'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
