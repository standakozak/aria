"""Run a command and record wall-clock time, peak GPU memory (NVML) and peak RAM of its whole process tree.

GPU memory is the sum of `usedGpuMemory` over all processes of the tree, polled every `interval` seconds. It includes
the CUDA context (~0.3-0.5 GB) and memory reserved by the PyTorch caching allocator, so it is comparable across
methods and frameworks, unlike torch.cuda.max_memory_allocated.
RAM is the sum of the proportional set size (PSS) over the tree, polled every `ram_interval` seconds: shared pages
(e.g. of data-loader workers forked from the main process) are split between the processes instead of being counted
once per process as with RSS.
"""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

import psutil

try:
    import pynvml

    pynvml.nvmlInit()
    _NVML = True
except Exception:  # pragma: no cover - no NVIDIA driver
    _NVML = False


def _gpu_mem_by_pid() -> dict[int, int]:
    if not _NVML:
        return {}
    used = {}
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
            if p.usedGpuMemory is not None:
                used[p.pid] = used.get(p.pid, 0) + p.usedGpuMemory
    return used


def run_profiled(cmd: list[str], log_file: Path, cwd=None, env=None, interval: float = 0.1,
                 ram_interval: float = 1.0) -> dict:
    """Run `cmd` (output appended to log_file) and return its timing/memory statistics."""
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    peak = {"gpu": 0, "rss": 0}
    stop = threading.Event()

    with open(log_file, "a") as log:
        log.write(f"\n$ {' '.join(map(str, cmd))}\n")
        log.flush()
        t0 = time.time()
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        root = psutil.Process(proc.pid)

        def poll():
            last_ram = 0.0
            while not stop.is_set():
                try:
                    tree = [root] + root.children(recursive=True)
                    pids = {p.pid for p in tree}
                    gpu = sum(v for pid, v in _gpu_mem_by_pid().items() if pid in pids)
                    peak["gpu"] = max(peak["gpu"], gpu)
                    if time.time() - last_ram >= ram_interval:
                        last_ram = time.time()
                        ram = 0
                        for p in tree:
                            try:
                                ram += p.memory_full_info().pss
                            except psutil.Error:
                                pass
                        peak["rss"] = max(peak["rss"], ram)
                except psutil.Error:
                    pass
                stop.wait(interval)

        th = threading.Thread(target=poll, daemon=True)
        th.start()
        code = proc.wait()
        stop.set()
        th.join()
        elapsed = time.time() - t0

    return {"returncode": code, "time_s": round(elapsed, 2), "peak_gpu_mem_gb": round(peak["gpu"] / 1024**3, 3),
            "peak_ram_gb": round(peak["rss"] / 1024**3, 3)}
