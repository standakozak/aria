"""Aggregate the TSDF fusion sweep and the DA3 depth evaluation into tables and charts.

Reads results/<scene>/fusion/<source>/<backend>_<v>cm.{json,metrics.json}, results/<scene>/gof/native_mesh.metrics.json,
results/<scene>/da3/metrics_da3.json and results/<scene>/<method>/metrics_depth.json; writes to --out
(default evaluation/reports/fusion):
    tables.md               all tables
    fusion_per_mesh.csv     one row per fused mesh (all metrics, timings, memory)
    backends.png            F-score and fusion time vs. voxel size per backend (ground-truth depth)
Quality metrics are averaged over all scenes. Timings and memory use only fusions that ran alone
(concurrent_jobs == 1, i.e. the --timing-scenes of run_fusion.py).

Run in the eval-fusion environment:
    python evaluation/aggregate_fusion.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from common.config import load_config  # noqa: E402

BACKENDS = ["vdb_carve", "vdb", "o3d_cpu", "o3d_cuda"]
BLABEL = {"vdb_carve": "VDBFusion (space carving)", "vdb": "VDBFusion", "o3d_cpu": "Open3D CPU (Scalable)",
          "o3d_cuda": "Open3D CUDA (VoxelBlockGrid)"}
SOURCES = ["gt", "da3", "da3_conf", "3dgrt", "3dgut", "3dgrt_mcmc", "3dgut_mcmc", "2dgs", "gof"]
SLABEL = {"gt": "Ground-truth depth", "da3": "DA3", "da3_conf": "DA3 (conf ≥ 6)", "3dgrt": "3DGRT", "3dgut": "3DGUT",
          "3dgrt_mcmc": "3DGRT + MCMC", "3dgut_mcmc": "3DGUT + MCMC", "2dgs": "2DGS", "gof": "GOF"}
COLOR = {"vdb_carve": "#2a78d6", "vdb": "#eb6834", "o3d_cpu": "#1baf7a", "o3d_cuda": "#eda100"}
MARKER = {"vdb_carve": "o", "vdb": "s", "o3d_cpu": "D", "o3d_cuda": "^"}
QKEYS = ["accuracy", "completeness", "chamfer", "precision_2cm", "recall_2cm", "fscore_2cm", "precision_5cm",
         "recall_5cm", "fscore_5cm", "normal_consistency"]


def collect(root, scenes):
    rows = []
    for s in scenes:
        for js in sorted((root / s / "fusion").glob("*/*cm.json")):
            st = json.loads(js.read_text())
            mj = js.with_suffix(".metrics.json")
            if not mj.exists() or "profile" not in st:
                continue
            m = json.loads(mj.read_text())
            pr = st["profile"]
            rows.append({"scene": s, "source": st["source"], "backend": st["backend"], "voxel_cm": round(st["voxel"] * 100),
                         **{k: m.get(k, np.nan) for k in QKEYS},
                         "n_triangles": st["n_triangles"], "n_frames": st["n_frames"],
                         "time_integrate_s": st["time_integrate_s"], "time_extract_s": st["time_extract_s"],
                         "time_total_s": pr["time_s"], "ms_per_frame": 1000 * st["time_integrate_s"] / st["n_frames"],
                         "peak_ram_gb": pr["peak_ram_gb"], "peak_gpu_gb": pr["peak_gpu_mem_gb"],
                         "concurrent_jobs": pr["concurrent_jobs"]})
    return rows


def mean(rows, key, **sel):
    v = [r[key] for r in rows if all(r[k] == x for k, x in sel.items()) and np.isfinite(r[key])]
    return float(np.mean(v)) if v else np.nan


def md_table(header, rows, best=None):
    """rows: list of lists of (value, fmt) or str; best: {col: 'max'|'min'} bolds the best numeric cell."""
    vals = [[c if isinstance(c, str) else (format(c[0], c[1]) if np.isfinite(c[0]) else "-") for c in r] for r in rows]
    for ci, mode in (best or {}).items():
        nums = [(r[ci][0], i) for i, r in enumerate(rows) if not isinstance(r[ci], str) and np.isfinite(r[ci][0])]
        if nums:
            i = (max if mode == "max" else min)(nums)[1]
            vals[i][ci] = f"**{vals[i][ci]}**"
    out = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    out += ["| " + " | ".join(r) + " |" for r in vals]
    return "\n".join(out) + "\n"


def chart(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#3d3d3a",
                         "xtick.color": "#5f5e5a", "ytick.color": "#5f5e5a", "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    tsc = {s for s in {r["scene"] for r in rows} if all(r["concurrent_jobs"] == 1 for r in rows if r["scene"] == s)}
    seq = [r for r in rows if r["scene"] in tsc]
    for b in BACKENDS:
        vs = sorted({r["voxel_cm"] for r in rows if r["source"] == "gt" and r["backend"] == b})
        f2 = [mean(rows, "fscore_2cm", source="gt", backend=b, voxel_cm=v) for v in vs]
        ch = [100 * mean(rows, "chamfer", source="gt", backend=b, voxel_cm=v) for v in vs]
        tt = [mean(seq, "time_total_s", source="gt", backend=b, voxel_cm=v) for v in vs]
        for ax, y in zip(axes, (f2, ch, tt)):
            ax.plot(vs, y, color=COLOR[b], marker=MARKER[b], lw=2, ms=8, mec="#fcfcfb", mew=1.5, label=BLABEL[b])
    for ax, (t, yl) in zip(axes, (("F-score at 2 cm (higher is better)", "F-score"),
                                  ("Chamfer distance (lower is better)", "Chamfer [cm]"),
                                  ("Fusion time incl. extraction (one job at a time)", "Time per fusion [s], log"))):
        ax.set_title(t, loc="left", fontsize=10.5, color="#1f1f1d")
        ax.set_xlabel("Voxel size [cm]")
        ax.set_ylabel(yl)
        ax.set_xticks([1, 2, 4])
        ax.grid(True, color="#e8e7e2", lw=0.8)
        ax.set_axisbelow(True)
    axes[2].set_yscale("log")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.04))
    fig.text(0.5, 0.005, "Input: ground-truth depth of the training frames. Quality: mean over scenes; time: "
             "timing scene only.", ha="center", fontsize=8, color="#5f5e5a")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(out / "backends.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--out", type=Path, default=EVAL_DIR / "reports/fusion")
    a = p.parse_args()
    cfg = load_config(a.config)
    root = a.results_root or cfg["paths"]["results_root"]
    scenes = sorted(d.name for d in root.iterdir() if (d / "fusion").is_dir())
    a.out.mkdir(parents=True, exist_ok=True)
    rows = collect(root, scenes)
    with open(a.out / "fusion_per_mesh.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # timing scenes: every fusion of the scene ran alone (a few re-runs elsewhere do not make a scene comparable)
    tsc = {s for s in scenes if all(r["concurrent_jobs"] == 1 for r in rows if r["scene"] == s)}
    seq = [r for r in rows if r["scene"] in tsc]
    timing_scenes = sorted({r["scene"] for r in seq})
    md = [f"Scenes ({len(scenes)}): {', '.join(scenes)}. Timing/memory from fusions that ran alone: "
          f"{', '.join(timing_scenes) or '-'}.\n"]

    # Table 1: backends on ground-truth depth
    body = []
    for v in sorted({r["voxel_cm"] for r in rows if r["source"] == "gt"}):
        for b in BACKENDS:
            sel = dict(source="gt", backend=b, voxel_cm=v)
            if np.isnan(mean(rows, "fscore_5cm", **sel)):
                continue
            body.append([f"{BLABEL[b]}, {v} cm", (100 * mean(rows, "accuracy", **sel), ".2f"),
                         (100 * mean(rows, "completeness", **sel), ".2f"), (100 * mean(rows, "chamfer", **sel), ".2f"),
                         (mean(rows, "fscore_2cm", **sel), ".3f"), (mean(rows, "fscore_5cm", **sel), ".3f"),
                         (mean(rows, "normal_consistency", **sel), ".3f"), (mean(rows, "n_triangles", **sel) / 1e6, ".2f"),
                         (mean(seq, "ms_per_frame", **sel), ".1f"), (mean(seq, "time_extract_s", **sel), ".2f"),
                         (mean(seq, "time_total_s", **sel), ".1f"), (mean(seq, "peak_ram_gb", **sel), ".2f"),
                         (mean(seq, "peak_gpu_gb", **sel), ".2f")])
    md.append("**Table 1: TSDF backends on ground-truth depth** (quality: mean over scenes; time/memory: timing "
              "scene)\n\n" + md_table(
                  ["Backend, voxel", "Acc. [cm] ↓", "Comp. [cm] ↓", "Chamfer [cm] ↓", "F@2cm ↑", "F@5cm ↑", "NC ↑",
                   "Triangles [M]", "Integrate [ms/frame] ↓", "Extract [s] ↓", "Total [s] ↓", "Peak RAM [GB] ↓",
                   "Peak GPU [GB]"], body))

    # Tables 2/3: depth sources x backends at 2 cm (and 4 cm)
    for v in (2, 4):
        for key, title, fmt, scale, mode in (("fscore_5cm", "F-score at 5 cm ↑", ".3f", 1, "max"),
                                             ("fscore_2cm", "F-score at 2 cm ↑", ".3f", 1, "max"),
                                             ("chamfer", "Chamfer distance [cm] ↓", ".2f", 100, "min")):
            if v == 4 and key == "fscore_2cm":
                continue
            body = [[SLABEL[s]] + [(scale * mean(rows, key, source=s, backend=b, voxel_cm=v), fmt) for b in BACKENDS]
                    + [(scale * np.nanmean([mean(rows, key, source=s, backend=b, voxel_cm=v) for b in BACKENDS]), fmt)]
                    for s in SOURCES if not np.isnan(mean(rows, key, source=s, voxel_cm=v))]
            md.append(f"**{title} per depth source and backend, {v} cm voxels** (mean over scenes; best source per "
                      f"column in bold)\n\n" + md_table(["Depth source"] + [BLABEL[b] for b in BACKENDS] + ["Mean"],
                                                         body, {i: mode for i in range(1, 6)}))

    # Table 4: GOF native mesh vs. GOF depth fused
    nat = []
    for s in scenes:
        mj = root / s / "gof/native_mesh.metrics.json"
        if mj.exists():
            nat.append(json.loads(mj.read_text()))
    if nat:
        body = [["GOF native (marching tetrahedra)"] + [(np.mean([n[k] for n in nat]) * (100 if k in ("accuracy", "completeness", "chamfer") else 1), f)
                                                       for k, f in (("accuracy", ".2f"), ("completeness", ".2f"), ("chamfer", ".2f"),
                                                                    ("fscore_2cm", ".3f"), ("fscore_5cm", ".3f"), ("normal_consistency", ".3f"))]]
        for b in BACKENDS:
            sel = dict(source="gof", backend=b, voxel_cm=2)
            body.append([f"GOF depth + {BLABEL[b]}, 2 cm"] + [
                (mean(rows, k, **sel) * (100 if k in ("accuracy", "completeness", "chamfer") else 1), f)
                for k, f in (("accuracy", ".2f"), ("completeness", ".2f"), ("chamfer", ".2f"), ("fscore_2cm", ".3f"),
                             ("fscore_5cm", ".3f"), ("normal_consistency", ".3f"))])
        md.append("**Table 4: GOF native mesh vs. TSDF fusion of GOF's rendered depth**\n\n" + md_table(
            ["Mesh", "Acc. [cm] ↓", "Comp. [cm] ↓", "Chamfer [cm] ↓", "F@2cm ↑", "F@5cm ↑", "NC ↑"], body,
            {1: "min", 2: "min", 3: "min", 4: "max", 5: "max", 6: "max"}))

    # Table 5: DA3 vs ground-truth depth (+ rendered splatting depth on the test views)
    da3 = [json.loads((root / s / "da3/metrics_da3.json").read_text()) for s in scenes
           if (root / s / "da3/metrics_da3.json").exists()]
    if da3:
        body = []
        for subset in ("all", "test"):
            for v in ("raw", "median", "lsq", "conf"):
                g = lambda k: float(np.mean([d[subset][v][k] for d in da3]))  # noqa: E731
                body.append([f"DA3 {v} ({subset} frames)", (g("abs_rel"), ".3f"), (g("rmse"), ".3f"), (g("rmse_log"), ".3f"),
                             (g("delta1"), ".3f"), (g("delta2"), ".3f"), (g("coverage"), ".3f")])
        for m in SOURCES[3:]:
            ds = [json.loads((root / s / m / "metrics_depth.json").read_text())["mean"] for s in scenes
                  if (root / s / m / "metrics_depth.json").exists()]
            if ds:
                body.append([f"{SLABEL[m]} rendered (test frames)", (np.mean([d["abs_rel"] for d in ds]), ".3f"),
                             (np.mean([d["rmse"] for d in ds]), ".3f"), (np.nan, ".3f"),
                             (np.mean([d["delta1"] for d in ds]), ".3f"), (np.nan, ".3f"),
                             (np.mean([d["coverage"] for d in ds]), ".3f")])
        md.append("**Table 5: depth maps vs. laser-scan ground truth** (DA3: raw metric output, per-frame median "
                  "scale, per-frame least-squares scale + shift, confidence ≥ 6)\n\n" + md_table(
                      ["Depth", "AbsRel ↓", "RMSE [m] ↓", "RMSE log ↓", "δ<1.25 ↑", "δ<1.25² ↑", "Coverage ↑"], body))
    (a.out / "tables.md").write_text("\n".join(md))
    chart(rows, a.out)
    print((a.out / "tables.md").read_text())


if __name__ == "__main__":
    main()
