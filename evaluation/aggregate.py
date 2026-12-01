"""Aggregate the per-scene metrics of all method runs into tables (Markdown + CSV) and charts.

Reads results/<scene>/<method>/{metrics_rgb.json, metrics_depth.json, meta.json} and writes to --out
(default evaluation/reports/splatting):
    tables.md              all tables (Markdown), used by the report
    per_scene.csv          one row per scene x method (variant) with every metric
    summary.csv            mean over scenes per method (variant)
    quality_vs_time.png    PSNR / LPIPS-ResNet18 vs. training time (mean over scenes)
    quality_vs_memory.png  PSNR vs. peak GPU memory during training
Scene means are averaged with equal weight per scene.

Run in the eval-fusion environment:
    python evaluation/aggregate.py [--scenes ...]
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

MAIN = ["3dgrt", "3dgut", "3dgrt_mcmc", "3dgut_mcmc", "2dgs", "gof"]
PPISP = ["3dgut", "3dgut_ppisp", "3dgut_ppisp:noppisp", "3dgut_mcmc", "3dgut_mcmc_ppisp", "3dgut_mcmc_ppisp:noppisp"]
LABEL = {"3dgrt": "3DGRT", "3dgut": "3DGUT", "3dgrt_mcmc": "3DGRT + MCMC", "3dgut_mcmc": "3DGUT + MCMC",
         "2dgs": "2DGS (gsplat)", "gof": "GOF", "3dgut_ppisp": "3DGUT + PPISP",
         "3dgut_mcmc_ppisp": "3DGUT + MCMC + PPISP", "3dgut_ppisp:noppisp": "3DGUT + PPISP, rendered w/o PPISP",
         "3dgut_mcmc_ppisp:noppisp": "3DGUT + MCMC + PPISP, rendered w/o PPISP"}
# fixed categorical slot per method (validated default palette of the dataviz skill), never re-assigned
COLOR = {"3dgrt": "#2a78d6", "3dgut": "#eb6834", "3dgrt_mcmc": "#1baf7a", "3dgut_mcmc": "#eda100",
         "2dgs": "#e87ba4", "gof": "#008300", "3dgut_ppisp": "#6250d6", "3dgut_mcmc_ppisp": "#e34948"}
MARKER = {"3dgrt": "o", "3dgut": "s", "3dgrt_mcmc": "D", "3dgut_mcmc": "^", "2dgs": "v", "gof": "P",
          "3dgut_ppisp": "X", "3dgut_mcmc_ppisp": "*"}
# label offsets (points) for the methods whose means are close to each other in the charts
LABEL_OFFSET = {("psnr", "3dgut"): (0, -20, "center"), ("psnr", "3dgut_ppisp"): (0, 16, "center"),
                ("psnr", "3dgut_mcmc"): (10, 18, "left"), ("psnr", "3dgut_mcmc_ppisp"): (12, -18, "left"),
                ("psnr", "gof"): (10, 10, "left"), ("psnr", "3dgrt_mcmc"): (10, -14, "left"),
                ("lpips_resnet18", "3dgut"): (0, -20, "center"), ("lpips_resnet18", "3dgut_ppisp"): (0, 14, "center"),
                ("lpips_resnet18", "3dgut_mcmc"): (12, 20, "left"),
                ("lpips_resnet18", "3dgut_mcmc_ppisp"): (14, -20, "left"),
                ("lpips_resnet18", "gof"): (10, 12, "left"), ("lpips_resnet18", "3dgrt_mcmc"): (10, -14, "left")}
RGB_KEYS = ["psnr", "ssim", "lpips_resnet18", "lpips_alex", "cc_psnr", "cc_ssim", "cc_lpips_resnet18", "cc_lpips_alex"]
DEPTH_KEYS = ["abs_rel", "rmse", "delta1", "coverage", "normal_mean_deg", "normal_median_deg", "normal_11.25",
              "normal_30"]
HIGHER = {"psnr", "ssim", "cc_psnr", "cc_ssim", "delta1", "coverage", "normal_11.25", "normal_30", "fps"}


def collect(root, scenes):
    rows = []
    for scene in scenes:
        for mdir in sorted(d for d in (root / scene).iterdir() if d.is_dir()):
            rgb = json.loads((mdir / "metrics_rgb.json").read_text()) if (mdir / "metrics_rgb.json").exists() else {}
            dep = json.loads((mdir / "metrics_depth.json").read_text()) if (mdir / "metrics_depth.json").exists() else {}
            meta = json.loads((mdir / "meta.json").read_text()) if (mdir / "meta.json").exists() else {}
            st, ex = meta.get("stages", {}), meta.get("export", {})
            for variant, r in rgb.items():
                row = {"scene": scene, "method": variant}
                row.update({k: r["mean"].get(k) for k in RGB_KEYS})
                row.update({k: dep.get("mean", {}).get(k) for k in DEPTH_KEYS})
                row.update({
                    "train_min": st.get("train", {}).get("time_s", np.nan) / 60,
                    "train_gpu_gb": st.get("train", {}).get("peak_gpu_mem_gb"),
                    "train_ram_gb": st.get("train", {}).get("peak_ram_gb"),
                    "mesh_min": st.get("mesh", {}).get("time_s", np.nan) / 60 if "mesh" in st else None,
                    "mesh_gpu_gb": st.get("mesh", {}).get("peak_gpu_mem_gb"),
                    "n_gaussians_m": ex.get("n_gaussians", np.nan) / 1e6,
                    "fps": ex.get("render_fps"), "model_mb": meta.get("model_size_mb"),
                    "n_test": r["n_images"]})
                rows.append(row)
    return rows


def mean_by_method(rows, keys):
    out = {}
    for m in sorted({r["method"] for r in rows}):
        sel = [r for r in rows if r["method"] == m]
        out[m] = {k: float(np.nanmean([np.nan if r.get(k) is None else r[k] for r in sel])) for k in keys}
        out[m]["n_scenes"] = len(sel)
    return out


def table(summary, methods, cols, fmt, title=None):
    """Markdown table; best value per column bold, second best underlined (for columns in fmt)."""
    lines = [f"**{title}**", ""] if title else []
    lines.append("| Method | " + " | ".join(c[1] for c in cols) + " |")
    lines.append("|---|" + "---:|" * len(cols))
    ranks = {}
    for key, _ in cols:
        vals = [(summary[m][key], m) for m in methods if m in summary and np.isfinite(summary[m][key])]
        vals.sort(reverse=key in HIGHER)
        ranks[key] = {m: i for i, (_, m) in enumerate(vals)}
    for m in methods:
        if m not in summary:
            continue
        cells = []
        for key, _ in cols:
            v = summary[m][key]
            s = "-" if not np.isfinite(v) else format(v, fmt[key])
            if ranks[key].get(m) == 0 and len(ranks[key]) > 2:
                s = f"**{s}**"
            elif ranks[key].get(m) == 1 and len(ranks[key]) > 2:
                s = f"<u>{s}</u>"
            cells.append(s)
        lines.append(f"| {LABEL.get(m, m)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def per_scene_table(rows, methods, key, fmt, scenes):
    lines = ["| Scene | " + " | ".join(LABEL[m] for m in methods) + " |", "|---|" + "---:|" * len(methods)]
    wins = {m: 0 for m in methods}
    for s in scenes:
        vals = {r["method"]: r[key] for r in rows if r["scene"] == s and r["method"] in methods}
        best = (max if key in HIGHER else min)(vals, key=vals.get)
        wins[best] += 1
        lines.append(f"| {s} | " + " | ".join(
            (f"**{vals[m]:{fmt}}**" if m == best else f"{vals[m]:{fmt}}") if m in vals else "-" for m in methods) + " |")
    lines.append("| *best on # scenes* | " + " | ".join(str(wins[m]) for m in methods) + " |")
    return "\n".join(lines) + "\n"


def charts(summary, rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#3d3d3a",
                         "xtick.color": "#5f5e5a", "ytick.color": "#5f5e5a", "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    methods = MAIN + ["3dgut_ppisp", "3dgut_mcmc_ppisp"]

    def scatter(ax, xkey, ykey, xlabel, ylabel, logx=False):
        for m in methods:
            if m not in summary:
                continue
            # per-scene points (small, translucent) + mean (large)
            pts = [(r[xkey], r[ykey]) for r in rows if r["method"] == m]
            ax.scatter(*zip(*pts), s=14, color=COLOR[m], alpha=0.35, marker=MARKER[m], linewidths=0)
            x, y = summary[m][xkey], summary[m][ykey]
            ax.scatter([x], [y], s=90, color=COLOR[m], marker=MARKER[m], edgecolors="#fcfcfb", linewidths=2,
                       zorder=3, label=LABEL[m])
            dx, dy, ha = LABEL_OFFSET.get((ykey, m), (8, 4, "left"))
            ax.annotate(LABEL[m], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, ha=ha,
                        color="#3d3d3a", arrowprops=dict(arrowstyle="-", color="#b5b4ae", lw=0.6)
                        if abs(dx) + abs(dy) > 20 else None)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if logx:
            ax.set_xscale("log")
            xs = [r[xkey] for r in rows if r["method"] in methods]
            ax.set_xlim(min(xs) / 1.25, max(xs) * 1.15)
        ax.grid(True, color="#e8e7e2", linewidth=0.8)
        ax.set_axisbelow(True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    scatter(axes[0], "train_min", "psnr", "Training time [min] (log scale)", "PSNR [dB] (higher is better)", True)
    scatter(axes[1], "train_min", "lpips_resnet18", "Training time [min] (log scale)",
            "LPIPS-ResNet18 (lower is better)", True)
    axes[1].invert_yaxis()
    axes[0].set_title("Image quality vs. training time", loc="left", fontsize=11, color="#1f1f1d")
    axes[1].set_title("Perceptual error vs. training time (axis inverted: up = better)", loc="left", fontsize=11,
                      color="#1f1f1d")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=8, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.035))
    fig.text(0.5, 0.005, "Large marker: mean over scenes; small markers: individual scenes.", fontsize=8,
             color="#5f5e5a", ha="center")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out / "quality_vs_time.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    scatter(ax, "train_gpu_gb", "psnr", "Peak GPU memory during training [GB]", "PSNR [dB] (higher is better)")
    ax.set_title("Image quality vs. training memory", loc="left", fontsize=11, color="#1f1f1d")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "quality_vs_memory.png", dpi=150)
    plt.close(fig)


def write_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--scenes", nargs="*")
    p.add_argument("--out", type=Path, default=EVAL_DIR / "reports/splatting")
    a = p.parse_args()
    cfg = load_config(a.config)
    root = a.results_root or cfg["paths"]["results_root"]
    scenes = a.scenes or sorted(d.name for d in root.iterdir() if d.is_dir())
    a.out.mkdir(parents=True, exist_ok=True)

    rows = collect(root, scenes)
    keys = RGB_KEYS + DEPTH_KEYS + ["train_min", "train_gpu_gb", "train_ram_gb", "mesh_min", "mesh_gpu_gb",
                                    "n_gaussians_m", "fps", "model_mb"]
    summary = mean_by_method(rows, keys)
    write_csv(a.out / "per_scene.csv", rows)
    write_csv(a.out / "summary.csv", [{"method": m, **v} for m, v in summary.items()])

    F = {"psnr": ".2f", "ssim": ".4f", "lpips_resnet18": ".4f", "lpips_alex": ".4f", "cc_psnr": ".2f",
         "cc_ssim": ".4f", "cc_lpips_resnet18": ".4f", "cc_lpips_alex": ".4f", "abs_rel": ".3f", "rmse": ".3f",
         "delta1": ".3f", "coverage": ".3f", "normal_mean_deg": ".1f", "normal_median_deg": ".1f",
         "normal_11.25": ".3f", "normal_30": ".3f", "train_min": ".1f", "train_gpu_gb": ".1f", "train_ram_gb": ".1f",
         "mesh_min": ".1f", "mesh_gpu_gb": ".1f", "n_gaussians_m": ".2f", "fps": ".0f", "model_mb": ".0f"}
    md = [f"Scenes ({len(scenes)}): {', '.join(scenes)}\n"]
    md.append(table(summary, MAIN, [("psnr", "PSNR ↑"), ("ssim", "SSIM ↑"), ("lpips_resnet18", "LPIPS-ResNet18 ↓"),
                                    ("lpips_alex", "LPIPS-Alex ↓")], F, "Table 1: novel-view RGB quality"))
    md.append(table(summary, MAIN, [("train_min", "Train time [min] ↓"), ("train_gpu_gb", "Peak GPU [GB] ↓"),
                                    ("train_ram_gb", "Peak RAM [GB] ↓"), ("n_gaussians_m", "#Gaussians [M] ↓"),
                                    ("fps", "Render FPS ↑"), ("model_mb", "Model size [MB] ↓")], F,
                    "Table 2: training cost and model size"))
    md.append(table(summary, MAIN, [("abs_rel", "AbsRel ↓"), ("rmse", "RMSE [m] ↓"), ("delta1", "δ<1.25 ↑"),
                                    ("coverage", "Coverage ↑"), ("normal_mean_deg", "Normal err. mean [°] ↓"),
                                    ("normal_median_deg", "Normal err. median [°] ↓"),
                                    ("normal_30", "Normals < 30° ↑")], F,
                    "Table 3: rendered depth and normals of the test views vs. laser-scan ground truth"))
    floors = [json.loads((root / sc / "normal_noise_floor.json").read_text())["mean"] for sc in scenes
              if (root / sc / "normal_noise_floor.json").exists()]
    if floors:
        md.append(f"Noise floor of the normal protocol (normals from the mm-quantized ground-truth depth vs. exact mesh "
                  f"normals): mean {np.mean([f['normal_mean_deg'] for f in floors]):.1f}°, median "
                  f"{np.mean([f['normal_median_deg'] for f in floors]):.1f}°, "
                  f"{np.mean([f['normal_30'] for f in floors]):.3f} below 30°.\n")
    md.append("**Table 4: PSNR per scene** (best per scene in bold)\n\n" + per_scene_table(rows, MAIN, "psnr", ".2f", scenes))
    md.append("**Table 5: LPIPS-ResNet18 per scene** (best per scene in bold)\n\n"
              + per_scene_table(rows, MAIN, "lpips_resnet18", ".4f", scenes))
    md.append(table(summary, PPISP, [("psnr", "PSNR ↑"), ("ssim", "SSIM ↑"), ("lpips_resnet18", "LPIPS-R18 ↓"),
                                     ("cc_psnr", "cc-PSNR ↑"), ("cc_ssim", "cc-SSIM ↑"),
                                     ("cc_lpips_resnet18", "cc-LPIPS-R18 ↓"), ("train_min", "Train [min] ↓")], F,
                    "Table 6: PPISP (cc = after per-image affine colour correction)"))
    md.append(table(summary, MAIN, [("cc_psnr", "cc-PSNR ↑"), ("cc_ssim", "cc-SSIM ↑"),
                                    ("cc_lpips_resnet18", "cc-LPIPS-R18 ↓"), ("cc_lpips_alex", "cc-LPIPS-Alex ↓")], F,
                    "Table 7: main methods after per-image affine colour correction"))
    gof = summary.get("gof", {})
    md.append(f"GOF native mesh extraction: {gof.get('mesh_min', float('nan')):.1f} min and "
              f"{gof.get('mesh_gpu_gb', float('nan')):.1f} GB peak GPU memory on average.\n")
    (a.out / "tables.md").write_text("\n".join(md))
    charts(summary, rows, a.out)
    print((a.out / "tables.md").read_text())


if __name__ == "__main__":
    main()
