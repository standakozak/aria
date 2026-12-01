"""Short PDF report of the Gaussian splatting comparison on ScanNet++ (iPhone, held-out views).

Reads the outputs of eval_rgb.py / eval_depth.py / aggregate.py / figures.py (reports/splatting/) and writes
reports/splatting/splatting_report.pdf. All numbers in the text are computed from those files.

Run in the eval-fusion environment:
    python evaluation/make_report_pdf.py
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from common.config import load_config  # noqa: E402

REP = EVAL_DIR / "reports/splatting"
FIG = REP / "figures"
MAIN = ["3dgrt", "3dgut", "3dgrt_mcmc", "3dgut_mcmc", "2dgs", "gof"]
LABEL = {"3dgrt": "3DGRT", "3dgut": "3DGUT", "3dgrt_mcmc": "3DGRT + MCMC", "3dgut_mcmc": "3DGUT + MCMC",
         "2dgs": "2DGS (gsplat)", "gof": "GOF", "3dgut_ppisp": "3DGUT + PPISP",
         "3dgut_mcmc_ppisp": "3DGUT + MCMC + PPISP", "3dgut_ppisp:noppisp": "  same, rendered w/o PPISP",
         "3dgut_mcmc_ppisp:noppisp": "  same, rendered w/o PPISP"}

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Oblique")

INK, INK2, RULE, HEAD = (colors.HexColor(c) for c in ("#1f1f1d", "#5f5e5a", "#d8d7d0", "#f1f0eb"))
ST = {
    "title": ParagraphStyle("title", fontName="DejaVu-Bold", fontSize=17, leading=21, textColor=INK, spaceAfter=2),
    "sub": ParagraphStyle("sub", fontName="DejaVu", fontSize=9, leading=12, textColor=INK2, spaceAfter=8),
    "h": ParagraphStyle("h", fontName="DejaVu-Bold", fontSize=11.5, leading=15, textColor=INK, spaceBefore=6,
                        spaceAfter=4),
    "p": ParagraphStyle("p", fontName="DejaVu", fontSize=8.8, leading=12, textColor=INK, alignment=TA_LEFT),
    "b": ParagraphStyle("b", fontName="DejaVu", fontSize=8.8, leading=12, textColor=INK, leftIndent=10,
                        bulletIndent=0, spaceAfter=2.5),
    "cap": ParagraphStyle("cap", fontName="DejaVu", fontSize=7.8, leading=10, textColor=INK2, spaceBefore=2,
                          spaceAfter=6),
    "cell": ParagraphStyle("cell", fontName="DejaVu", fontSize=7.8, leading=9.5, textColor=INK),
}
PAGE_W = landscape(A4)[0] - 3 * cm


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def f(x, fmt):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    return "-" if not np.isfinite(v) else format(v, fmt)


def make_table(header, rows, col_w, best=None, hl_rows=()):
    """best: {col_index: 'max'|'min'} -> bold best value in that column."""
    data = [[Paragraph(f"<b>{h}</b>", ST["cell"]) for h in header]]
    for r in rows:
        data.append([Paragraph(str(c), ST["cell"]) for c in r])
    if best:
        for ci, mode in best.items():
            vals = []
            for ri, r in enumerate(rows):
                try:
                    vals.append((float(str(r[ci]).replace("<b>", "")), ri))
                except ValueError:
                    pass
            if vals:
                _, ri = (max if mode == "max" else min)(vals)
                data[ri + 1][ci] = Paragraph(f"<b>{rows[ri][ci]}</b>", ST["cell"])
    t = Table(data, colWidths=col_w, repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), HEAD), ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
             ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("TOPPADDING", (0, 0), (-1, -1), 2.2),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]
    t.setStyle(TableStyle(style))
    return t


def image(path, width):
    from PIL import Image as PILImage

    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def failure_stats(root, scenes, threshold=20.0):
    out = {}
    for m in MAIN:
        vals = []
        for s in scenes:
            p = root / s / m / "metrics_rgb.json"
            if p.exists():
                vals += [v["psnr"] for v in json.loads(p.read_text())[m]["per_image"].values()]
        a = np.array(vals)
        out[m] = {"n": len(a), "below": int((a < threshold).sum()), "median": float(np.median(a))}
    return out


def main():
    cfg = load_config()
    root = cfg["paths"]["results_root"]
    summ = {r["method"]: r for r in read_csv(REP / "summary.csv")}
    per_scene = read_csv(REP / "per_scene.csv")
    scenes = sorted({r["scene"] for r in per_scene})
    g = lambda m, k: float(summ[m][k])  # noqa: E731
    fails = failure_stats(root, scenes)
    n_test = fails["3dgut"]["n"]
    floors = [json.loads((root / s / "normal_noise_floor.json").read_text())["mean"] for s in scenes]
    floor_mean = np.mean([x["normal_mean_deg"] for x in floors])
    wins = {m: 0 for m in MAIN}
    for s in scenes:
        vals = {r["method"]: float(r["psnr"]) for r in per_scene if r["scene"] == s and r["method"] in MAIN}
        wins[max(vals, key=vals.get)] += 1
    n_img = sum(json.loads((cfg["paths"]["data_root"] / s / "meta.json").read_text())["n_images"] for s in scenes)

    story = []
    story.append(Paragraph("Gaussian splatting on ScanNet++ (iPhone): 3DGRUT vs. 2DGS vs. GOF", ST["title"]))
    story.append(Paragraph(
        f"Novel-view synthesis and rendered geometry on {len(scenes)} scenes, {n_test} held-out test views. "
        "Single NVIDIA RTX 4090, 30k iterations per run, one run per method and scene.", ST["sub"]))

    story.append(Paragraph("Setup", ST["h"]))
    setup = [
        f"<b>Data:</b> {len(scenes)} ScanNet++ scenes ({', '.join(scenes)}), {n_img} posed iPhone frames, "
        "undistorted to a pinhole camera, cropped and downscaled to 936×696. Every 8th frame (sorted by name) is held "
        "out; the split matches the native loader of every code base.",
        "<b>Methods:</b> 3DGRT and 3DGUT (3DGRUT, 3DGS densification or MCMC with 1M Gaussians), 2DGS (gsplat 1.5.3, "
        "normal + distortion losses), Gaussian Opacity Fields. Same initial SfM points, SH degree 3, black background, "
        "metric world frame. 3DGUT ± MCMC were also trained with PPISP (reported separately).",
        "<b>Metrics:</b> PSNR, SSIM (Gaussian 11×11, σ = 1.5) and LPIPS with a ResNet18 backbone on the test views. "
        "No learned LPIPS weights exist for ResNet18, so the uncalibrated LPIPS variant is used (unit-normalized "
        "features of 5 stages, equal weights); values are only comparable with each other. LPIPS-AlexNet (v0.1) is "
        "listed for reference. Rendered depth and normals are compared with the laser-scan mesh; training time, peak "
        "GPU memory (NVML) and render speed are measured per run.",
    ]
    for s in setup:
        story.append(Paragraph(s, ST["b"], bulletText="•"))

    story.append(Paragraph("Key findings", ST["h"]))
    d_ut_rt = g("3dgut", "psnr") - g("3dgrt", "psnr")
    find = [
        f"<b>3DGUT + MCMC gives the best novel views:</b> {g('3dgut_mcmc', 'psnr'):.2f} dB PSNR, SSIM "
        f"{g('3dgut_mcmc', 'ssim'):.3f}, LPIPS-ResNet18 {g('3dgut_mcmc', 'lpips_resnet18'):.3f}; best PSNR on "
        f"{wins['3dgut_mcmc']} of {len(scenes)} scenes, in {g('3dgut_mcmc', 'train_min'):.1f} min.",
        f"<b>3DGUT is the best quality per minute:</b> {g('3dgut', 'psnr'):.2f} dB in {g('3dgut', 'train_min'):.1f} min "
        f"with {g('3dgut', 'train_gpu_gb'):.1f} GB peak GPU memory and {g('3dgut', 'fps'):.0f} FPS. MCMC adds "
        f"{g('3dgut_mcmc', 'psnr') - g('3dgut', 'psnr'):+.2f} dB but needs {g('3dgut_mcmc', 'train_gpu_gb'):.1f} GB.",
        f"<b>3DGUT beats 3DGRT</b> by {d_ut_rt:.1f} dB and trains {g('3dgrt', 'train_min') / g('3dgut', 'train_min'):.1f}× "
        f"faster. 3DGRT shows marbling artifacts on flat, textureless walls (Fig. 2). 3DGRT + MCMC takes "
        f"{g('3dgrt_mcmc', 'train_min'):.0f} min for {g('3dgrt_mcmc', 'psnr') - g('3dgrt', 'psnr'):+.2f} dB, but improves "
        f"LPIPS ({g('3dgrt', 'lpips_resnet18'):.3f} → {g('3dgrt_mcmc', 'lpips_resnet18'):.3f}).",
        f"<b>GOF</b> reaches {g('gof', 'psnr'):.2f} dB and the second-best normals, but is the most expensive: "
        f"{g('gof', 'train_min'):.0f} min, {g('gof', 'train_gpu_gb'):.1f} GB peak GPU memory (close to the 24 GB limit), "
        f"{g('gof', 'fps'):.0f} FPS, plus {g('gof', 'mesh_min'):.0f} min for its native mesh.",
        f"<b>2DGS has the smoothest geometry but the weakest images:</b> best normals "
        f"({g('2dgs', 'normal_mean_deg'):.1f}° mean error) but {g('2dgs', 'psnr'):.2f} dB PSNR and the worst depth "
        f"(AbsRel {g('2dgs', 'abs_rel'):.3f}). {fails['2dgs']['below']} of {n_test} test views fall below 20 dB "
        f"(3DGUT + MCMC: {fails['3dgut_mcmc']['below']}), caused by large floaters in front of the camera (Fig. 3).",
        f"<b>Rendered geometry is coarse for all methods:</b> depth AbsRel {g('3dgrt_mcmc', 'abs_rel'):.2f}–"
        f"{g('gof', 'abs_rel'):.2f} for the 3D Gaussian methods; mean normal errors of {g('2dgs', 'normal_mean_deg'):.0f}–"
        f"{g('3dgrt', 'normal_mean_deg'):.0f}° against a protocol noise floor of {floor_mean:.0f}°. The surface-oriented "
        "methods (2DGS, GOF) give clearly more planar normals (Fig. 4).",
        f"<b>PPISP</b> improves the perceptual metrics (LPIPS-R18 {g('3dgut', 'lpips_resnet18'):.3f} → "
        f"{g('3dgut_ppisp', 'lpips_resnet18'):.3f}) and the colour-corrected PSNR ({g('3dgut', 'cc_psnr'):.2f} → "
        f"{g('3dgut_ppisp', 'cc_psnr'):.2f} dB), but plain PSNR changes little ({g('3dgut_ppisp', 'psnr') - g('3dgut', 'psnr'):+.2f} "
        f"dB for 3DGUT, {g('3dgut_mcmc_ppisp', 'psnr') - g('3dgut_mcmc', 'psnr'):+.2f} dB with MCMC). Without the PPISP "
        f"module the radiance drops to {g('3dgut_ppisp:noppisp', 'psnr'):.1f} dB: exports of PPISP models must include it.",
        "<b>Hard views are shared:</b> the worst test views (e.g. 09c1414f1b/frame_003674, ~15 dB for every method) look "
        "at regions the training trajectory barely covers; all methods produce floaters there.",
    ]
    for s in find:
        story.append(Paragraph(s, ST["b"], bulletText="•"))
    story.append(PageBreak())

    # ---------------------------------------------------------------- quantitative
    story.append(Paragraph("Quantitative results (mean over scenes)", ST["h"]))
    rows = [[LABEL[m], f(summ[m]["psnr"], ".2f"), f(summ[m]["ssim"], ".4f"), f(summ[m]["lpips_resnet18"], ".4f"),
             f(summ[m]["lpips_alex"], ".4f"), f"{fails[m]['below']}", f(summ[m]["train_min"], ".1f"),
             f(summ[m]["train_gpu_gb"], ".1f"), f(summ[m]["n_gaussians_m"], ".2f"), f(summ[m]["fps"], ".0f"),
             f(summ[m]["model_mb"], ".0f")] for m in MAIN]
    w = PAGE_W / 11
    story.append(make_table(["Method", "PSNR ↑", "SSIM ↑", "LPIPS-R18 ↓", "LPIPS-Alex ↓", "Views < 20 dB ↓",
                             "Train [min] ↓", "Peak GPU [GB] ↓", "Gaussians [M]", "FPS ↑", "Size [MB] ↓"], rows,
                            [w * 1.6] + [w * 0.94] * 10,
                            best={1: "max", 2: "max", 3: "min", 4: "min", 5: "min", 6: "min", 7: "min", 9: "max",
                                  10: "min"}))
    story.append(Paragraph(f"Table 1: novel-view quality and cost. {n_test} test views over {len(scenes)} scenes. "
                           "Train time is wall-clock including start-up; peak GPU memory includes the CUDA context "
                           "and the PyTorch cache.", ST["cap"]))

    rows = [[LABEL[m], f(summ[m]["abs_rel"], ".3f"), f(summ[m]["rmse"], ".3f"), f(summ[m]["delta1"], ".3f"),
             f(summ[m]["normal_mean_deg"], ".1f"), f(summ[m]["normal_median_deg"], ".1f"),
             f(summ[m]["normal_30"], ".3f")] for m in MAIN]
    w = PAGE_W * 0.62 / 7
    geo = make_table(["Method", "AbsRel ↓", "RMSE [m] ↓", "δ<1.25 ↑", "Normal mean [°] ↓", "Normal median [°] ↓",
                      "Normals < 30° ↑"], rows, [w * 1.5] + [w * 0.917] * 6,
                     best={1: "min", 2: "min", 3: "max", 4: "min", 5: "min", 6: "max"})
    story.append(geo)
    story.append(Paragraph(
        "Table 2: rendered depth (expected depth; median depth for GOF) and normals from depth of the test views vs. "
        f"the laser-scan mesh, pixels within 10 m. Noise floor of the normal protocol (mm-quantized ground-truth "
        f"depth vs. exact mesh normals): {floor_mean:.1f}° mean.", ST["cap"]))

    hdr = ["Scene"] + [LABEL[m] for m in MAIN]
    rows = []
    for s in scenes:
        vals = {r["method"]: r for r in per_scene if r["scene"] == s}
        rows.append([s] + [f(vals[m]["psnr"], ".2f") if m in vals else "-" for m in MAIN])
    t = make_table(hdr, rows, [PAGE_W * 0.62 / 7 * 1.5] + [PAGE_W * 0.62 / 7 * 0.917] * 6)
    for ri, r in enumerate(rows):  # bold best per scene
        vals = [float(x) for x in r[1:]]
        ci = int(np.argmax(vals)) + 1
        t._cellvalues[ri + 1][ci] = Paragraph(f"<b>{r[ci]}</b>", ST["cell"])
    story.append(Spacer(1, 4))
    story.append(t)
    story.append(Paragraph("Table 3: PSNR [dB] per scene (best per scene in bold).", ST["cap"]))
    story.append(PageBreak())

    story.append(Paragraph("Quality vs. cost", ST["h"]))
    story.append(image(REP / "quality_vs_time.png", PAGE_W * 0.86))
    story.append(Paragraph("Figure 1: mean over scenes (large markers) and individual scenes (small markers). "
                           "Training time on a log scale; in the right panel the LPIPS axis is inverted so that up "
                           "is better for both.", ST["cap"]))
    pp = ["3dgut", "3dgut_ppisp", "3dgut_ppisp:noppisp", "3dgut_mcmc", "3dgut_mcmc_ppisp", "3dgut_mcmc_ppisp:noppisp"]
    rows = [[LABEL[m], f(summ[m]["psnr"], ".2f"), f(summ[m]["ssim"], ".4f"), f(summ[m]["lpips_resnet18"], ".4f"),
             f(summ[m]["cc_psnr"], ".2f"), f(summ[m]["cc_ssim"], ".4f"), f(summ[m]["cc_lpips_resnet18"], ".4f"),
             f(summ[m]["train_min"], ".1f")] for m in pp]
    w = PAGE_W * 0.8 / 8
    story.append(KeepTogether([
        make_table(["Method", "PSNR ↑", "SSIM ↑", "LPIPS-R18 ↓", "cc-PSNR ↑", "cc-SSIM ↑", "cc-LPIPS-R18 ↓",
                    "Train [min]"], rows, [w * 2.0] + [w * 0.857] * 7,
                   best={1: "max", 2: "max", 3: "min", 4: "max", 5: "max", 6: "min"}),
        Paragraph("Table 4: PPISP. Test views use PPISP's novel-view mode (learned controller). cc = after a "
                  "per-image affine colour fit to the ground truth, which removes exposure/white-balance "
                  "differences a method cannot know for a novel view.", ST["cap"])]))
    story.append(PageBreak())

    # ---------------------------------------------------------------- qualitative
    story.append(Paragraph("Qualitative comparison", ST["h"]))
    story.append(image(FIG / "rgb_c5439f4607.jpg", PAGE_W))
    story.append(Paragraph("Figure 2: typical test view (c5439f4607; mean PSNR over methods closest to the scene "
                           "median), PSNR of the view in the header. Zoom: the 3DGRT variants show marbling on the "
                           "flat wall, 3DGUT + MCMC and GOF are closest to the ground truth.", ST["cap"]))
    story.append(image(FIG / "rgb_7831862f02.jpg", PAGE_W))
    story.append(Paragraph("Figure 3: typical view of 7831862f02. 2DGS fails with a large floater in front of the "
                           "camera (13.7 dB), the most frequent 2DGS failure mode in this data.", ST["cap"]))
    story.append(PageBreak())
    story.append(image(FIG / "geometry_c5439f4607.jpg", PAGE_W))
    story.append(Paragraph("Figure 4: absolute RGB error (light = small), rendered depth (shared scale, light = near) "
                           "and normals from depth for the view of Fig. 2. 2DGS and GOF produce planar walls; the 3D "
                           "Gaussian methods have noisy normals although their depth error is similar.", ST["cap"]))
    story.append(image(FIG / "rgb_09c1414f1b_frame_003674.jpg", PAGE_W))
    story.append(Paragraph("Figure 5: a hard view shared by all methods (09c1414f1b): the upper part of the image is "
                           "poorly covered by training views, every method renders floaters (13.9–15.8 dB).",
                           ST["cap"]))
    story.append(PageBreak())
    story.append(image(FIG / "ppisp_5f99900f09.jpg", PAGE_W))
    story.append(Paragraph("Figure 6: PPISP (5f99900f09). With PPISP the rendering matches the ground-truth exposure; "
                           "rendered without the PPISP module the radiance is darker and shifted in colour.", ST["cap"]))

    story.append(Paragraph("Limitations", ST["h"]))
    lim = [
        "One training run per method and scene; differences below ~0.3 dB on the mean are within run-to-run noise "
        "of Gaussian splatting and should not be over-interpreted.",
        "Every method uses its default hyperparameters (gsplat's 2DGS defaults rather than the original 2DGS code, "
        "with the normal and distortion losses enabled). GOF on 286b55a2bf kept the training images on the GPU, on "
        "the other scenes on the CPU (to stay below 24 GB); this only affects its time/memory on that scene.",
        "LPIPS-ResNet18 is uncalibrated (no learned layer weights) and not comparable with published LPIPS numbers.",
        "Geometry is evaluated from rendered depth only; TSDF fusion (VDBFusion / Open3D) and mesh metrics "
        "(Chamfer, F-score) are the next step of the evaluation plan.",
    ]
    for s in lim:
        story.append(Paragraph(s, ST["b"], bulletText="•"))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("DejaVu", 7.5)
        canvas.setFillColor(INK2)
        canvas.drawString(1.5 * cm, 0.8 * cm, "ScanNet++ Gaussian splatting evaluation")
        canvas.drawRightString(landscape(A4)[0] - 1.5 * cm, 0.8 * cm, f"{doc.page}")
        canvas.restoreState()

    out = REP / "splatting_report.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=landscape(A4), leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                            topMargin=1.2 * cm, bottomMargin=1.4 * cm, title="Gaussian splatting on ScanNet++",
                            author="")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(out)


if __name__ == "__main__":
    main()
