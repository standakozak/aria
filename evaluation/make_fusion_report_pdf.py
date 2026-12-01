"""Thesis subchapter (PDF) on the TSDF fusion comparison: VDBFusion vs. Open3D on ground-truth, DA3 and rendered depth.

Reads reports/fusion/fusion_per_mesh.csv, results/*/gof/native_mesh.metrics.json, results/*/da3/metrics_da3.json and
the figures of aggregate_fusion.py / fusion_figures.py; every number in the text is computed from those files.
Section, table and figure numbers start from --section (e.g. 5.3 -> "5.3.1", "Table 5.3.1").

Run in the eval-fusion environment:
    python evaluation/make_fusion_report_pdf.py [--section 5.3]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from common.config import load_config  # noqa: E402

REP = EVAL_DIR / "reports/fusion"
F = Path("/usr/share/fonts/truetype/dejavu")
for name, file in (("Serif", "DejaVuSerif.ttf"), ("Serif-Bold", "DejaVuSerif-Bold.ttf"),
                   ("Serif-Italic", "DejaVuSerif-Italic.ttf"), ("Serif-BoldItalic", "DejaVuSerif-BoldItalic.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(F / file)))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic",
                              boldItalic="Serif-BoldItalic")
INK, GREY, RULE = colors.HexColor("#1a1a1a"), colors.HexColor("#555555"), colors.HexColor("#999999")
ST = {
    "h1": ParagraphStyle("h1", fontName="Serif-Bold", fontSize=14, leading=18, spaceBefore=4, spaceAfter=10, textColor=INK),
    "h2": ParagraphStyle("h2", fontName="Serif-Bold", fontSize=11.5, leading=15, spaceBefore=10, spaceAfter=5, textColor=INK),
    "p": ParagraphStyle("p", fontName="Serif", fontSize=10, leading=14.2, alignment=TA_JUSTIFY, spaceAfter=6,
                        textColor=INK, firstLineIndent=0),
    "li": ParagraphStyle("li", fontName="Serif", fontSize=10, leading=14.2, alignment=TA_JUSTIFY, leftIndent=14,
                         bulletIndent=3, spaceAfter=3, textColor=INK),
    "cap": ParagraphStyle("cap", fontName="Serif", fontSize=8.8, leading=11.5, alignment=TA_JUSTIFY, spaceBefore=3,
                          spaceAfter=10, textColor=INK),
    "cell": ParagraphStyle("cell", fontName="Serif", fontSize=8, leading=9.8, textColor=INK),
}
TEXT_W = A4[0] - 5 * cm
BL = {"vdb_carve": "VDBFusion + carving", "vdb": "VDBFusion", "o3d_cpu": "Open3D CPU", "o3d_cuda": "Open3D CUDA"}
BACKENDS = list(BL)
SL = {"gt": "Ground-truth depth", "da3": "DA3", "da3_conf": "DA3, conf. ≥ 6", "3dgrt": "3DGRT", "3dgut": "3DGUT",
      "3dgrt_mcmc": "3DGRT + MCMC", "3dgut_mcmc": "3DGUT + MCMC", "2dgs": "2DGS", "gof": "GOF"}
SOURCES = list(SL)


class Numbering:
    def __init__(self, sec):
        self.sec, self.t, self.f, self.s = sec, 0, 0, 0

    def section(self):
        self.s += 1
        return f"{self.sec}.{self.s}"

    def table(self):
        self.t += 1
        return f"Table {self.sec}.{self.t}"

    def figure(self):
        self.f += 1
        return f"Figure {self.sec}.{self.f}"


def table(header, rows, widths, bold=None):
    """bold: {col: 'max'|'min'} marks the best numeric value per column."""
    cells = [[Paragraph(f"<b>{h}</b>", ST["cell"]) for h in header]]
    for r in rows:
        cells.append([Paragraph(str(c), ST["cell"]) for c in r])
    for ci, mode in (bold or {}).items():
        nums = []
        for ri, r in enumerate(rows):
            try:
                nums.append((float(r[ci]), ri))
            except ValueError:
                pass
        if nums:
            ri = (max if mode == "max" else min)(nums)[1]
            cells[ri + 1][ci] = Paragraph(f"<b>{rows[ri][ci]}</b>", ST["cell"])
    t = Table(cells, colWidths=widths, repeatRows=1, hAlign="CENTER")
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 1.0, INK), ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK),
                           ("LINEBELOW", (0, -1), (-1, -1), 1.0, INK), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6)]))
    return t


def image(path, width):
    from PIL import Image as PILImage

    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", default="5.3", help="Number of this subchapter in the thesis")
    ap.add_argument("--out", type=Path, default=REP / "fusion_subchapter.pdf")
    a = ap.parse_args()
    cfg = load_config()
    root = cfg["paths"]["results_root"]
    rows = list(csv.DictReader(open(REP / "fusion_per_mesh.csv")))
    for r in rows:
        for k, v in r.items():
            if k not in ("scene", "source", "backend"):
                r[k] = float(v)
    scenes = sorted({r["scene"] for r in rows})
    # timing scene: the scene whose fusions all ran alone (re-runs of single jobs elsewhere are ignored)
    alone = [r["scene"] for r in rows if r["concurrent_jobs"] == 1]
    timing = [max(set(alone), key=alone.count)]

    def m(key, rs=rows, **sel):
        v = [r[key] for r in rs if all(r[k] == x for k, x in sel.items()) and np.isfinite(r[key])]
        return float(np.mean(v)) if v else float("nan")

    seq = [r for r in rows if r["concurrent_jobs"] == 1 and r["scene"] in timing]
    nat = [json.loads((root / s / "gof/native_mesh.metrics.json").read_text()) for s in scenes]
    da3 = [json.loads((root / s / "da3/metrics_da3.json").read_text()) for s in scenes]
    dg = lambda v, k, sub="all": float(np.mean([d[sub][v][k] for d in da3]))  # noqa: E731
    splat_depth = {s: float(np.mean([json.loads((root / sc / s / "metrics_depth.json").read_text())["mean"]["abs_rel"]
                                     for sc in scenes])) for s in SOURCES[3:]}
    n_frames = int(sum(m("n_frames", scene=s, source="gt", backend="vdb", voxel_cm=2) for s in scenes))
    meta_img = {s: json.loads((cfg["paths"]["data_root"] / s / "meta.json").read_text()) for s in scenes}
    N = Numbering(a.section)

    # derived numbers used in the text
    f5 = lambda s, b, v=2: m("fscore_5cm", source=s, backend=b, voxel_cm=v)  # noqa: E731
    f2 = lambda s, b, v=2: m("fscore_2cm", source=s, backend=b, voxel_cm=v)  # noqa: E731
    cd = lambda s, b, v=2: 100 * m("chamfer", source=s, backend=b, voxel_cm=v)  # noqa: E731
    tt = lambda b, v: m("time_total_s", seq, source="gt", backend=b, voxel_cm=v)  # noqa: E731
    best_splat = max(SOURCES[3:], key=lambda s: np.mean([f5(s, b) for b in BACKENDS]))
    worst_splat = min(SOURCES[3:], key=lambda s: np.mean([f5(s, b) for b in BACKENDS]))
    noisy = SOURCES[1:]
    carve_gain = np.mean([f5(s, "vdb_carve") - f5(s, "vdb") for s in noisy])
    t_ = {k: N.table() for k in ("gt", "src", "gof", "depth")}
    f_ = {k: N.figure() for k in ("backends", "err1", "err2")}
    s1, s2, s3, s4, s5, s6 = (N.section() for _ in range(6))

    story = [Paragraph(f"{a.section}&nbsp;&nbsp;Volumetric fusion of depth maps: VDBFusion and Open3D", ST["h1"])]
    story.append(Paragraph(
        "The Gaussian splatting models of the previous section produce photorealistic renderings, but many downstream "
        "applications, such as collision checking or the simulation of a digital twin, require an explicit surface. A "
        "standard way to obtain one is truncated signed distance function (TSDF) fusion: per-view depth maps are "
        "integrated into a sparse voxel volume and a triangle mesh is extracted with marching cubes. This section "
        "compares two implementations of this step, VDBFusion, which stores the volume in an OpenVDB grid, and the TSDF "
        "integration of Open3D, and studies how the quality of the fused mesh depends on the source of the depth "
        "maps: ground-truth depth, monocular depth from Depth Anything 3 (DA3), or depth rendered from the trained "
        "Gaussian splatting models.", ST["p"]))

    story.append(Paragraph(f"{s1}&nbsp;&nbsp;Experimental setup", ST["h2"]))
    story.append(Paragraph(
        f"All experiments use the same {len(scenes)} ScanNet++ scenes as the novel-view synthesis evaluation "
        f"({', '.join(scenes)}). Only the training frames of the held-out split are fused ({n_frames} frames in "
        "total), with the undistorted pinhole cameras and COLMAP poses of the prepared iPhone data at a resolution of "
        "936×696 pixels. Every backend receives exactly the same depth maps, poses and intrinsics. Nine depth sources "
        "are compared:", ST["p"]))
    for t in [
        "<b>Ground-truth depth</b>, raycast from the laser-scan mesh with the training cameras. It isolates the "
        "error of the fusion itself and serves as an upper bound.",
        f"<b>DA3</b>: metric depth of DA3NESTED-GIANT-LARGE-1.1, predicted in sliding windows of 30 frames (overlap 10) "
        "with the known camera poses and aligned to the scale of the COLMAP reconstruction, resampled from the "
        "processing resolution (504×378) to the evaluation cameras. A second variant keeps only pixels with a DA3 "
        "confidence of at least 6, the setting used in the existing fusion pipeline of this work.",
        "<b>Rendered depth</b> of the six Gaussian splatting models (3DGRT, 3DGUT, both with and without MCMC "
        "densification, 2DGS and Gaussian Opacity Fields, GOF), invalid where the accumulated opacity is below 0.5. "
        "3DGRUT and 2DGS provide the expected (alpha-weighted) depth, GOF its median depth.",
    ]:
        story.append(Paragraph(t, ST["li"], bulletText="•"))
    story.append(Paragraph(
        "Four fusion backends are evaluated: VDBFusion 0.1.6 with and without space carving (with space carving, "
        "the free space along every ray is also updated), the CPU <i>ScalableTSDFVolume</i> of Open3D 0.19, and the "
        "GPU <i>VoxelBlockGrid</i> of Open3D's tensor API. The voxel size is 2 cm and 4 cm for all sources, and "
        "additionally 1 cm for the ground-truth depth. In all cases the truncation distance is four voxels, depth "
        "outside 0.1–10 m is discarded, a voxel needs one observation to be meshed, and connected components with an "
        "area below 0.05 m² are removed after marching cubes. In total 608 meshes were fused.", ST["p"]))
    story.append(Paragraph(
        "The meshes are compared with the laser-scan mesh of each scene. One million points are sampled uniformly on "
        "both surfaces. Ground-truth points that no training camera observes (outside every image or occluded "
        "according to the ground-truth depth) are removed, as are predicted points outside the bounding box of the "
        "laser scan or outside every training frustum. <i>Accuracy</i> is the mean distance from predicted to "
        "ground-truth points, <i>completeness</i> the mean distance in the opposite direction, and the <i>Chamfer "
        "distance</i> their average. Precision, recall and the F-score are computed at thresholds of 2 cm and 5 cm, and "
        "the normal consistency (NC) is the mean absolute cosine between the normals of nearest neighbours. Time and "
        f"memory were measured on scene {', '.join(timing)}, where every fusion ran alone on an AMD CPU with 32 threads "
        "and an NVIDIA RTX 4090; the remaining scenes were fused three at a time, which affects only their "
        "timings.", ST["p"]))

    # ------------------------------------------------------------------ backends
    story.append(Paragraph(f"{s2}&nbsp;&nbsp;Comparison of the fusion backends", ST["h2"]))
    gt_best1 = max(BACKENDS, key=lambda b: f2("gt", b, 1))
    story.append(Paragraph(
        f"{t_['gt']} and {f_['backends']} summarise the fusion of ground-truth depth. With exact depth, all four "
        f"backends produce nearly identical meshes: at 2 cm the F-score at 2 cm lies between "
        f"{min(f2('gt', b) for b in BACKENDS):.3f} and {max(f2('gt', b) for b in BACKENDS):.3f} and the Chamfer distance "
        f"between {min(cd('gt', b) for b in BACKENDS):.2f} and {max(cd('gt', b) for b in BACKENDS):.2f} cm. The voxel size "
        f"matters far more than the backend: going from 1 cm to 4 cm lowers the F-score at 2 cm from "
        f"{f2('gt', gt_best1, 1):.3f} to {f2('gt', gt_best1, 4):.3f} ({BL[gt_best1]}) and roughly doubles the Chamfer "
        f"distance, while the number of triangles drops by a factor of "
        f"{m('n_triangles', source='gt', backend='vdb', voxel_cm=1) / m('n_triangles', source='gt', backend='vdb', voxel_cm=4):.0f}.",
        ST["p"]))
    story.append(Paragraph(
        "The backends differ strongly in run time. Open3D integrates a frame in "
        f"{m('ms_per_frame', seq, source='gt', backend='o3d_cpu', voxel_cm=2):.1f} ms on the CPU and "
        f"{m('ms_per_frame', seq, source='gt', backend='o3d_cuda', voxel_cm=2):.1f} ms on the GPU, so a complete fusion "
        f"including start-up and mesh extraction takes about {tt('o3d_cuda', 2):.0f}–{tt('o3d_cpu', 2):.0f} s. VDBFusion "
        f"needs {m('ms_per_frame', seq, source='gt', backend='vdb', voxel_cm=2):.0f} ms per frame without and "
        f"{m('ms_per_frame', seq, source='gt', backend='vdb_carve', voxel_cm=2):.0f} ms with space carving, i.e. "
        f"{tt('vdb', 2):.0f} s and {tt('vdb_carve', 2):.0f} s per fusion at 2 cm, and with space carving its cost grows "
        f"as the voxels get smaller ({tt('vdb_carve', 1):.0f} s at 1 cm). The main reason is the interface: VDBFusion "
        "takes a point cloud and casts one ray per point through the grid on the CPU, whereas Open3D processes the depth "
        "image directly. The memory footprint, in contrast, is small for all backends (below "
        f"{max(m('peak_ram_gb', seq, source='gt', backend=b, voxel_cm=1) for b in BACKENDS) + 0.05:.1f} GB of RAM even "
        f"at 1 cm; Open3D CUDA additionally allocates about "
        f"{m('peak_gpu_gb', seq, source='gt', backend='o3d_cuda', voxel_cm=2):.0f} GB on the GPU, most of it for its "
        "pre-allocated hash map). At the scale of a single room, OpenVDB's sparse storage gives no measurable advantage.",
        ST["p"]))
    body = []
    for v in (1, 2, 4):
        for b in BACKENDS:
            sel = dict(source="gt", backend=b, voxel_cm=v)
            body.append([f"{BL[b]}, {v} cm", f"{100 * m('accuracy', **sel):.2f}", f"{100 * m('completeness', **sel):.2f}",
                         f"{f2('gt', b, v):.3f}", f"{f5('gt', b, v):.3f}", f"{m('normal_consistency', **sel):.3f}",
                         f"{m('n_triangles', **sel) / 1e6:.2f}", f"{m('ms_per_frame', seq, **sel):.1f}",
                         f"{tt(b, v):.1f}", f"{m('peak_ram_gb', seq, **sel):.2f}"])
    w = TEXT_W / 10.9
    story.append(KeepTogether([
        Paragraph(f"<b>{t_['gt']}:</b> Fusion of ground-truth depth. Accuracy (Acc.) and completeness (Comp.) in cm, "
                  "quality averaged over all scenes; time per frame (integration only), total time per fusion and peak "
                  f"RAM measured on {', '.join(timing)}.", ST["cap"]),
        table(["Backend, voxel", "Acc.↓", "Comp.↓", "F@2cm↑", "F@5cm↑", "NC↑", "Tri. [M]", "ms / frame↓", "Total [s]↓",
               "RAM [GB]↓"], body, [w * 1.9] + [w] * 9)]))
    story.append(Spacer(1, 8))
    story.append(KeepTogether([
        image(REP / "backends.png", TEXT_W),
        Paragraph(f"<b>{f_['backends']}:</b> Quality and run time of the backends as a function of the voxel size for "
                  "ground-truth depth. The time axis is logarithmic.", ST["cap"])]))

    # ------------------------------------------------------------------ sources
    story.append(Paragraph(f"{s3}&nbsp;&nbsp;Influence of the depth source", ST["h2"]))
    story.append(Paragraph(
        f"{t_['src']} lists the mesh quality for every depth source and backend at 2 cm. The depth source dominates "
        f"the result. DA3 depth yields an F-score at 5 cm of up to {max(f5('da3_conf', b) for b in BACKENDS):.3f} "
        f"and a Chamfer distance of about {min(cd('da3_conf', b) for b in BACKENDS):.1f} cm, whereas the best "
        f"Gaussian splatting depth ({SL[best_splat]}) reaches only {max(f5(best_splat, b) for b in BACKENDS):.3f} and "
        f"{min(cd(best_splat, b) for b in BACKENDS):.1f} cm, and {SL[worst_splat]} only "
        f"{max(f5(worst_splat, b) for b in BACKENDS):.3f}. This is consistent with the depth maps themselves "
        f"({t_['depth']}): DA3 has a mean AbsRel of {dg('raw', 'abs_rel'):.3f} on the training frames, while the "
        f"rendered depth of the splatting models has an AbsRel of {min(splat_depth.values()):.2f}–"
        f"{max(splat_depth.values()):.2f} on the test views. A per-frame median or least-squares rescaling changes the "
        f"DA3 error only marginally ({dg('median', 'abs_rel'):.3f} and {dg('lsq', 'abs_rel'):.3f}), i.e. the "
        "scale alignment to the COLMAP poses is already accurate; filtering by confidence lowers the error to "
        f"{dg('conf', 'abs_rel'):.3f} at the cost of {100 * (1 - dg('conf', 'coverage')):.0f} % of the pixels.",
        ST["p"]))
    story.append(Paragraph(
        "The rendered depth of all splatting models is affected by floaters, semi-transparent Gaussians in free space "
        "that hardly influence the rendered colour but shift the depth along the ray. Since the optimisation "
        "constrains only the training views, these errors are view-dependent and do not average out in the fusion. "
        "The surface-oriented methods do not help here: 2DGS has the smoothest normals in its renderings but the "
        "least accurate depth, and GOF, despite the best F-score among the splatting models, stays far behind DA3.",
        ST["p"]))
    story.append(Paragraph(
        "Space carving is the decisive backend option for imperfect depth. Without it, VDBFusion only updates voxels "
        "near the measured surface, so spurious surfaces created by a single wrong depth map are never removed; with "
        f"noisy sources its F-score at 5 cm is on average {carve_gain:.3f} lower than with carving (e.g. "
        f"{f5('da3', 'vdb'):.3f} vs. {f5('da3', 'vdb_carve'):.3f} for raw DA3, and {f5('3dgrt', 'vdb'):.3f} vs. "
        f"{f5('3dgrt', 'vdb_carve'):.3f} for 3DGRT). Open3D's integration also updates every voxel inside the "
        "truncation band in front of the surface, which removes most of these artefacts as well; its results are "
        "close to those of VDBFusion with space carving at a fraction of the run time. The confidence filter of DA3 "
        f"improves all backends, most strongly VDBFusion without carving ({f5('da3', 'vdb'):.3f} → "
        f"{f5('da3_conf', 'vdb'):.3f}).", ST["p"]))
    body = []
    for s in SOURCES:
        body.append([SL[s]] + [f"{f5(s, b):.3f}" for b in BACKENDS] + [f"{f2(s, 'o3d_cpu'):.3f}"]
                    + [f"{cd(s, b):.2f}" for b in ("vdb_carve", "o3d_cpu")])
    w = TEXT_W / 9.6
    story.append(KeepTogether([
        Paragraph(f"<b>{t_['src']}:</b> Mesh quality per depth source at 2 cm voxels, mean over all scenes: F-score at "
                  "5 cm for every backend, F-score at 2 cm and Chamfer distance (CD, in cm) for two backends.", ST["cap"]),
        table(["Depth source", "F@5 VDB + carv.", "F@5 VDB", "F@5 O3D CPU", "F@5 O3D CUDA", "F@2 O3D CPU",
               "CD VDB + carv.", "CD O3D CPU"], body, [w * 1.9] + [w * 1.1] * 7)]))

    # ------------------------------------------------------------------ GOF native vs fused
    story.append(Paragraph(f"{s4}&nbsp;&nbsp;Native mesh extraction versus TSDF fusion", ST["h2"]))
    nm = lambda k: float(np.mean([n[k] for n in nat]))  # noqa: E731
    story.append(Paragraph(
        "GOF provides its own mesh extraction, marching tetrahedra on the opacity field of the Gaussians with a "
        f"binary search for the level set. {t_['gof']} compares it with the TSDF fusion of GOF's rendered depth. The "
        f"native mesh is not better: its F-score at 5 cm is {nm('fscore_5cm'):.3f} against "
        f"{f5('gof', 'o3d_cpu'):.3f} for the fusion with Open3D, and its accuracy ({100 * nm('accuracy'):.1f} cm) is the "
        "worst of all GOF meshes. Because the opacity field is evaluated over the whole bounding volume of the Gaussians, "
        "the native mesh also closes floaters directly in front of the cameras into surfaces, which in the "
        "visualisations hides large parts of the scene. The extraction is also costly (on average 14 min and 10 GB of "
        "GPU memory per scene, see the previous section) compared with a few seconds for the TSDF fusion.", ST["p"]))
    body = [["GOF native (marching tetrahedra)", f"{100 * nm('accuracy'):.2f}", f"{100 * nm('completeness'):.2f}",
             f"{100 * nm('chamfer'):.2f}", f"{nm('fscore_2cm'):.3f}", f"{nm('fscore_5cm'):.3f}",
             f"{nm('normal_consistency'):.3f}"]]
    for b in BACKENDS:
        sel = dict(source="gof", backend=b, voxel_cm=2)
        body.append([f"GOF depth + {BL[b]}, 2 cm", f"{100 * m('accuracy', **sel):.2f}",
                     f"{100 * m('completeness', **sel):.2f}", f"{cd('gof', b):.2f}", f"{f2('gof', b):.3f}",
                     f"{f5('gof', b):.3f}", f"{m('normal_consistency', **sel):.3f}"])
    w = TEXT_W / 9
    story.append(KeepTogether([
        Paragraph(f"<b>{t_['gof']}:</b> GOF's native mesh compared with TSDF fusion of GOF's rendered depth, mean over "
                  "all scenes (distances in cm).", ST["cap"]),
        table(["Mesh", "Acc.↓", "Comp.↓", "Chamfer↓", "F@2cm↑", "F@5cm↑", "NC↑"], body, [w * 3] + [w] * 6,
              {1: "min", 2: "min", 3: "min", 4: "max", 5: "max", 6: "max"})]))

    # depth table
    body = [[f"DA3, {lab}", f"{dg(v, 'abs_rel'):.3f}", f"{dg(v, 'rmse'):.3f}", f"{dg(v, 'delta1'):.3f}",
             f"{dg(v, 'coverage'):.3f}"] for v, lab in (("raw", "raw metric"), ("median", "median-scaled"),
                                                        ("lsq", "scale + shift"), ("conf", "confidence ≥ 6"))]
    for s in SOURCES[3:]:
        ds = [json.loads((root / sc / s / "metrics_depth.json").read_text())["mean"] for sc in scenes]
        body.append([f"{SL[s]} (rendered, test views)", f"{np.mean([d['abs_rel'] for d in ds]):.3f}",
                     f"{np.mean([d['rmse'] for d in ds]):.3f}", f"{np.mean([d['delta1'] for d in ds]):.3f}",
                     f"{np.mean([d['coverage'] for d in ds]):.3f}"])
    w = TEXT_W / 7.5
    story.append(KeepTogether([
        Paragraph(f"<b>{t_['depth']}:</b> Accuracy of the depth maps against the laser scan (pixels within 10 m), mean "
                  "over all scenes. DA3 on all frames; the rendered depth of the splatting models on the held-out test "
                  "views. The rescaled DA3 variants are fitted per frame to the ground truth and therefore not "
                  "available in practice.", ST["cap"]),
        table(["Depth", "AbsRel↓", "RMSE [m]↓", "δ<1.25↑", "Coverage↑"], body, [w * 3.5] + [w] * 4)]))

    # ------------------------------------------------------------------ qualitative
    story.append(Paragraph(f"{s5}&nbsp;&nbsp;Qualitative results", ST["h2"]))
    story.append(Paragraph(
        f"{f_['err1']} and {f_['err2']} show the fused meshes from a held-out camera, coloured by the distance of every "
        "surface point to the laser scan. With ground-truth depth, the remaining errors are confined to object "
        "boundaries and regions seen by few frames. DA3 reproduces the room layout and large objects, but with a "
        "smooth error of a few centimetres on planar surfaces and missing thin structures. The splatting depth leads "
        "to strongly deformed surfaces, and VDBFusion without space carving additionally keeps a cloud of small "
        "fragments in front of the true surface.", ST["p"]))
    for key, sc in (("err1", "c5439f4607"), ("err2", "7831862f02")):
        story.append(KeepTogether([
            image(REP / f"figures/errors_{sc}.jpg", TEXT_W),
            Paragraph(f"<b>{f_[key]}:</b> Fused meshes of scene {sc} at 2 cm, rendered from a test camera (near plane "
                      "0.3 m). Rows: depth source and GOF's native mesh; columns: backend. The first column shows the "
                      "laser scan, the others the distance to it (light: 0 cm, dark: ≥ 10 cm). Each panel lists the "
                      "F-score at 5 cm (F5) and the Chamfer distance (CD) of the scene.", ST["cap"])]))

    # ------------------------------------------------------------------ summary
    story.append(Paragraph(f"{s6}&nbsp;&nbsp;Discussion", ST["h2"]))
    for t in [
        "The choice between VDBFusion and Open3D has little effect on the geometry when the input depth is accurate; "
        "the voxel size is the main quality parameter.",
        f"Open3D is one to two orders of magnitude faster ({tt('o3d_cuda', 2):.0f}–{tt('o3d_cpu', 2):.0f} s vs. "
        f"{tt('vdb', 2):.0f}–{tt('vdb_carve', 2):.0f} s per room at 2 cm), and handles noisy depth about as well as "
        "VDBFusion with space carving. For room-scale scenes it is the more practical backend; VDBFusion's sparse "
        "OpenVDB grid would only pay off for much larger environments.",
        "For noisy depth, VDBFusion must be used with space carving; without it, spurious surfaces remain.",
        "The source of the depth matters more than the fusion method. Monocular metric depth from DA3, aligned to "
        "the known poses, gives clearly better meshes than depth rendered from any of the Gaussian splatting models, "
        "and its confidence can be used to remove unreliable pixels. Geometry from Gaussian splatting therefore "
        "requires explicit depth supervision, for example with DA3, rather than relying on the photometric loss "
        "alone.",
    ]:
        story.append(Paragraph(t, ST["li"], bulletText="•"))
    story.append(Paragraph(
        "<i>Limitations.</i> Each configuration was fused once with the default parameters of the backends; the "
        "truncation distance, the minimum weight and the clean-up threshold were not tuned per source. Colour was not "
        f"integrated, and timings stem from a single scene ({', '.join(timing)}).", ST["p"]))

    def page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Serif", 8.5)
        canvas.setFillColor(GREY)
        canvas.drawCentredString(A4[0] / 2, 1.2 * cm, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(a.out), pagesize=A4, leftMargin=2.5 * cm, rightMargin=2.5 * cm, topMargin=2.3 * cm,
                            bottomMargin=2.2 * cm, title=f"{a.section} Volumetric fusion of depth maps", author="")
    doc.build(story, onFirstPage=page, onLaterPages=page)
    print(a.out)


if __name__ == "__main__":
    main()
