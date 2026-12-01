"""Side-by-side qualitative figures of the held-out test views.

For every selected scene, a typical test view is shown (mean PSNR of the main methods closest to the scene median), or
explicitly given views (--views scene:frame, e.g. failure cases), plus a zoom window where the per-method errors
differ most:
    rgb_<scene>[_<frame>].jpg           ground truth | 3DGRT | 3DGUT | 3DGRT+MCMC | 3DGUT+MCMC | 2DGS | GOF, full view + zoom
    geometry_<scene>.jpg      absolute RGB error, rendered depth and depth normals (ground truth in the first column)
    ppisp_<scene>.jpg         ground truth | 3DGUT | 3DGUT+PPISP | (w/o PPISP) | 3DGUT+MCMC | +PPISP | (w/o PPISP)
Depth and error use a single-hue sequential ramp (light = near / small error, dark = far / large error).

Run in the eval-fusion environment after eval_rgb.py:
    python evaluation/figures.py --scenes 09c1414f1b 5f99900f09
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from common.config import load_config  # noqa: E402
from common.export_utils import load_depth, normals_from_depth  # noqa: E402
from common.colmap_io import read_model  # noqa: E402

MAIN = ["3dgrt", "3dgut", "3dgrt_mcmc", "3dgut_mcmc", "2dgs", "gof"]
LABEL = {"gt": "Ground truth", "3dgrt": "3DGRT", "3dgut": "3DGUT", "3dgrt_mcmc": "3DGRT + MCMC",
         "3dgut_mcmc": "3DGUT + MCMC", "2dgs": "2DGS", "gof": "GOF", "3dgut_ppisp": "3DGUT + PPISP",
         "3dgut_mcmc_ppisp": "3DGUT+MCMC+PPISP", "3dgut_ppisp:noppisp": "  ... w/o PPISP",
         "3dgut_mcmc_ppisp:noppisp": "  ... w/o PPISP"}
# blue ramp 100 -> 700 of the dataviz reference palette (sequential, one hue)
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
TILE_W = 468
HEADER = 30


def lut():
    cols = np.array([[int(h[i:i + 2], 16) for i in (5, 3, 1)] for h in RAMP], np.float32)  # BGR
    x = np.linspace(0, 1, len(cols))
    t = np.linspace(0, 1, 256)
    return np.stack([np.interp(t, x, cols[:, c]) for c in range(3)], -1).astype(np.uint8)


LUT = lut()


def colorize(v, lo, hi, valid=None):
    idx = (np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    img = LUT[idx]
    if valid is not None:
        img[~valid] = (40, 40, 40)
    return img


def tile(img, text, sub=None, rect=None, scale=None):
    h, w = img.shape[:2]
    s = TILE_W / w if scale is None else scale
    t = cv2.resize(img, (TILE_W, int(round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
    if rect is not None:
        x, y, rw, rh = [int(round(v * s)) for v in rect]
        cv2.rectangle(t, (x, y), (x + rw, y + rh), (0, 0, 0), 4)
        cv2.rectangle(t, (x, y), (x + rw, y + rh), (255, 255, 255), 2)
    head = np.full((HEADER, TILE_W, 3), (251, 252, 252), np.uint8)
    cv2.putText(head, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (29, 31, 31), 1, cv2.LINE_AA)
    if sub:
        (tw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(head, sub, (TILE_W - tw - 6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 94, 95), 1, cv2.LINE_AA)
    return np.vstack([head, t])


def grid(rows, gap=4):
    width = max(sum(t.shape[1] for t in r) + gap * (len(r) - 1) for r in rows)
    out = []
    for r in rows:
        line = []
        for i, t in enumerate(r):
            line.append(t)
            if i < len(r) - 1:
                line.append(np.full((t.shape[0], gap, 3), 252, np.uint8))
        line = np.hstack(line)
        if line.shape[1] < width:
            line = np.hstack([line, np.full((line.shape[0], width - line.shape[1], 3), 252, np.uint8)])
        out += [line, np.full((gap, width, 3), 252, np.uint8)]
    return np.vstack(out[:-1])


def zoom_window(errors, size=(180, 135)):
    """Window (x, y, w, h) where the per-method mean absolute errors differ most."""
    w, h = size
    blurred = np.stack([cv2.blur(e, (w, h)) for e in errors])
    spread = blurred.max(0) - blurred.min(0)
    H, W = spread.shape
    spread[: h // 2 + 1], spread[H - h // 2 - 1:] = 0, 0
    spread[:, : w // 2 + 1], spread[:, W - w // 2 - 1:] = 0, 0
    cy, cx = np.unravel_index(np.argmax(spread), spread.shape)
    return int(cx - w // 2), int(cy - h // 2), w, h


def scene_figures(cfg, root, scene, out, view=None):
    data = cfg["paths"]["data_root"] / scene
    rgbm = {m: json.loads((root / scene / m / "metrics_rgb.json").read_text())
            for m in MAIN + ["3dgut_ppisp", "3dgut_mcmc_ppisp"] if (root / scene / m / "metrics_rgb.json").exists()}
    names = list(rgbm[MAIN[0]][MAIN[0]]["per_image"])
    tag = f"_{view}" if view else ""
    if view is None:  # typical view: mean PSNR over the main methods closest to the scene median
        avg = {n: np.mean([rgbm[m][m]["per_image"][n]["psnr"] for m in MAIN]) for n in names}
        med = np.median(list(avg.values()))
        view = min(avg, key=lambda n: abs(avg[n] - med))
    gt = cv2.imread(str(data / "images" / f"{view}.png"))
    renders = {m: cv2.imread(str(root / scene / m / "renders/test" / f"{view}.png")) for m in MAIN}
    errors = [np.abs(renders[m].astype(np.float32) - gt).mean(-1) / 255 for m in MAIN]
    rect = zoom_window(errors)
    x, y, w, h = rect
    crop = lambda im: im[y:y + h, x:x + w]  # noqa: E731
    zs = TILE_W / w

    def psnr_of(m, key=None):
        r = rgbm[m][key or m]["per_image"][view]
        return f"{r['psnr']:.2f} dB"

    full = [tile(gt, LABEL["gt"], view, rect)] + [tile(renders[m], LABEL[m], psnr_of(m), rect) for m in MAIN]
    zoom = [tile(crop(gt), "zoom", scale=zs)] + [tile(crop(renders[m]), "zoom", scale=zs) for m in MAIN]
    cv2.imwrite(str(out / f"rgb_{scene}{tag}.jpg"), grid([full, zoom]), [cv2.IMWRITE_JPEG_QUALITY, 92])

    # geometry: error | depth | normals
    cams, imgs, _ = read_model(data / "sparse/0", read_points=False)
    K = {Path(im.name).stem: cams[im.camera_id].K() for im in imgs.values()}[view]
    gd = load_depth(data / "depth_gt" / f"{view}.png")
    lo, hi = np.percentile(gd[gd > 0], [2, 98])
    emax = float(np.percentile(np.stack(errors), 99))
    err_row = [tile(colorize(np.zeros_like(errors[0]), 0, 1), "Abs. RGB error", f"scale 0-{emax:.2f}")]
    err_row += [tile(colorize(e, 0, emax), LABEL[m], psnr_of(m)) for e, m in zip(errors, MAIN)]
    depth_row = [tile(colorize(gd, lo, hi, gd > 0), "Depth (laser scan)", f"{lo:.1f}-{hi:.1f} m")]
    normal_row = [tile(((normals_from_depth(gd, K, 2) * [1, -1, -1] + 1) / 2 * 255).astype(np.uint8)[..., ::-1],
                       "Normals (laser scan)")]
    for m in MAIN:
        d = load_depth(root / scene / m / "depth/test" / f"{view}.png")
        md = json.loads((root / scene / m / "metrics_depth.json").read_text())["per_image"][view]
        depth_row.append(tile(colorize(d, lo, hi, d > 0), LABEL[m], f"AbsRel {md['abs_rel']:.3f}"))
        n = normals_from_depth(d, K, 2)  # same +-2 px normals as eval_depth.py
        normal_row.append(tile(((n * [1, -1, -1] + 1) / 2 * 255).clip(0, 255).astype(np.uint8)[..., ::-1],
                               LABEL[m], f"{md['normal_mean_deg']:.1f} deg"))
    cv2.imwrite(str(out / f"geometry_{scene}{tag}.jpg"), grid([err_row, depth_row, normal_row]),
                [cv2.IMWRITE_JPEG_QUALITY, 92])

    # PPISP
    if "3dgut_ppisp" in rgbm and "3dgut_mcmc_ppisp" in rgbm:
        items = [("3dgut", "renders", "3dgut"), ("3dgut_ppisp", "renders", "3dgut_ppisp"),
                 ("3dgut_ppisp", "renders_noppisp", "3dgut_ppisp:noppisp"), ("3dgut_mcmc", "renders", "3dgut_mcmc"),
                 ("3dgut_mcmc_ppisp", "renders", "3dgut_mcmc_ppisp"),
                 ("3dgut_mcmc_ppisp", "renders_noppisp", "3dgut_mcmc_ppisp:noppisp")]
        row = [tile(gt, LABEL["gt"], view)]
        for m, sub, key in items:
            img = cv2.imread(str(root / scene / m / sub / "test" / f"{view}.png"))
            row.append(tile(img, LABEL[key], psnr_of(m, key)))
        cv2.imwrite(str(out / f"ppisp_{scene}{tag}.jpg"), grid([row]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return view, rect


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--scenes", nargs="*", default=[], help="Figures of a typical test view per scene")
    p.add_argument("--views", nargs="*", default=[], help="Additional explicit views as scene:frame (e.g. failures)")
    p.add_argument("--out", type=Path, default=EVAL_DIR / "reports/splatting/figures")
    a = p.parse_args()
    cfg = load_config(a.config)
    root = a.results_root or cfg["paths"]["results_root"]
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, None) for s in a.scenes] + [tuple(v.split(":")) for v in a.views]
    for s, v in jobs:
        view, rect = scene_figures(cfg, root, s, a.out, v)
        print(f"{s}: view {view}, zoom window {rect}")


if __name__ == "__main__":
    main()
