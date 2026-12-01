"""RGB metrics of the held-out test views (EVALUATION_PLAN.md, section 6) for every exported method run.

For results/<scene>/<method>/renders/test (and renders_noppisp/test of the PPISP runs, reported as
"<method>:noppisp"), compared with <data_root>/<scene>/images:
    PSNR, SSIM, LPIPS-ResNet18, LPIPS-AlexNet, and the same after per-image affine colour correction (cc_*).
See common/image_metrics.py for the definitions. Per-image values and the scene mean are written to
results/<scene>/<method>/metrics_rgb.json.

Run in the eval-fusion environment:
    python evaluation/eval_rgb.py [--scenes ...] [--methods ...] [--overwrite]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from common.config import load_config, load_split  # noqa: E402
from common.image_metrics import LPIPSAlex, LPIPSResNet18, color_correct_affine, psnr, ssim  # noqa: E402

METRICS = ("psnr", "ssim", "lpips_resnet18", "lpips_alex")


def load(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None] / 255


def evaluate(render_dir, data_dir, names, nets):
    per_image = {}
    for n in names:
        stem = Path(n).stem
        gt = load(data_dir / "images" / n).cuda()
        pred = load(render_dir / f"{stem}.png").cuda()
        if pred.shape != gt.shape:
            raise ValueError(f"{render_dir / stem}: shape {tuple(pred.shape)} != ground truth {tuple(gt.shape)}")
        cc = color_correct_affine(pred, gt)
        row = {}
        for prefix, p in (("", pred), ("cc_", cc)):
            row[prefix + "psnr"] = psnr(p, gt).item()
            row[prefix + "ssim"] = ssim(p, gt).item()
            row[prefix + "lpips_resnet18"] = nets["resnet18"](p, gt).item()
            row[prefix + "lpips_alex"] = nets["alex"](p, gt).item()
        per_image[stem] = row
    keys = next(iter(per_image.values())).keys()
    mean = {k: float(np.mean([r[k] for r in per_image.values()])) for k in keys}
    return {"n_images": len(per_image), "mean": mean, "per_image": per_image}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--scenes", nargs="*")
    p.add_argument("--methods", nargs="*")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config)
    root = a.results_root or cfg["paths"]["results_root"]
    scenes = a.scenes or sorted(d.name for d in root.iterdir() if d.is_dir())
    nets = {"resnet18": LPIPSResNet18().cuda(), "alex": LPIPSAlex().cuda()}

    for scene in scenes:
        split = load_split(cfg, scene)
        data = cfg["paths"]["data_root"] / scene
        for mdir in sorted(d for d in (root / scene).iterdir() if d.is_dir()):
            if a.methods and mdir.name not in a.methods:
                continue
            out = mdir / "metrics_rgb.json"
            if out.exists() and not a.overwrite:
                continue
            variants = {mdir.name: mdir / "renders/test"}
            if (mdir / "renders_noppisp/test").is_dir():
                variants[f"{mdir.name}:noppisp"] = mdir / "renders_noppisp/test"
            res = {}
            for name, rdir in variants.items():
                if not rdir.is_dir():
                    continue
                res[name] = evaluate(rdir, data, split["test"], nets)
                m = res[name]["mean"]
                print(f"{scene:<12}{name:<26}PSNR {m['psnr']:6.2f}  SSIM {m['ssim']:.4f}  "
                      f"LPIPS-R18 {m['lpips_resnet18']:.4f}  LPIPS-Alex {m['lpips_alex']:.4f}  "
                      f"cc-PSNR {m['cc_psnr']:6.2f}", flush=True)
            if res:
                out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
