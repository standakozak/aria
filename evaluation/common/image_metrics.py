"""Image metrics shared by all methods: PSNR, SSIM, LPIPS (ResNet18 and AlexNet) and affine colour correction.

All metrics take float tensors in [0, 1] of shape (B, 3, H, W) on the same device.

* PSNR: -10 log10(MSE) over all pixels and channels.
* SSIM: Wang et al. 2004 with an 11x11 Gaussian window (sigma 1.5), constants K1 = 0.01, K2 = 0.03, "valid"
  filtering (no padding), averaged over channels and pixels (the convention of Mip-NeRF 360 / 3DGS evaluations).
* LPIPS-ResNet18: LPIPS-style distance with an ImageNet ResNet18 (torchvision IMAGENET1K_V1) backbone. There are no
  published learned LPIPS weights for ResNet18, so the uncalibrated LPIPS variant is used (`lpips=False` in the
  reference implementation): features after the stem (conv1-bn1-relu) and after layer1-layer4 are normalized to unit
  length along the channels, the squared differences are summed over channels, averaged over pixels and summed over
  the five layers with equal weights. Inputs are normalized with the ImageNet mean/std.
* LPIPS-AlexNet: the reference LPIPS v0.1 with learned linear weights (`lpips` package), for comparison with the
  literature.
* Colour correction: per-image affine map (3x3 matrix + offset) from the prediction to the ground truth, fitted by
  least squares over all pixels (as in Mip-NeRF 360 / 3DGRUT's `color_correct_affine`); removes exposure/white-balance
  differences that a method cannot know for a novel view.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def psnr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mse = ((x - y) ** 2).flatten(1).mean(1)
    return -10 * torch.log10(mse.clamp_min(1e-12))


def _gaussian_window(size=11, sigma=1.5, device="cpu"):
    g = torch.exp(-((torch.arange(size, device=device) - size // 2) ** 2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)


def ssim(x: torch.Tensor, y: torch.Tensor, size=11, sigma=1.5) -> torch.Tensor:
    w = _gaussian_window(size, sigma, x.device).to(x.dtype)
    f = lambda t: F.conv2d(t, w, groups=3)  # noqa: E731  valid filtering
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx**2, f(y * y) - my**2, f(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))
    return s.flatten(1).mean(1)


class LPIPSResNet18(torch.nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision

        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).eval()
        self.stages = torch.nn.ModuleList([
            torch.nn.Sequential(m.conv1, m.bn1, m.relu),
            torch.nn.Sequential(m.maxpool, m.layer1), m.layer2, m.layer3, m.layer4])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        for p in self.parameters():
            p.requires_grad_(False)

    def _features(self, x):
        x = (x - self.mean) / self.std
        out = []
        for s in self.stages:
            x = s(x)
            out.append(x / (x.norm(dim=1, keepdim=True) + 1e-10))
        return out

    @torch.no_grad()
    def forward(self, x, y):
        d = 0
        for fx, fy in zip(self._features(x), self._features(y)):
            d = d + ((fx - fy) ** 2).sum(1).mean((1, 2))
        return d


class LPIPSAlex(torch.nn.Module):
    def __init__(self):
        super().__init__()
        import lpips

        self.net = lpips.LPIPS(net="alex", verbose=False).eval()

    @torch.no_grad()
    def forward(self, x, y):
        return self.net(x * 2 - 1, y * 2 - 1).flatten()


def color_correct_affine(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Least-squares affine colour map pred -> gt per image; (B, 3, H, W) -> (B, 3, H, W), clipped to [0, 1]."""
    out = []
    for p, g in zip(pred, gt):
        P = p.flatten(1).T  # (N, 3)
        A = torch.cat([P, torch.ones_like(P[:, :1])], 1).double()
        M = torch.linalg.lstsq(A, g.flatten(1).T.double()).solution  # (4, 3)
        out.append((A @ M).float().T.reshape(p.shape).clamp(0, 1))
    return torch.stack(out)
