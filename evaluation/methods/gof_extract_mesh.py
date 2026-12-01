"""Memory-bounded wrapper around GOF's extract_mesh.py (marching tetrahedra with binary search).

GOF's get_frustum_mask() projects all tetrahedra vertices (9 per Gaussian) into all training views in one tensor of
n_views x n_vertices x 4 floats. For 1.5M Gaussians and 139 views that is a single 28 GB allocation, which exceeds the
24 GB of an RTX 4090. This wrapper replaces it with a version that calls the original on chunks of views and ORs the
per-chunk masks. The original takes torch.any over the views, so the result is identical.

Everything else is GOF's unmodified extract_mesh.py; arguments are passed through. Run from the GOF directory:
    python <eval>/methods/gof_extract_mesh.py -m <model> -s <data> --iteration 30000 [--frustum-chunk-gb 2]
"""

import os
import runpy
import sys

sys.path.insert(0, os.getcwd())  # GOF repository

import torch  # noqa: E402

import scene.gaussian_model as gaussian_model  # noqa: E402

_original_get_frustum_mask = gaussian_model.get_frustum_mask
CHUNK_GB = 2.0


@torch.no_grad()
def get_frustum_mask_chunked(points, cameras, near=0.02, far=1e6):
    # the original allocates ~6 float tensors of n_views x N x 4 (view points, uv points, masks)
    per_view = points.shape[0] * 4 * 4 * 6
    chunk = max(1, int(CHUNK_GB * 1024**3 // per_view))
    mask = torch.zeros(points.shape[0], dtype=torch.bool, device=points.device)
    for i in range(0, len(cameras), chunk):
        mask |= _original_get_frustum_mask(points, cameras[i:i + chunk], near, far)
    return mask


def main():
    global CHUNK_GB
    if "--frustum-chunk-gb" in sys.argv:
        i = sys.argv.index("--frustum-chunk-gb")
        CHUNK_GB = float(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    gaussian_model.get_frustum_mask = get_frustum_mask_chunked
    script = os.path.join(os.getcwd(), "extract_mesh.py")
    sys.argv[0] = script
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
