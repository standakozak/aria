# ScanNet++ evaluation
Implementation of [EVALUATION_PLAN.md](EVALUATION_PLAN.md). All shared parameters (paths, crop, resolution, split, fusion settings) are in [configs/eval.yaml](configs/eval.yaml).

## Environments
| Environment | Used for | Create |
|---|---|---|
| `eval-fusion` | data checks/preparation, TSDF fusion (VDBFusion, Open3D CPU and CUDA), metrics | `envs/environment-fusion.yml` |
| `eval-2dgs` | 2DGS with gsplat 1.5.3 (`examples/simple_trainer_2dgs.py`) | `envs/environment-2dgs.yml` + `envs/install_2dgs.sh` |
| `eval-gof` | Gaussian Opacity Fields (commit 5245b20) | `envs/environment-gof.yml` + `envs/install_gof.sh` |
| `aria` | 3DGRT/3DGUT (± MCMC, ± PPISP), DA3 | see the main [README](../README.md) |

`conda env create -f` fails with `CondaToSNonInteractiveError` as long as the Anaconda `defaults` channels are configured and their Terms of Service are not accepted. `envs/create_env.py` creates an environment from the same file with only the channels listed in it:
```bash
B=$(conda info --base)/bin/python
$B evaluation/envs/create_env.py evaluation/envs/environment-fusion.yml
$B evaluation/envs/create_env.py evaluation/envs/environment-2dgs.yml && evaluation/envs/install_2dgs.sh
$B evaluation/envs/create_env.py evaluation/envs/environment-gof.yml  && evaluation/envs/install_gof.sh
```
The install scripts use the same toolchain as `install_3dgrut.sh` (`envs/toolchain.sh`): CUDA 12.8 from `/usr`, GCC 11, `TORCH_CUDA_ARCH_LIST=8.9`, PyTorch 2.8 cu128. They clone gsplat to `~/projects/gsplat` and GOF to `~/projects/gaussian-opacity-fields` and write conda activation hooks for JIT builds.

Changes needed for GOF with PyTorch 2.8 / CUDA 12.8 (applied by `install_gof.sh`):
- `simple-knn`: add `#include <cfloat>`
- `tetra-triangulation`: `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` (CMake 4 rejects the fetched pybind11 2.9.2) and `_GLIBCXX_USE_CXX11_ABI` in `cmake/FindTorch.cmake` set to the ABI of the installed PyTorch (hard-coded to 0 upstream)
- `matplotlib` is imported but missing from `requirements.txt`

## 1. Data checks
```bash
conda activate eval-fusion
python evaluation/check_scannetpp.py /home/stani/projects/scannet/scannetpp
```
Writes [reports/data_check.json](reports/data_check.json). Findings for all 20 scenes:
- `colmap/sparse_render_rgb` contains the posed iPhone images (`iphone/*`, camera model OPENCV, 1920×1440) and `render_rgb/*`, which are renders of the textured mesh and are not used.
- Only part of the iPhone images is posed (e.g. 159 of 196 in 286b55a2bf, 100 of 195 in 1ada7a0617). Every posed image has a `render_depth` map and vice versa.
- All camera centres are inside the bounding box of `mesh_aligned_0.05.ply`, and raycasting the mesh reproduces `render_depth`: the poses are in the mesh frame.
- `render_depth` is uint16 in **millimetres** and was rendered with the **pinhole camera without distortion** (median error at the image border 0.4–1.0 mm, vs. 3–17 mm for the distorted camera).

## 2. Data preparation and splits
```bash
conda activate eval-fusion
python evaluation/prepare_scannetpp.py            # all scenes; --scenes <id> ... for a subset, --overwrite to redo
```
For every scene, `<data_root>/<scene>/` (default `/home/stani/projects/scannet/scannetpp_eval`) gets:
- `images/*.png`: posed iPhone images, undistorted to a pinhole camera with the original intrinsics (the camera of `render_depth`), cropped by 24 px on every side (largest invalid undistortion border: 16 px), downscaled ×2 to **936×696** with area interpolation, saved losslessly
- `sparse/0/*.bin`: PINHOLE COLMAP model with the images renumbered in name order, 2D observations undistorted like the images, and only the SfM points seen by ≥ 2 iPhone images (points triangulated from the mesh renders alone are dropped)
- `depth_gt/*.png`: ground-truth depth, raycast from the mesh with the final cameras (uint16 mm, 0 = no surface). Median difference to the provided `render_depth`: 0.5 mm
- `gt_mesh.ply`: link to `scans/mesh_aligned_0.05.ply`
- `meta.json`: cameras, counts and checks

All 20 scenes: 5974 images (5218 train, 756 test), 5.6 GB. Checks on 286b55a2bf: SfM reprojection error 0.42 px (median), depth edges line up with the image edges.

The split is written to [splits/](splits) (`<scene>.json`): images sorted by name, every 8th (index % 8 == 0) is held out. This is the native convention of 3DGRUT (`test_split_interval: 8`), gsplat (`test_every=8`) and GOF (`--eval`, `llffhold=8`); all three were checked to load exactly the test images of the split file.

## 3. Training wrappers
```bash
conda activate eval-fusion
python evaluation/methods/run_method.py --method <method> --scene <scene> [--iterations N] [--stages train export mesh]
python evaluation/methods/summarize_runs.py            # completeness + quick PSNR/depth check of all runs
```
| Method | Code | Environment | Training |
|---|---|---|---|
| `3dgrt`, `3dgut` | 3DGRUT | `aria` | `apps/colmap_3dgrt.yaml`, `apps/colmap_3dgut.yaml` (3DGS densification) |
| `3dgrt_mcmc`, `3dgut_mcmc` | 3DGRUT | `aria` | `apps/colmap_3dgrt_mcmc.yaml`, `apps/colmap_3dgut_mcmc.yaml` (MCMC, max. 1M Gaussians) |
| `3dgut_ppisp`, `3dgut_mcmc_ppisp` | 3DGRUT | `aria` | as above + `post_processing.method=ppisp` (separate PPISP report) |
| `2dgs` | gsplat 1.5.3 | `eval-2dgs` | `simple_trainer_2dgs.py` with `--normal-loss --dist-loss` (the 2DGS regularisers, off by default in gsplat) |
| `gof` | GOF | `eval-gof` | `train.py --eval -r 1`, then `extract_mesh.py` (native mesh) |

Shared settings (from `configs/eval.yaml`): prepared images at full resolution of the prepared data (936×696, no further downscaling), held-out split of `splits/` (verified against each loader at export time), 30k iterations, SH degree 3, black background, metric world frame (no world normalization: `dataset.normalize_world_space=false` in 3DGRUT, `--no-normalize-world-space` in gsplat; GOF never normalizes). Otherwise every method keeps its default hyperparameters. Initialization: the SfM points of `sparse/0` for all methods.

`run_method.py` runs three profiled stages (wall-clock time, peak GPU memory of the process tree via NVML, peak RAM as PSS) and writes `results/<scene>/<method>/`:
- `train/`: native output of the method (checkpoint, logs); `logs/<stage>.log`
- `renders/test/*.png`: RGB of the held-out views (`renders_noppisp/test/` additionally for PPISP: without the PPISP module; `renders/test` uses PPISP in its novel-view mode with the learned controller)
- `depth/{train,test}/*.png`: rendered z-depth, uint16 mm, 0 where the accumulated opacity is < 0.5. 3DGRUT and 2DGS: expected (alpha-normalized) depth, GOF: median depth (the only depth the GOF rasterizer outputs). 2DGS additionally writes its median depth to `depth_median/`.
- `normals/test/*.png`: camera-frame normals computed from the depth map with the same code for every method (3DGUT returns no normals), uint16 RGB `(n + 1) / 2 * 65535`, 0 = invalid
- `native_mesh.ply` (GOF), `export_stats.json` (#Gaussians, render FPS on the test views, depth type), `meta.json` (all of the above + timings/memory per stage, model size)

Notes:
- The measured training time includes the start-up of each script (3DGRUT compiles its kernels on the very first run only) and, for gsplat, the evaluation and trajectory video it always renders after the last step (a few seconds).
- With `--iterations` < 30000 (test runs) the start/end iterations of densification and regularisers, the learning-rate decay and the PPISP distillation are scaled by `iterations / 30000`; frequencies are kept.
- The near plane is 0.2 m for gsplat and GOF (defaults); the closest ground-truth depth over all scenes is 0.22 m.
