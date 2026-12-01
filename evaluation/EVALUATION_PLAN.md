# Evaluation plan: Gaussian splatting, depth and TSDF fusion on ScanNet++

Goal: compare the novel-view RGB quality, geometry and cost of 3DGRUT against other Gaussian splatting methods, compare DA3 depth with ground-truth depth, and compare TSDF fusion backends on the same depth inputs. All runs use the **iPhone images only**, **undistorted to PINHOLE**, and **without PPISP**. 3DGUT with PPISP is reported separately.

## 0. Data (`/home/stani/projects/scannet/scannetpp`)
20 scenes, each with:
- `scans/mesh_aligned_0.05.ply`: laser-scan ground-truth mesh
- `merge_dslr_iphone/images/iphone/*.jpg`: iPhone RGB, 1920×1440
- `merge_dslr_iphone/render_depth/*.png`: ground-truth depth rendered from the mesh, uint16, iPhone frame names
- `merge_dslr_iphone/colmap/sparse_render_rgb`: COLMAP model with `iphone/*` and `render_rgb/*` images. The iPhone cameras use the OPENCV model with distortion.

Example (286b55a2bf): 196 iPhone images, 159 of them posed in COLMAP and with ground-truth depth. Only these posed frames are used.

## 1. Methods
| Group | Methods |
|---|---|
| RGB / Gaussian splatting | 3DGRT, 3DGUT, 3DGRT + MCMC, 3DGUT + MCMC (3DGRUT), 2DGS (gsplat `simple_trainer_2dgs.py`), Gaussian Opacity Fields (GOF) |
| Separate PPISP report | 3DGUT and 3DGUT + MCMC with PPISP |
| Depth sources | Ground-truth depth (`render_depth`), DA3 depth (`run_da3_inference.py`), depth rendered by each splatting method |
| TSDF fusion | VDBFusion (OpenVDB, `run_tsdf_fusion.py`), Open3D `ScalableTSDFVolume` (CPU), Open3D tensor `VoxelBlockGrid` (CUDA) |
| Native meshes (reference) | 2DGS TSDF mesh, GOF tetrahedra mesh |

## 2. Data preparation (once per scene)
1. **Check the data.**
   - Find out the depth PNG units: likely mm, but confirm by raycasting `mesh_aligned_0.05.ply` from a few iPhone poses and comparing with `render_depth`.
   - Confirm that the COLMAP poses are in the ground-truth mesh frame.
   - Find out whether `render_depth` was rendered with the distorted or the undistorted camera.
2. **Extract the iPhone subset.** Keep only the `iphone/*` images from `sparse_render_rgb` and drop `render_rgb/*`.
3. **Undistort.**
   - Run `colmap image_undistorter` to produce PINHOLE images and `sparse/0` in the standard COLMAP layout. Every method reads this one dataset.
   - Re-render the ground-truth depth from the mesh with the undistorted PINHOLE cameras (Open3D `RaycastingScene`), and save it as float32 `.npy` in metres. Use the raw `render_depth` only as a sanity check.
4. **Make the split.** Hold out every 8th posed iPhone frame (LLFF convention) and save the list to `evaluation/splits/<scene>.json`. Every method reads this file. Held-out frames are never used for training or fusion.
5. **Fix the resolution.** Train and evaluate at one resolution for all methods (e.g. downscale ×2 to 960×720), and resize ground-truth depth to match with nearest-neighbour sampling.
6. **Fix the initialisation.** All methods start from the same `points3D` from COLMAP.

## 3. Shared training settings
- 30k iterations, SH degree 3, the same background colour, seed and GPU (RTX 4090)
- Default densification for each method (or MCMC where named), with the Gaussian cap noted for MCMC variants
- No PPISP, no exposure compensation and no extra depth or normal priors, except each method's built-in regularisers (2DGS and GOF normal/distortion losses)
- One wrapper per method (`evaluation/methods/run_<method>.sh`) that trains and then exports results in this layout:
```
evaluation/results/<scene>/<method>/
  renders/test/*.png                  # RGB at held-out views
  depth/{train,test}/*.npy            # metric depth, document mean vs. median depth
  normals/test/*.npy
  native_mesh.ply                     # if the method has its own mesher
  meta.json                           # train time, peak VRAM, #Gaussians, model size, render FPS
```

## 4. DA3 depth vs. ground truth
- Run `run_da3_inference.py` on the undistorted iPhone images. Keep `align_to_input_ext_scale` on, so the depth is in the COLMAP/metric scale, and keep the `process_res` value fixed.
- Compare at DA3's output resolution. Downsample ground truth with nearest-neighbour sampling and mask out invalid ground-truth pixels (depth 0).
- **Metrics:** AbsRel, SqRel, RMSE, RMSE-log, δ<1.25 / 1.25² / 1.25³.
- **Alignment variants** (report each):
  1. Raw DA3 output (metric after COLMAP scale alignment)
  2. Per-frame median scale alignment
  3. Per-frame least-squares scale and shift alignment
  4. DA3 confidence masked at `conf_thresh_percentile` (also report the share of pixels kept)
- Also run the same depth metrics on the depth rendered by each splatting method at the held-out views, so that DA3 and splatting depth are on one scale.
- **Multi-view consistency:** reproject depth between neighbouring frames and report the median reprojection error.

## 5. TSDF fusion comparison
**Inputs** (training frames only, the same frame list for every input):
- (a) ground-truth depth
- (b) DA3 depth
- (c) depth rendered by each splatting method

**Backends:** VDBFusion, Open3D CPU and Open3D CUDA. All three get exactly the same depth maps, poses and intrinsics, and the same:
- voxel size: 1, 2 and 4 cm
- `sdf_trunc` = 4 × voxel size
- depth range: min 0.1 m, max 5 m
- pixel stride: 1
- colour integration
- marching cubes, then the same cleanup: remove connected components below a fixed size

**Space carving.** VDBFusion uses `space_carving=True` by default and Open3D has no equivalent, so run VDBFusion both with and without it.

**Meshes:** one mesh per (input, backend, voxel size), written to `results/<scene>/fusion/<input>/<backend>_<voxel>.ply`.

**Upper bound:** ground-truth depth + each backend is the best a fusion backend can do. DA3 + backend shows the loss caused by monocular depth.

## 6. Metrics
**RGB (held-out iPhone views):** PSNR, SSIM and LPIPS (VGG, state the version), all computed by one script.

**Mesh** (against `mesh_aligned_0.05.ply`):
- **Preparation:** crop to the ground-truth bounding box, and remove ground-truth surface not visible from any training camera (visibility culling as in the 2DGS and MonoSDF evaluations).
- **Sampling:** 1M points sampled uniformly from each mesh.
- **Metrics:** accuracy, completeness, Chamfer distance, precision/recall/F-score at 2 cm and 5 cm, normal consistency.
- **Statistics:** number of vertices and faces, number of connected components, file size.

**Depth / normals (held-out views):** the depth metrics from §4, and normal angular error (mean and median).

**Cost:**
- **Training:** wall-clock time and peak GPU memory (`torch.cuda.max_memory_allocated`).
- **Tools outside PyTorch:** peak GPU memory from NVML polling at 100 ms.
- **CPU tools (VDBFusion, Open3D CPU):** peak RAM.
- **Stage timings:** fusion time and throughput (frames/s), mesh extraction time.
- **Rendering:** FPS at the evaluation resolution.
- **Model:** number of Gaussians and checkpoint size.
- **Timing protocol:** one GPU with nothing else running, a warm-up pass, and the median ± std of 3 runs.

## 7. PPISP (separate report)
- Train 3DGUT and 3DGUT + MCMC with PPISP, using the same split and settings as above.
- PPISP learns per-image exposure and colour only for training images, so evaluate the held-out views in three ways:
  1. With PPISP disabled (neutral)
  2. With the learned correction of the nearest training frame
  3. With a per-image affine colour fit to ground truth, applied to every method in this table for a fair comparison
- Also report the geometry metrics, to see whether PPISP changes depth or mesh quality.

## 8. Scripts (`aria/evaluation/`)
| Script | Purpose |
|---|---|
| `prepare_scannetpp.py` | iPhone subset, undistortion, ground-truth depth re-rendering, splits |
| `methods/run_<method>.sh` | Training and export for each method |
| `fuse.py` | One interface for VDBFusion, Open3D CPU and Open3D CUDA, using the settings from §5 |
| `eval_rgb.py`, `eval_depth.py`, `eval_mesh.py` | Metrics from §6, writing per-scene JSON |
| `profile.py` | Time, VRAM and RAM logging wrapper |
| `aggregate.py` | CSV → Markdown/LaTeX tables, plots |
| `figures.py` | Side-by-side image and mesh figures |
| `configs/eval.yaml` | Every shared parameter in one place |

## 9. Results format
**Tables** (mean over scenes in the main text, per-scene values in an appendix; best value **bold**, second best underlined):
- **Table 1 (RGB and cost):** method × PSNR, SSIM, LPIPS, train time, peak VRAM, FPS, #Gaussians, model size.
- **Table 2 (splatting geometry):** method × depth metrics, normal error, and mesh metrics for the native mesh and for the best fused mesh.
- **Table 3 (DA3 vs. ground truth):** alignment variant × depth metrics, plus splatting depth rows for comparison.
- **Table 4 (TSDF fusion):** depth input (ground truth / DA3 / splatting) × backend × voxel size against accuracy, completeness, Chamfer, F-score, fusion time, peak memory.
- **Table 5 (PPISP):** 3DGUT and 3DGUT + MCMC, with and without PPISP, under the three evaluation modes.

**Side-by-side figures:**
- **RGB:** for 3–4 held-out views per selected scene, a grid of ground truth | 3DGRT | 3DGUT | 3DGRT + MCMC | 3DGUT + MCMC | 2DGS | GOF, with zoom-in crops (thin structures, reflections, textureless walls) and error maps.
- **Depth:** ground truth | DA3 | splatting depth, with AbsRel error maps.
- **Meshes:** every mesh rendered from the same 2–3 fixed virtual cameras, plus Chamfer-error heatmaps on the meshes. Also a VDBFusion vs. Open3D panel for the same input and voxel size.
- **Plots:** PSNR vs. training time and F-score vs. peak memory (Pareto plots), F-score vs. voxel size for each backend, and PSNR with vs. without PPISP.

## 10. Extra ideas
- Use DA3 depth as supervision or initialisation for 3DGUT + MCMC, and see whether it improves the geometry.
- Mean vs. median rendered depth for fusion.
- Sparse views: train on 25 / 50 / 100 % of the training frames.
- A paired Wilcoxon test across the 20 scenes, to check which differences are significant.
- Fusion scaling: memory and time vs. number of frames. This is where OpenVDB's sparse storage should help.
- Repeat a subset on the Aria `first_floor` recording, to check whether the ranking transfers (no ground-truth mesh there, so only RGB and DA3 vs. fused depth consistency).

## 11. Time budget
Rough estimates for one RTX 4090, assuming about 260 training frames per scene at 960×720. Measure one scene first and scale from it.

| Stage (per scene) | Estimate |
|---|---|
| 3DGUT / 3DGUT + MCMC | ~12 + 15 min |
| 3DGRT / 3DGRT + MCMC | ~25 + 30 min |
| 2DGS (gsplat) | ~15 min |
| GOF training + tetrahedra mesh extraction | ~50 + 40 min |
| 3DGUT and 3DGUT + MCMC with PPISP | ~30 min |
| Exporting renders and depth, DA3 inference | ~30 min |
| **GPU total** | **~4 h** |
| Fusion: 8 depth inputs × 4 backend variants × 3 voxel sizes = 96 meshes | ~2–3 h CPU, overlaps with training |
| Mesh evaluation | ~20 min on 8 cores |

- **All 20 scenes:** about 80 GPU hours, plus about 15 h for timing repeats on 3 scenes.
- **Engineering:** about 60–90 h (environments, scripts, debugging, figures, write-up). Building the GOF environment is the biggest risk.

**Ways to save time:**
- **Fewer scenes:** run the full comparison on 8 scenes instead of 20, which brings GPU time down to about 32 h. Add more scenes only if the per-scene rankings disagree.
- **Drop the 1 cm voxel size** except for the ground-truth depth input. It costs the most fusion time and memory.
- **Timing repeats on a subset only:** do the 3× runs for timing on 3 scenes and a single run everywhere else.
- **Time one scene first:** finish one scene end to end before starting the batch, and replace the estimates above with its measured times.
- **Overlap CPU and GPU work:** run fusion and mesh evaluation of finished scenes on the CPU while the next scene trains on the GPU.

## 12. Order of work
1. Data checks and preparation (§2), run on one scene and checked visually.
2. Method wrappers and export format (§3), dry run on one scene.
3. DA3 inference and depth evaluation (§4).
4. `fuse.py` and the fusion sweep (§5).
5. Metric and profiling scripts (§6), checked on one scene end to end.
6. Full batch over all 20 scenes with frozen configs, then the PPISP runs (§7).
7. Aggregation, tables, figures (§9) and write-up.
