Scenes (8): 09c1414f1b, 21d970d8de, 286b55a2bf, 40aec5fffa, 5f99900f09, 7831862f02, 9071e139d9, c5439f4607. Timing/memory from fusions that ran alone: 286b55a2bf.

**Table 1: TSDF backends on ground-truth depth** (quality: mean over scenes; time/memory: timing scene)

| Backend, voxel | Acc. [cm] ↓ | Comp. [cm] ↓ | Chamfer [cm] ↓ | F@2cm ↑ | F@5cm ↑ | NC ↑ | Triangles [M] | Integrate [ms/frame] ↓ | Extract [s] ↓ | Total [s] ↓ | Peak RAM [GB] ↓ | Peak GPU [GB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VDBFusion (space carving), 1 cm | 0.73 | 0.72 | 0.73 | 0.973 | 0.996 | 0.952 | 3.50 | 3047.1 | 0.29 | 426.4 | 1.00 | 0.00 |
| VDBFusion, 1 cm | 0.67 | 0.73 | 0.70 | 0.983 | 0.996 | 0.956 | 3.33 | 272.7 | 0.09 | 40.4 | 0.96 | 0.00 |
| Open3D CPU (Scalable), 1 cm | 0.71 | 0.76 | 0.73 | 0.973 | 0.995 | 0.950 | 3.48 | 6.3 | 0.16 | 3.5 | 1.02 | 0.00 |
| Open3D CUDA (VoxelBlockGrid), 1 cm | 0.76 | 0.79 | 0.78 | 0.971 | 0.995 | 0.948 | 3.53 | 0.7 | 0.04 | 2.9 | 0.85 | 2.10 |
| VDBFusion (space carving), 2 cm | 0.97 | 0.80 | 0.89 | 0.939 | 0.985 | 0.935 | 0.91 | 1582.4 | 0.04 | 222.1 | 0.88 | 0.00 |
| VDBFusion, 2 cm | 0.84 | 0.77 | 0.81 | 0.954 | 0.993 | 0.939 | 0.86 | 271.4 | 0.02 | 39.9 | 0.84 | 0.00 |
| Open3D CPU (Scalable), 2 cm | 0.88 | 0.84 | 0.86 | 0.945 | 0.987 | 0.934 | 0.88 | 5.3 | 0.03 | 2.9 | 0.66 | 0.00 |
| Open3D CUDA (VoxelBlockGrid), 2 cm | 0.96 | 0.88 | 0.92 | 0.940 | 0.985 | 0.931 | 0.89 | 0.7 | 0.04 | 2.5 | 0.83 | 2.01 |
| VDBFusion (space carving), 4 cm | 1.47 | 1.11 | 1.29 | 0.877 | 0.955 | 0.908 | 0.23 | 871.7 | 0.01 | 123.2 | 0.85 | 0.00 |
| VDBFusion, 4 cm | 1.38 | 1.02 | 1.20 | 0.883 | 0.962 | 0.906 | 0.23 | 270.5 | 0.01 | 39.7 | 0.84 | 0.00 |
| Open3D CPU (Scalable), 4 cm | 1.29 | 1.11 | 1.20 | 0.883 | 0.960 | 0.908 | 0.22 | 4.2 | 0.01 | 2.6 | 0.62 | 0.00 |
| Open3D CUDA (VoxelBlockGrid), 4 cm | 1.42 | 1.18 | 1.30 | 0.875 | 0.955 | 0.905 | 0.23 | 0.7 | 0.03 | 2.3 | 0.85 | 1.98 |

**F-score at 5 cm ↑ per depth source and backend, 2 cm voxels** (mean over scenes; best source per column in bold)

| Depth source | VDBFusion (space carving) | VDBFusion | Open3D CPU (Scalable) | Open3D CUDA (VoxelBlockGrid) | Mean |
|---|---:|---:|---:|---:|---:|
| Ground-truth depth | **0.985** | **0.993** | **0.987** | **0.985** | **0.988** |
| DA3 | 0.866 | 0.671 | 0.853 | 0.847 | 0.809 |
| DA3 (conf ≥ 6) | 0.885 | 0.848 | 0.871 | 0.867 | 0.868 |
| 3DGRT | 0.415 | 0.177 | 0.413 | 0.399 | 0.351 |
| 3DGUT | 0.470 | 0.235 | 0.475 | 0.462 | 0.411 |
| 3DGRT + MCMC | 0.440 | 0.237 | 0.436 | 0.424 | 0.384 |
| 3DGUT + MCMC | 0.383 | 0.315 | 0.389 | 0.387 | 0.368 |
| 2DGS | 0.267 | 0.167 | 0.268 | 0.266 | 0.242 |
| GOF | 0.462 | 0.397 | 0.470 | 0.463 | 0.448 |

**F-score at 2 cm ↑ per depth source and backend, 2 cm voxels** (mean over scenes; best source per column in bold)

| Depth source | VDBFusion (space carving) | VDBFusion | Open3D CPU (Scalable) | Open3D CUDA (VoxelBlockGrid) | Mean |
|---|---:|---:|---:|---:|---:|
| Ground-truth depth | **0.939** | **0.954** | **0.945** | **0.940** | **0.945** |
| DA3 | 0.590 | 0.435 | 0.570 | 0.560 | 0.539 |
| DA3 (conf ≥ 6) | 0.620 | 0.585 | 0.600 | 0.590 | 0.599 |
| 3DGRT | 0.191 | 0.067 | 0.191 | 0.181 | 0.158 |
| 3DGUT | 0.223 | 0.089 | 0.233 | 0.223 | 0.192 |
| 3DGRT + MCMC | 0.211 | 0.093 | 0.215 | 0.205 | 0.181 |
| 3DGUT + MCMC | 0.166 | 0.116 | 0.178 | 0.175 | 0.159 |
| 2DGS | 0.098 | 0.051 | 0.097 | 0.098 | 0.086 |
| GOF | 0.231 | 0.192 | 0.251 | 0.245 | 0.230 |

**Chamfer distance [cm] ↓ per depth source and backend, 2 cm voxels** (mean over scenes; best source per column in bold)

| Depth source | VDBFusion (space carving) | VDBFusion | Open3D CPU (Scalable) | Open3D CUDA (VoxelBlockGrid) | Mean |
|---|---:|---:|---:|---:|---:|
| Ground-truth depth | **0.89** | **0.81** | **0.86** | **0.92** | **0.87** |
| DA3 | 3.05 | 5.73 | 3.26 | 3.35 | 3.85 |
| DA3 (conf ≥ 6) | 2.99 | 3.47 | 3.31 | 3.35 | 3.28 |
| 3DGRT | 11.79 | 21.29 | 12.54 | 12.93 | 14.64 |
| 3DGUT | 9.67 | 17.78 | 10.27 | 10.76 | 12.12 |
| 3DGRT + MCMC | 11.18 | 17.87 | 12.19 | 12.76 | 13.50 |
| 3DGUT + MCMC | 12.69 | 13.01 | 12.74 | 12.64 | 12.77 |
| 2DGS | 19.09 | 24.40 | 19.98 | 20.04 | 20.88 |
| GOF | 11.07 | 13.14 | 12.26 | 12.34 | 12.21 |

**F-score at 5 cm ↑ per depth source and backend, 4 cm voxels** (mean over scenes; best source per column in bold)

| Depth source | VDBFusion (space carving) | VDBFusion | Open3D CPU (Scalable) | Open3D CUDA (VoxelBlockGrid) | Mean |
|---|---:|---:|---:|---:|---:|
| Ground-truth depth | **0.955** | **0.962** | **0.960** | **0.955** | **0.958** |
| DA3 | 0.848 | 0.665 | 0.837 | 0.832 | 0.796 |
| DA3 (conf ≥ 6) | 0.864 | 0.855 | 0.854 | 0.851 | 0.856 |
| 3DGRT | 0.342 | 0.190 | 0.325 | 0.315 | 0.293 |
| 3DGUT | 0.410 | 0.245 | 0.413 | 0.403 | 0.368 |
| 3DGRT + MCMC | 0.402 | 0.245 | 0.398 | 0.389 | 0.359 |
| 3DGUT + MCMC | 0.371 | 0.306 | 0.390 | 0.388 | 0.364 |
| 2DGS | 0.239 | 0.164 | 0.241 | 0.241 | 0.221 |
| GOF | 0.407 | 0.353 | 0.428 | 0.421 | 0.402 |

**Chamfer distance [cm] ↓ per depth source and backend, 4 cm voxels** (mean over scenes; best source per column in bold)

| Depth source | VDBFusion (space carving) | VDBFusion | Open3D CPU (Scalable) | Open3D CUDA (VoxelBlockGrid) | Mean |
|---|---:|---:|---:|---:|---:|
| Ground-truth depth | **1.29** | **1.20** | **1.20** | **1.30** | **1.25** |
| DA3 | 3.24 | 7.42 | 3.36 | 3.42 | 4.36 |
| DA3 (conf ≥ 6) | 3.18 | 3.42 | 3.40 | 3.48 | 3.37 |
| 3DGRT | 13.24 | 22.48 | 14.10 | 14.38 | 16.05 |
| 3DGUT | 10.79 | 18.92 | 11.00 | 11.27 | 13.00 |
| 3DGRT + MCMC | 12.20 | 19.12 | 12.65 | 13.01 | 14.25 |
| 3DGUT + MCMC | 13.05 | 14.58 | 12.43 | 12.39 | 13.11 |
| 2DGS | 19.97 | 26.15 | 20.77 | 20.75 | 21.91 |
| GOF | 12.17 | 14.47 | 13.11 | 13.16 | 13.23 |

**Table 4: GOF native mesh vs. TSDF fusion of GOF's rendered depth**

| Mesh | Acc. [cm] ↓ | Comp. [cm] ↓ | Chamfer [cm] ↓ | F@2cm ↑ | F@5cm ↑ | NC ↑ |
|---|---:|---:|---:|---:|---:|---:|
| GOF native (marching tetrahedra) | 17.13 | 9.71 | 13.42 | 0.191 | 0.408 | 0.652 |
| GOF depth + VDBFusion (space carving), 2 cm | 12.92 | **9.22** | **11.07** | 0.231 | 0.462 | 0.659 |
| GOF depth + VDBFusion, 2 cm | 16.76 | 9.53 | 13.14 | 0.192 | 0.397 | 0.656 |
| GOF depth + Open3D CPU (Scalable), 2 cm | **12.87** | 11.65 | 12.26 | **0.251** | **0.470** | **0.665** |
| GOF depth + Open3D CUDA (VoxelBlockGrid), 2 cm | 13.22 | 11.47 | 12.34 | 0.245 | 0.463 | 0.662 |

**Table 5: depth maps vs. laser-scan ground truth** (DA3: raw metric output, per-frame median scale, per-frame least-squares scale + shift, confidence ≥ 6)

| Depth | AbsRel ↓ | RMSE [m] ↓ | RMSE log ↓ | δ<1.25 ↑ | δ<1.25² ↑ | Coverage ↑ |
|---|---:|---:|---:|---:|---:|---:|
| DA3 raw (all frames) | 0.027 | 0.144 | 0.065 | 0.982 | 0.993 | 1.000 |
| DA3 median (all frames) | 0.027 | 0.142 | 0.064 | 0.983 | 0.993 | 1.000 |
| DA3 lsq (all frames) | 0.027 | 0.138 | 0.063 | 0.983 | 0.994 | 1.000 |
| DA3 conf (all frames) | 0.020 | 0.082 | 0.044 | 0.991 | 0.996 | 0.873 |
| DA3 raw (test frames) | 0.027 | 0.144 | 0.064 | 0.981 | 0.994 | 1.000 |
| DA3 median (test frames) | 0.026 | 0.141 | 0.062 | 0.984 | 0.994 | 1.000 |
| DA3 lsq (test frames) | 0.025 | 0.137 | 0.061 | 0.985 | 0.994 | 1.000 |
| DA3 conf (test frames) | 0.020 | 0.082 | 0.043 | 0.990 | 0.996 | 0.873 |
| 3DGRT rendered (test frames) | 0.122 | 0.500 | - | 0.798 | - | 0.998 |
| 3DGUT rendered (test frames) | 0.122 | 0.521 | - | 0.859 | - | 0.999 |
| 3DGRT + MCMC rendered (test frames) | 0.113 | 0.430 | - | 0.835 | - | 1.000 |
| 3DGUT + MCMC rendered (test frames) | 0.120 | 0.462 | - | 0.867 | - | 1.000 |
| 2DGS rendered (test frames) | 0.220 | 0.831 | - | 0.652 | - | 1.000 |
| GOF rendered (test frames) | 0.122 | 0.509 | - | 0.821 | - | 0.999 |
