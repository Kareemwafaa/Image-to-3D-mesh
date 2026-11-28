# Benchmark results (raw)

Output of `python -m app.bench report` for the first Kaggle T4 run (2026-11-28). Explained in [benchmark.md](benchmark.md#results).

| Method | Ok | Chamfer ↓ | F@0.05 ↑ | F@0.1 ↑ | F@0.2 ↑ | Normal cons. ↑ | Mask IoU ↑ | PSNR (dB) ↑ | Recon. time (s) | Peak GPU (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| InstantMesh | 30/30 | 0.0701 <sub>[0.0523, 0.0883]</sub> | 0.622 <sub>[0.530, 0.710]</sub> | 0.787 <sub>[0.710, 0.858]</sub> | 0.903 <sub>[0.859, 0.942]</sub> | 0.761 <sub>[0.719, 0.802]</sub> | 0.770 <sub>[0.704, 0.825]</sub> | 15.08 <sub>[13.82, 16.46]</sub> | 3.2 | 2.9 |
| NeuS (classic) | 30/30 | 0.0771 <sub>[0.0614, 0.0943]</sub> | 0.556 <sub>[0.472, 0.635]</sub> | 0.752 <sub>[0.679, 0.821]</sub> | 0.894 <sub>[0.850, 0.932]</sub> | 0.675 <sub>[0.637, 0.712]</sub> | 0.762 <sub>[0.695, 0.819]</sub> | 14.59 <sub>[13.34, 15.88]</sub> | 232.4 | 3.1 |
| InstantMesh, ground-truth views | 30/30 | 0.0167 <sub>[0.0134, 0.0205]</sub> | 0.944 <sub>[0.923, 0.964]</sub> | 0.978 <sub>[0.965, 0.989]</sub> | 0.994 <sub>[0.986, 0.999]</sub> | 0.916 <sub>[0.893, 0.938]</sub> | 0.960 <sub>[0.951, 0.968]</sub> | 22.81 <sub>[22.25, 23.41]</sub> | 3.1 | 2.9 |
| NeuS (classic), ground-truth views | 30/30 | 0.0253 <sub>[0.0198, 0.0322]</sub> | 0.876 <sub>[0.830, 0.911]</sub> | 0.952 <sub>[0.928, 0.971]</sub> | 0.985 <sub>[0.969, 0.997]</sub> | 0.863 <sub>[0.841, 0.885]</sub> | 0.961 <sub>[0.948, 0.970]</sub> | 22.03 <sub>[21.08, 23.00]</sub> | 230.7 | 3.1 |

Mean over objects, 95% bootstrap interval in brackets. Distances are in units of the ground truth's half-size (it fits [-1, 1]³) after similarity alignment; F@τ counts points within τ. Time is the median reconstruction + cleanup time per object; memory is the largest peak PyTorch allocation during reconstruction.
Generating the six Zero123++ views (shared by both methods) took a median 51.0 s.
- Chamfer: InstantMesh better on 18/30 objects (Wilcoxon signed-rank p = 0.08).
- F@0.05: InstantMesh better on 19/30 objects (Wilcoxon signed-rank p = 0.015).
- F@0.1: InstantMesh better on 21/30 objects (Wilcoxon signed-rank p = 0.015).
- F@0.2: InstantMesh better on 11/30 objects (Wilcoxon signed-rank p = 0.77).
- Normal: InstantMesh better on 28/30 objects (Wilcoxon signed-rank p = 2.6e-08).

Setup: 30 GSO objects, input rendered at 10.0° elevation, 75 diffusion steps, NeuS 2500 iterations, 100,000 surface samples per mesh.
