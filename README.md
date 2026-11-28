<div align="center">

<img src="frontend/public/favicon.svg" alt="Tessel logo" width="72">

# Tessel: Image to 3D mesh

**One photo in, a textured 3D mesh out.**
A two-stage generative reconstruction pipeline (multi-view diffusion, then a neural signed distance field)
served by a production-style API, with a web app to drive it.

[![Web app](https://img.shields.io/badge/web%20app-GitHub%20Pages-c8f560?labelColor=0b0e12)](https://kareemwafaa.github.io/Tessel/)

<!-- DEMO VIDEO: save a short recording as docs/media/demo.gif (or drag an .mp4 into a
     GitHub comment and paste the link here), then replace the image below. -->
<img src="docs/media/tessel-landing.png" alt="The Tessel web app: drop a photo to generate a 3D model" width="860">

</div>

## What it does

You upload a photo of a single object. Tessel removes the background, asks a diffusion model to
imagine the object from six new viewpoints, reconstructs a 3D surface from those views, cleans it up
and paints it with a texture projected from the views. The result is a compact, textured mesh you can
open in Blender, Unity or a browser (`.glb`).

```mermaid
flowchart LR
    A[Photo] --> B["Segmentation<br/>U²-Net"]
    B --> C["Multi-view diffusion<br/>Zero123++ v1.2"]
    C -->|6 posed views| E{"Reconstruction"}
    E -->|default| F["InstantMesh<br/>sparse-view LRM + FlexiCubes"]
    E -->|classic| G["NeuS fit<br/>+ marching cubes"]
    F --> H["Cleanup<br/>holes, Taubin, QEM decimation"]
    G --> H
    H --> I["Texture baking<br/>project the 6 views"]
    I --> J[".glb mesh"]
```

## Why it is built this way

A single image does not determine the back of an object, so the problem is ill-posed. Tessel splits
it into two well-posed halves:

1. **Hallucinate, consistently.** Zero123++ (Shi et al., 2023) is Stable Diffusion fine-tuned to
   denoise six views of an object *on one canvas*. Self-attention spans the whole canvas, so the views
   agree with each other, and the cameras are fixed and known, so no pose estimation is needed.
2. **Reconstruct.** Two interchangeable reconstructors turn the six posed views into a surface:
   - **InstantMesh (default, seconds).** A Large Reconstruction Model (Xu et al., 2024): a DINO
     ViT encodes each view together with its camera, a transformer decodes the tokens into a
     *triplane* (three axis-aligned feature planes, a factorised 3D feature volume), and small MLPs
     read an SDF and colour at any point. FlexiCubes extracts the mesh; because that extraction is
     differentiable, the model was trained on rendered depth and normals of its own mesh, which is
     why its surfaces come out smooth. It learned a prior over shapes from ~270k objects, so small
     disagreements between the generated views are averaged away instead of carved into the surface.
   - **NeuS (classic, minutes).** Fits a signed distance function `f(x)` to the six views by
     gradient descent through an *unbiased* volume renderer (Wang et al., 2021):
     `L = L_rgb + 0.5 · L_mask + 0.1 · L_eikonal`. Silhouette loss acts as a soft visual hull and
     the Eikonal term `(‖∇f‖ − 1)²` keeps `f` a true distance field. Marching cubes extracts the mesh.
     Kept as a selectable mode so the two approaches can be compared on the same views.
3. **Clean up.** Floaters are removed, small holes closed, the surface Taubin-smoothed (a low-pass
   filter that does not shrink the object) and simplified with quadric error metrics to ~40k
   triangles, which keeps detail where the surface curves and makes the file about 10x smaller.
4. **Texture.** The mesh is UV-unwrapped (xatlas) and every texel is coloured by projecting it into
   the six views, using a z-buffer for visibility and weighting each view by `max(0, n·d)⁴`, so the
   camera that sees the surface most head-on wins. Unseen texels fall back to the model's colour.

Why InstantMesh became the default, with the theory and the measured problems of the NeuS-only
version, is in [ADR 0010](docs/architecture/adr/0010-instantmesh-texture-baking-cleanup.md).

The full derivations, design trade-offs (why not Gaussian splatting, why not a single feed-forward
network) and references are in [backend/README.md](backend/README.md#the-theory-stage-by-stage).

## System architecture

The pipeline runs inside a production-style job system, built to show how a
GPU service is put together, not just the model:

- **Gateway and workers.** A stateless FastAPI gateway never touches a GPU; it
  validates, rate-limits and enqueues. GPU workers pull jobs from a Redis
  Streams consumer group, so adding GPUs means starting more workers.
- **Reliability.** At-least-once delivery with idempotent consumers: leases
  and reclaim when a worker dies, retries with exponential backoff, a
  dead-letter queue with admin re-drive, per-job timeouts, and
  `Idempotency-Key` on submit. Postgres is the source of truth.
- **API.** Versioned REST, API keys, token-bucket rate limits, live progress
  over Server-Sent Events, RFC 9457 errors.
- **Observability.** Structured logs, Prometheus metrics with a provisioned
  Grafana dashboard, and OpenTelemetry traces that follow a job from the HTTP
  request, through the queue, into each GPU stage.
- **Two run modes, one code base.** `docker compose up` runs the full stack
  (Postgres, Redis, S3, workers, Prometheus, Grafana, Jaeger); `python -m app.lite`
  runs it all in one process on a free notebook GPU.

![One job traced across the gateway, the queue and a worker](docs/media/jaeger-trace.png)

Diagrams, the failure-handling table and nine design decision records are in
[docs/architecture/](docs/architecture/README.md). CI runs the unit tests,
integration tests against real Postgres, Redis and S3, and a Docker Compose
smoke test on every pull request.

## Results

> The pipeline has been verified end to end on CPU with synthetic scenes (see `backend/tests/`).
> GPU results go here after the first runs on a T4.

| Input | Six generated views | Mesh | Time on a T4 |
| --- | --- | --- | --- |
| *add a photo* | *add `views.png`* | *add a render or GIF* | *mm:ss* |

### Accuracy benchmark

How close do the meshes come to the real object? Both reconstruction methods are scored on 30
objects from **Google Scanned Objects** (real household items scanned by Google Research, CC BY 4.0):
one rendered photo in, the mesh compared with the scan after similarity alignment, using Chamfer
distance, F-score, normal consistency, silhouette IoU and PSNR in novel views, plus time and peak GPU
memory, with bootstrap confidence intervals and a paired Wilcoxon test. An "oracle views" run (perfect
views instead of Zero123++'s) separates the diffusion model's error from the reconstructor's.

<img src="docs/media/benchmark-chart.svg" alt="Benchmark chart: F-score, Chamfer distance and reconstruction time for InstantMesh and NeuS, with Zero123++ views and with ground-truth views" width="860">

| Method (30 objects, Kaggle T4) | Chamfer ↓ | F@0.1 ↑ | Normal cons. ↑ | Recon. time | Peak GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| **InstantMesh** (default) | **0.070** | **0.787** | **0.761** | **3.2 s** | 2.9 GiB |
| NeuS (classic) | 0.077 | 0.752 | 0.675 | 232 s | 3.1 GiB |
| InstantMesh, ground-truth views | 0.017 | 0.978 | 0.916 | 3.1 s | 2.9 GiB |
| NeuS, ground-truth views | 0.025 | 0.952 | 0.863 | 231 s | 3.1 GiB |

What this says, in plain words:

- **InstantMesh is the better default.** It is about **70 times faster** (3 s against 4 minutes) and at
  least as accurate. Its surfaces are clearly smoother and truer: normal consistency is better on
  28 of 30 objects (Wilcoxon p = 2.6·10⁻⁸). It also puts more of the surface within 10% of the right
  place (F@0.1, better on 21 of 30, p = 0.015). At the loosest tolerance (F@0.2) the two are a tie.
- **The bottleneck is the imagined views, not the reconstruction.** Given perfect views of the
  object, InstantMesh gets 97.8% of the surface right (F@0.1) and Chamfer drops 4×. So most of the
  error comes from Zero123++ guessing the unseen sides; a better multi-view model is the biggest lever.
- **Colour is the weakest part.** PSNR in new views is about 15 dB (23 dB with perfect views):
  the shape is mostly right, but colours of the hidden sides are guesses.

Full table with confidence intervals and per-metric tests: [docs/benchmark-results.md](docs/benchmark-results.md).
Protocol and caveats: [docs/benchmark.md](docs/benchmark.md). Run it yourself with
[`notebooks/tessel_benchmark.ipynb`](notebooks/tessel_benchmark.ipynb) on a free T4 (about 5 to 6 hours).

### Known limitations

Best results come from **a single solid object on a plain white background**. From hands-on tests:

| Input | How it does |
| --- | --- |
| Solid objects (mugs, shoes, toys, tools) | Good: right shape and colour |
| Busy backgrounds | Fine, as the background is removed first |
| Thin parts (handles, straps) | Usually kept, sometimes thinner than real |
| Small printed text and logos | Blurry: the generated views are only 320 px each |
| Faces and people | Experimental: the shape is rough and the likeness is weak |
| Glass and see-through objects | Not supported yet: the views have no consistent surface to rebuild |

These come from the multi-view diffusion stage, which was trained mostly on solid, opaque objects.

## Run it

The models need an NVIDIA GPU with roughly 12 GB of memory or more (the free T4 has 15 GB).
Pick one of two ways.

### 1. Free GPU on Colab or Kaggle

Open [`notebooks/tessel_backend.ipynb`](notebooks/tessel_backend.ipynb) in Google Colab or Kaggle,
switch on the T4 GPU (on Kaggle also switch *Internet* on), and *Run all*. The notebook installs the
backend, starts it on the GPU, opens a free Cloudflare tunnel and prints a link to the web app that
is already connected to your GPU.

### 2. Your own NVIDIA GPU (Linux or WSL)

```bash
git clone https://github.com/Kareemwafaa/Tessel && cd Tessel
bash scripts/setup_gpu_env.sh                       # pinned env in /tmp/tessel-env
/tmp/tessel-env/bin/python scripts/serve_public.py --no-tunnel
```

The API is then on `http://127.0.0.1:8000` (interactive docs at `/docs`). Drop `--no-tunnel` to
also get a public URL. Docker and the full multi-service setup are described in
[backend/README.md](backend/README.md#run-it).


### The web app

The frontend (Angular, in [`frontend/`](frontend/)) is a static site hosted on GitHub Pages:
**https://kareemwafaa.github.io/Tessel/**. It can talk to any backend:

- click **Server** in the top-right corner and paste the backend URL, or
- add `?api=<backend URL>` to the page address (this is what the notebook's link does).

The choice is remembered in your browser.

A **Feedback** button lets visitors rate a result and, if they choose, attach their photo and the
model. It goes straight to a private Supabase table with no server to run; see
[docs/feedback.md](docs/feedback.md).

## Repository layout

| Path | What is there |
| --- | --- |
| [`backend/`](backend/) | API gateway, job queue, workers and the reconstruction pipeline, one module per stage |
| [`frontend/`](frontend/) | Tessel, the Angular web app |
| [`notebooks/`](notebooks/) | Colab and Kaggle notebooks: run the backend, or run the accuracy benchmark |
| [`scripts/`](scripts/) | `setup_gpu_env.sh` (pinned environment) and `serve_public.py` (server + tunnel) |
| [`docs/`](docs/) | Architecture, design decisions (ADRs), the benchmark protocol and screenshots |
| [`deploy/`](deploy/), `docker-compose.yml` | The full stack: Prometheus, Grafana and S3 config, smoke test |

## References

- Shi et al., *Zero123++: a Single Image to Consistent Multi-view Diffusion Base Model*, 2023.
- Xu et al., *InstantMesh: Efficient 3D Mesh Generation from a Single Image with Sparse-view Large Reconstruction Models*, 2024.
- Hong et al., *LRM: Large Reconstruction Model for Single Image to 3D*, ICLR 2024.
- Shen et al., *Flexible Isosurface Extraction for Gradient-Based Mesh Optimization* (FlexiCubes), SIGGRAPH 2023.
- Wang et al., *NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction*, NeurIPS 2021.
- Müller et al., *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding*, SIGGRAPH 2022.
- Li et al., *Neuralangelo: High-Fidelity Neural Surface Reconstruction*, CVPR 2023.
- Gropp et al., *Implicit Geometric Regularization for Learning Shapes*, ICML 2020.
- Lorensen & Cline, *Marching Cubes*, SIGGRAPH 1987.
- Taubin, *A Signal Processing Approach to Fair Surface Design*, SIGGRAPH 1995.
- Garland & Heckbert, *Surface Simplification Using Quadric Error Metrics*, SIGGRAPH 1997.
- Downs et al., *Google Scanned Objects: A High-Quality Dataset of 3D Scanned Household Items*, ICRA 2022.
- Knapitsch et al., *Tanks and Temples: Benchmarking Large-Scale Scene Reconstruction* (F-score), SIGGRAPH 2017.
- Qin et al., *U²-Net: Going Deeper with Nested U-Structure for Salient Object Detection*, 2020.
