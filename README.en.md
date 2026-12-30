# 2eyes · Open-source Stereo Camera Toolkit

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![OpenCV 4.8+](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8.svg)](https://opencv.org/)

> Turn two ordinary USB webcams into a complete stereo vision pipeline:
> **checkerboard calibration → rectification → SGBM depth → point cloud → click-to-measure → OpenCV window / live Web UI**.
> Pure Python + OpenCV, with a standard-library web server and a built-in synthetic demo scene that needs no hardware.
> v0.2 also supports the original **Orbbec Astra** structured-light camera as a native depth source via OpenNI2 (optional).
> v0.3 adds optional **AI depth models**: Apple **Depth Pro 2** (monocular metric depth), **LingBot-Depth** (depth completion / refinement) and **Lotus** (diffusion-based affine depth, automatically aligned to Depth Pro 2's metric scale).
> v0.4 adds research tooling: `2eyes bench` (accuracy / coverage / latency evaluation), asynchronous depth refinement (slow models no longer throttle the preview), RANSAC-robust affine alignment and tuning knobs. See [docs/ai-depth-models.md](docs/ai-depth-models.md) for principles, measurements and optimisation notes.
> v0.5 adds the **Route Lab** (`2eyes lab`, Web page `/lab`): switch between every depth route and every combination in one UI — live preview, click-to-measure, recording, snapshots, status/latency/refinement progress and clear error states.

![2eyes web UI](docs/screenshot.png)

中文文档见 [README.md](README.md)。

## Features

- **Dual USB capture** — one grab thread per camera, latest-frame pairing, per-pair timestamp delta (`sync_ms`), MJPG support, backend selection.
- **Calibration** — live capture (press `Space`) or offline left/right image folders; `findChessboardCornersSB` with classic fallback, automatic corner-order canonicalization, per-camera and stereo reprojection RMS, estimated baseline, readable JSON output.
- **Rectification** — `stereoRectify(CALIB_ZERO_DISPARITY, alpha=0)` with cached remap tables.
- **Depth** — SGBM (3-way) or BM, median/speckle filtering, invalid-pixel masks, optional WLS filter when `opencv-contrib-python` is installed.
- **Point cloud** — back-projected RGB point cloud with stride / voxel downsampling and depth range filtering, exported as ASCII or binary PLY.
- **Click-to-measure** — median disparity in a pixel neighbourhood → depth Z, 3-D point (X, Y, Z) and Euclidean distance to the camera optical centre.
- **OpenCV live window** — left / right / depth panels, click to measure, cycle colormap, snapshot (PNG), record (MP4).
- **Web live preview** — MJPEG streams + JSON API, click on the left view to measure, change colormap / max depth, start/stop MP4 recording, download snapshots. Front-end has zero external dependencies.
- **Demo source** — synthetic 640×480 stereo scene (textured wall at 1.6 m, moving ball at 0.6 m) with matching built-in calibration.
- **Orbbec Astra native depth (optional)** — reads the 640×480@30fps depth stream and registered color stream of the original Astra over OpenNI2; **no checkerboard calibration and no stereo matching**. `--source astra` plugs straight into the live window, Web UI, click-to-measure, point clouds and recording; the UI switches to a two-panel color + depth layout. See [Orbbec Astra (optional)](#orbbec-astra-native-depth-optional).
- **AI depth models (optional)** — **Apple Depth Pro 2** (`--source mono --mono-model depthpro2-s/b/l/h`): a single RGB camera gives metric depth, focal length is estimated automatically, works on Apple Silicon MPS (~0.07–0.10 s/frame for S on an M4 Pro); weights are under Apple's research-only AMLR licence. **LingBot-Depth** (`--refine lingbot`): completes and refines metric depth from RGB + raw depth (Astra, stereo, demo or mono), default public checkpoint v0.5 (Apache-2.0). **Lotus** (`--source mono --mono-model lotus --align-model depthpro2-s`): diffusion-based affine-invariant depth (a separate project, not Apple's), aligned per frame to Depth Pro 2 as a metric anchor.
- **Evaluation & optimisation (v0.4)** — `2eyes bench` compares backends against sensor reference depth on identical frames (AbsRel, RMSE, δ1, median error, coverage, hole filling, latency, JSON output); asynchronous refinement keeps `--refine lingbot` preview at ~29 fps (blocking version: ~0.45 fps) and isolates refiner errors; RANSAC alignment reduced Lotus→Depth Pro 2 median scale-fit error from 7.3% to 5.5% on a real indoor frame; `--lingbot-level` and `--lotus-res` expose speed/quality trade-offs. Details in [docs/ai-depth-models.md](docs/ai-depth-models.md).
- **Route Lab (v0.5)** — `2eyes lab` serves a dedicated test bench at `http://127.0.0.1:8740/lab` with 10 routes (6 single routes + 4 combinations). Switching stops the old pipeline and loads the new one in a background thread (single active route, camera/GPU exclusive, monotonic frame ids across routes). Each route offers live streams, click-to-measure, colormap/max-depth controls, MP4 recording, snapshots, telemetry (FPS, frames, model, refiner, refined_frames, errors) and restart; unavailable routes are greyed out with the exact reason. See [Route Lab](#route-lab).
- **Tested** — 156 pytest tests covering calibration, depth accuracy, point clouds, measurement, pipeline, HTTP API, CLI, Astra native depth, the AI model integrations, the bench tooling and the Route Lab; GitHub Actions matrix for Python 3.10 / 3.11 / 3.12.

## Install

Requires Python ≥ 3.10, OpenCV ≥ 4.8, NumPy ≥ 1.24.

```bash
git clone https://github.com/tj0120/2eyes.git
cd 2eyes
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # runtime only: pip install -e .
# optional WLS filter (needs contrib): pip install -e ".[wls]"
# optional Orbbec Astra native depth (needs OpenNI2 runtime, see below): pip install -e ".[astra]"
# optional AI depth models: pip install -e ".[depthpro2]" / ".[lotus]" / ".[lingbot]"  (see AI depth models below)
```

## Quick start without hardware

```bash
2eyes serve --source demo      # open http://127.0.0.1:8737/ and click the left view
2eyes run --source demo        # OpenCV window instead of the browser
python examples/demo_depth.py out
```

In the demo scene the ball is 0.60 m away and the wall is 1.60 m away — click and compare.

## Real dual camera in four steps

1. **List devices** — `2eyes devices` (use two identical UVC cameras; add `--fourcc MJPG` if high resolutions drop frames).
2. **Print a checkerboard** — default `--pattern 9x6` means 9×6 *inner* corners (10×7 squares); measure the square size in metres and pass `--square` (default `0.025`).
3. **Calibrate**
   ```bash
   # live: press Space to capture 15–25 varied poses, Enter to finish, Esc to cancel
   2eyes calibrate --live --left 0 --right 1 --pattern 9x6 --square 0.025 --samples 20 -o calibration.json

   # or offline: sorted image names pair up one-to-one
   2eyes calibrate --left-dir captures/left --right-dir captures/right --pattern 9x6 --square 0.025 -o calibration.json
   ```
   Aim for stereo reprojection RMS < 1 px; the reported baseline should be close to the physical distance between the lenses.
4. **Run**
   ```bash
   # OpenCV window: click the left view to measure; q quit, c colormap, d depth, s snapshot, r record
   2eyes run --left 0 --right 1 --calib calibration.json

   # Web UI (http://127.0.0.1:8737/)
   2eyes serve --left 0 --right 1 --calib calibration.json
   ```

## Orbbec Astra native depth (optional)

For the **original Orbbec Astra** (USB `2bc5:0401`, structured-light depth camera labeled "Astra"). It is not a stereo camera: depth is computed inside the device, so no checkerboard calibration or disparity matching is needed.

![2eyes Astra native depth mode](docs/astra-screenshot.png)

```bash
pip install -e ".[astra]"     # openni==2.3.0 binding
# Provide an OpenNI2 runtime directory at ~/.local/share/2eyes/astra/openni2
# (or pass --openni-dist / set ASTRA_OPENNI2_DIST).
2eyes serve --source astra    # Web UI: http://127.0.0.1:8737/  (mode pill: "Astra 原生深度")
2eyes run --source astra      # OpenCV window: COLOR + DEPTH
```

- **Apple Silicon macOS**: Orbbec's official SDK v2 no longer supports the original Astra's legacy OpenNI protocol. Build a patched OpenNI2 arm64 runtime with the community project [2urn/orbbec-astra-apple-silicon](https://github.com/2urn/orbbec-astra-apple-silicon) (`./build.sh` produces `dist/`), then copy `dist/.` to `~/.local/share/2eyes/astra/openni2/`. This was verified on an M4 Pro with a real Astra (640×480 depth + color at ~30 fps).
- **Linux x64 / Windows x64**: the Orbbec OpenNI2 SDK can be used the same way (not tested by this project yet).
- **Intrinsics**: OpenNI2 does not expose factory calibration; 2eyes assumes `fx = fy = 520 px`, principal point at the image centre. Override with `--astra-focal` or pass a native-depth calibration JSON via `--calib`. Z and distance come from the sensor; focal length only affects X/Y and off-axis point-cloud accuracy.
- **LED**: the indicator stays off until a depth stream is started — the light turning on after `--source astra` starts is expected.
- **API differences**: `source`/`mode` are `"astra"`, `native_depth: true`, `baseline_m: null`; `/api/measure` returns the sensor depth directly with `disparity_px: null`; `/api/snapshot?view=all` is a 2-panel color + depth image; the right-view panel is hidden and `/stream/right` returns a placeholder.
- `2eyes devices` still lists only UVC cameras; the Astra does not appear as an AVFoundation/UVC device.
- The IR stream cannot be enabled together with depth on the tested firmware, so no auxiliary "right view" is shown.

## AI depth models (optional)

| Model | Source | Type | CLI | Weights | Licence |
| --- | --- | --- | --- | --- | --- |
| **Apple Depth Pro 2** | [apple-aiml-research/ml-depth-pro-2](https://github.com/apple-aiml-research/ml-depth-pro-2) | Monocular **metric** depth (RGB → metres + focal estimate) | `--source mono --mono-model depthpro2-s\|b\|l\|h` | S 97 MB + focal estimator 94 MB; H+ 3.5 GB | Apple ML Research Model Licence (**research / non-commercial only**) |
| **LingBot-Depth** | [Robbyant/lingbot-depth](https://github.com/Robbyant/lingbot-depth) | **Depth completion / refinement** (RGB + raw depth → metric depth) | `--refine lingbot` (combine with astra / camera / demo / mono) | public v0.5: 1.28 GB (Apache-2.0) | Apache-2.0 |
| **Lotus** | [EnVision-Research/Lotus](https://github.com/EnVision-Research/Lotus) | Diffusion-based monocular depth (**affine-invariant**, not metric) | `--source mono --mono-model lotus --align-model depthpro2-s` | ~5.2 GB (SD2 components) | Apache-2.0 (**not an Apple project**) |

> **LingBot-Depth 2.0**: announced July 2026 with a new LingBot-Vision backbone and 150M RGB-D samples; only the technical report and the LingBot-Vision backbones have been open-sourced, the 2.0 depth checkpoints are **not public yet**. The newest public depth weights are `robbyant/lingbot-depth-pretrain-vitl-14-v0.5` (Feb 2026). 2eyes uses the same `mdm` v2 inference interface; when 2.0 weights appear, point `--lingbot-model` at the HF repo id or a local `model.pt` — no code change needed.
> **Lotus** comes from HKUST(GZ) and collaborators, not Apple; Apple's open models are Depth Pro / Depth Pro 2. 2eyes integrates both: Depth Pro 2 supplies metric depth, Lotus is aligned by least squares (`1/Z ≈ a·pred + b`, `a` may be negative) to the anchor model.

### Depth Pro 2 — monocular metric depth from one camera (no calibration)

```bash
pip install -e ".[depthpro2]"
2eyes serve --source mono --mono-model depthpro2-s     # Web UI http://127.0.0.1:8737/ ("单目深度 AI")
2eyes run   --source mono --mono-model depthpro2-s     # OpenCV window
```

- No checkerboard calibration: the focal length is estimated by the model (`focal_px` in `/api/status`, shown as 焦距 in the UI) and used for point clouds / off-axis distance.
- Weights download on first use (S: 97 MB model + 94 MB focal estimator). Presets: `depthpro2-s/b/l/h` (24M / 97M / 334M / 872M parameters). Device priority CUDA > MPS > CPU. Measured on an M4 Pro (MPS): S ≈ 0.07–0.10 s/frame.
- The UI switches to a two-panel "RGB + depth" layout and hides the second camera / disparity row. The licence of the code and weights is the Apple AMLR licence: research use only; this project does not redistribute the weights.

### LingBot-Depth — completion / refinement

```bash
git clone https://github.com/Robbyant/lingbot-depth.git
pip install --no-deps -e ./lingbot-depth     # its pyproject pins torch==2.6 + CUDA-only xformers

2eyes serve --source astra --refine lingbot                     # Astra raw depth + LingBot
2eyes serve --left 0 --right 1 --calib calibration.json --refine lingbot
2eyes serve --source mono --mono-model depthpro2-s --refine lingbot
```

- Input: RGB + current depth (metres, 0 = hole) + normalised intrinsics; output: completed, cleaned metric depth (default max 8 m, adjustable with `--max-depth`). No recalibration needed.
- Default checkpoint `robbyant/lingbot-depth-pretrain-vitl-14-v0.5` (1.28 GB) is downloaded automatically; `--lingbot-model` accepts an HF repo id or a local `model.pt` / directory (e.g. the sparse-depth `lingbot-depth-postrain-dc-vitl14`, or future 2.0 weights).
- The official code needs xFormers for its nested-tensor attention path (CUDA only). 2eyes automatically calls the equivalent `enable_depth_mask=False` path, which runs on MPS and CPU.
- Measured on an M4 Pro with real Astra frames (640×480): raw depth 47.8% valid → 100% after LingBot-Depth v0.5, with continuous surfaces on glass / dark regions. It is heavy on MPS (~0.4 fps, 2–5 s per frame, depending on `resolution_level`); an NVIDIA GPU is recommended for live use.
- If `HF_HUB_OFFLINE=1` or an unreachable `HF_ENDPOINT` blocks the download, `unset HF_HUB_OFFLINE` (or set `HF_ENDPOINT=https://hf-mirror.com`) and retry, or pass a local file via `--lingbot-model`.

### Lotus — affine monocular depth + metric anchor

```bash
git clone https://github.com/EnVision-Research/Lotus.git
pip install torch torchvision diffusers transformers accelerate safetensors
pip install --no-deps -e /path/to/2eyes

2eyes serve --source mono --mono-model lotus --lotus-repo /path/to/Lotus --align-model depthpro2-s
```

- Verified dependency combination: torch 2.5.1 + torchvision 0.20.1 + diffusers 0.35.2 + transformers 4.57.3 + accelerate 1.10.1. This conflicts with Depth Pro 2's `torch>=2.7`, so use a dedicated environment for Lotus (the anchor model must be importable in the same process).
- MPS: `twoeyes.foundation` sets `PYTORCH_ENABLE_MPS_FALLBACK=1` (some upsample ops are missing on MPS) and retries on CPU on failure.
- Measured on an M4 Pro (MPS, torch 2.5.1): ~13 s first call, then ~4 s/frame; median relative error vs the Depth Pro 2 anchor on an indoor scene ≈ 7% (far glass underestimated more) — usable as a structural/secondary backend, accuracy is scene dependent.
- Lotus cannot give metric distances without an anchor; `--align-model none` produces a clear error.

`/api/status` adds `model`, `refiner` and `refiner_model`. For `--source mono`: `source`/`mode` are `"mono"`, `native_depth: true`, `baseline_m: null`, `calibrated: true` (focal length updated from the model). With `--refine lingbot`, refined depth is metric for measurement/point clouds on all sources.

## Route Lab

![2eyes Route Lab](docs/lab-screenshot.png)

```bash
2eyes lab                         # open http://127.0.0.1:8740/lab
2eyes lab --mono-input demo       # no Astra/UVC: monocular routes use synthetic demo RGB frames
```

Routes: single — `demo` (synthetic stereo SGBM), `stereo` (dual USB SGBM, needs `calibration.json`), `astra` (Orbbec Astra native depth), `depthpro2-s`, `depthpro2-b` (Apple Depth Pro 2 monocular), `lotus+depthpro2-s` (Lotus affine depth aligned to Depth Pro 2-S); combinations — `astra+lingbot`, `stereo+lingbot`, `depthpro2-s+lingbot`, `depthpro2-b+lingbot`. Pick a route in the sidebar; the page shows the active route description, state (loading with elapsed time / running / failed with full error + restart button), live color/IR-less/depth panels (`/stream/left|right|depth`), measurement card, controls, and telemetry.

- `--mono-input auto|camera|astra-color|demo` (default `auto`: use the Astra color stream when the OpenNI runtime is available, otherwise a UVC camera; `demo` = synthetic RGB for hardware-free testing).
- Unavailable routes show why (missing calibration, missing Python packages, etc.); streams stay connected across route switches and the frontend reconnects when a route starts running.
- Measured tips: `astra+lingbot` keeps ~29 fps preview with async LingBot refinement (2–5 s per refined frame); `depthpro2-s+lingbot` shares the MPS GPU between both models, so preview fps drops (~0.5 fps) while LingBot runs; Lotus takes ~15–18 s to load and ~4 s/frame; `depthpro2-s/b` run at ~13 / ~8 fps on demo RGB.
- Options: `--host --port --left --right --calib --width --height --fps --fourcc --openni-dist --lingbot-model --lingbot-level --lotus-repo --lotus-model --mono-input --mono-camera --max-depth --record-dir --jpeg-quality --verbose`.
- For quantitative comparison across routes on reference data use `2eyes bench` (see above and docs/ai-depth-models.md).

## CLI overview

| Command | Purpose |
| --- | --- |
| `2eyes devices` | List usable camera indices (`--json` for scripts) |
| `2eyes calibrate` | Live or offline checkerboard calibration → `calibration.json` |
| `2eyes run` | OpenCV live window with depth, click-to-measure and recording |
| `2eyes serve` | Web live preview (`--host`, `--port 8737`, `--record-dir`, `--jpeg-quality`) |
| `2eyes depth` | Offline image pair → depth PNG + PLY point cloud (`--measure U,V`) |
| `2eyes bench` | Evaluate AI depth backends: accuracy / coverage / latency on a reference dataset (`--data DIR`, optional `--capture N`) |
| `2eyes lab` | Route Lab Web UI: switch and test every single route and combination (default `http://127.0.0.1:8740/lab`) |

Shared options: `--source {camera,demo,astra,mono}`, `--left/--right`, `--calib`, `--width/--height/--fps`, `--fourcc`, `--backend`, `--matcher {sgbm,bm}`, `--num-disparities`, `--block-size`, `--max-depth`, `--min-depth`, `--colormap`, `--wls`, `--no-depth`; Astra-only: `--openni-dist`, `--astra-focal`; AI models: `--mono-model`, `--align-model`, `--lotus-repo`, `--lotus-model`, `--refine {none,lingbot}`, `--lingbot-model`, `--lingbot-level`, `--lotus-res`. `bench` options: `--data`, `--capture`, `--models`, `--anchor`, `--max-frames`, `--focal`, `--min-depth`, `--max-depth`, `--json`, `--no-warmup`. Run `2eyes <command> --help` for details.

## Web API

| Method | Path | Description |
| --- | --- | --- |
| GET | `/` | Single-page UI |
| GET | `/stream/left\|right\|depth` | MJPEG streams |
| GET | `/api/status` | Mode, calibration, resolution, FPS, baseline, depth settings, recording state, errors |
| GET | `/api/measure?u=320&v=240` | Measure distance at a pixel of the rectified left image |
| POST | `/api/settings` | `{"colormap": "viridis"}` and/or `{"max_depth_m": 4.0}` |
| POST | `/api/record` | `{"action": "start"}` / `{"action": "stop"}` |
| GET | `/api/snapshot?view=left\|right\|depth\|all` | JPEG download |
| GET | `/healthz` | Health check |

The server binds to `127.0.0.1` by default and has **no authentication** — do not expose it to the public internet.

## Python API

```python
from twoeyes.calibration import Calibration
from twoeyes.rectify import StereoRectifier
from twoeyes.depth import StereoDepth, DepthConfig
from twoeyes.measure import measure_pixel
from twoeyes.cloud import depth_to_pointcloud

calib = Calibration.load("calibration.json")
left_r, right_r = StereoRectifier(calib).rectify(left_bgr, right_bgr)
result = StereoDepth(calib, DepthConfig(max_depth_m=5.0)).compute(left_r, right_r)
m = measure_pixel(result, calib, 320, 240)       # distance in metres
cloud = depth_to_pointcloud(result, left_r, calib, stride=2)
cloud.write_ply("cloud.ply")
```

## How it works

`depth = f_x · B / d`, where `f_x` is the rectified focal length in pixels, `B` the baseline in metres and `d` the horizontal disparity. A disparity error of one pixel maps to a depth error of roughly `Z² / (f_x · B)`; larger baseline, longer focal length and closer targets give better accuracy. The closest measurable depth is about `f_x · B / (num_disparities - 1)`.

## Project layout

```
src/twoeyes/   calibration, capture, rectify, depth, cloud, measure, pipeline, viewer, server, demo, astra, foundation, benchmark, lab, cli
src/twoeyes/static/  index.html, style.css, app.js
tests/         pytest suite
examples/      demo_depth.py, live_dual_camera.py
docs/          screenshot.png, astra-screenshot.png, mono-screenshot.png, lab-screenshot.png, ai-depth-models.md
```

## Testing

```bash
pytest -q        # 156 tests; synthetic data and fakes, no camera/GPU required (heavy model tests auto-skip)
```

## Known limitations

- Two ordinary UVC cameras are **not hardware-synchronised**; moving objects can cause depth errors (check `sync_ms`).
- Depth quality depends on texture, lighting and baseline; textureless regions produce holes and edges may have flying pixels.
- Uncalibrated cameras show video only (no depth/measurement); the demo source uses synthetic calibration.
- WLS filtering requires `opencv-contrib-python`.
- The Astra native-depth mode was verified only on the original Astra (`2bc5:0401`); it needs the optional `openni` binding plus an OpenNI2 runtime (community arm64 build on Apple Silicon macOS), uses approximate default intrinsics (`fx=520 px`) and cannot run its IR stream alongside depth.
- AI depth models: weights and heavy dependencies are not bundled and download on first use; **Depth Pro 2 code and weights are under Apple's research-only licence (non-commercial)**; LingBot-Depth is heavy on MPS (~0.4 fps; CUDA recommended) and its **2.0 depth weights are not public yet** (v0.5 is integrated through the same interface); Lotus is not Apple's model, depends on specific diffusers/transformers versions and needs a metric anchor; monocular depth is an estimate and less accurate than calibrated stereo geometry.
- Route Lab runs one route at a time (camera/GPU exclusive); monocular + LingBot combinations share the MPS GPU and can drop preview to ~0.5 fps while refinement runs; Lotus first load ~15–18 s and ~4 s/frame; stereo routes require `calibration.json` and two UVC cameras.
- Alpha stage: no multi-camera arrays, SLAM or object detection yet.

## License

[MIT](LICENSE) © 2026 2eyes contributors. See [CONTRIBUTING.md](CONTRIBUTING.md) to get involved.
