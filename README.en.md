# 2eyes · Open-source Stereo Camera Toolkit

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![OpenCV 4.8+](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8.svg)](https://opencv.org/)

> Turn two ordinary USB webcams into a complete stereo vision pipeline:
> **checkerboard calibration → rectification → SGBM depth → point cloud → click-to-measure → OpenCV window / live Web UI**.
> Pure Python + OpenCV, with a standard-library web server and a built-in synthetic demo scene that needs no hardware.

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
- **Tested** — 103 pytest tests covering calibration, depth accuracy, point clouds, measurement, pipeline, HTTP API and CLI; GitHub Actions matrix for Python 3.10 / 3.11 / 3.12.

## Install

Requires Python ≥ 3.10, OpenCV ≥ 4.8, NumPy ≥ 1.24.

```bash
git clone https://github.com/<your-name>/2eyes.git
cd 2eyes
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # runtime only: pip install -e .
# optional WLS filter (needs contrib): pip install -e ".[wls]"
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

## CLI overview

| Command | Purpose |
| --- | --- |
| `2eyes devices` | List usable camera indices (`--json` for scripts) |
| `2eyes calibrate` | Live or offline checkerboard calibration → `calibration.json` |
| `2eyes run` | OpenCV live window with depth, click-to-measure and recording |
| `2eyes serve` | Web live preview (`--host`, `--port 8737`, `--record-dir`, `--jpeg-quality`) |
| `2eyes depth` | Offline image pair → depth PNG + PLY point cloud (`--measure U,V`) |

Shared options: `--source {camera,demo}`, `--left/--right`, `--calib`, `--width/--height/--fps`, `--fourcc`, `--backend`, `--matcher {sgbm,bm}`, `--num-disparities`, `--block-size`, `--max-depth`, `--min-depth`, `--colormap`, `--wls`, `--no-depth`. Run `2eyes <command> --help` for details.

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
src/twoeyes/   calibration, capture, rectify, depth, cloud, measure, pipeline, viewer, server, demo, cli
src/twoeyes/static/  index.html, style.css, app.js
tests/         pytest suite
examples/      demo_depth.py, live_dual_camera.py
docs/          screenshot.png
```

## Testing

```bash
pytest -q        # 103 tests, synthetic data only — no camera required
```

## Known limitations

- Two ordinary UVC cameras are **not hardware-synchronised**; moving objects can cause depth errors (check `sync_ms`).
- Depth quality depends on texture, lighting and baseline; textureless regions produce holes and edges may have flying pixels.
- Uncalibrated cameras show video only (no depth/measurement); the demo source uses synthetic calibration.
- WLS filtering requires `opencv-contrib-python`.
- Alpha stage: no multi-camera arrays, SLAM or object detection yet.

## License

[MIT](LICENSE) © 2026 2eyes contributors. See [CONTRIBUTING.md](CONTRIBUTING.md) to get involved.
