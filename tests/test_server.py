"""Web 服务测试：真实起一个监听随机端口的 HTTP 服务并验证 API / MJPEG / 静态资源。"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from twoeyes import __version__
from twoeyes.capture import DemoSource
from twoeyes.depth import DepthConfig
from twoeyes.pipeline import LivePipeline
from twoeyes.server import WebApp, attach_pipeline_server


def http_get(url: str, timeout: float = 5.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read()
        return exc.code, dict(exc.headers.items()), body


def http_post_json(url: str, payload, timeout: float = 5.0, raw: bytes | None = None):
    data = raw if raw is not None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


def wait_until(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def env(tmp_path):
    source = DemoSource(fps=30)
    pipeline = LivePipeline(source, source.scene.calibration, DepthConfig(), colormap="turbo", max_depth_m=5.0)
    pipeline.start()
    server, app = attach_pipeline_server(pipeline, "127.0.0.1", 0, record_dir=tmp_path / "recordings", jpeg_quality=75)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    assert wait_until(lambda: pipeline.latest() is not None, timeout=5.0)
    ns = SimpleNamespace(
        base=base, pipeline=pipeline, app=app, server=server, thread=thread,
        record_dir=tmp_path / "recordings", tmp_path=tmp_path,
    )
    try:
        yield ns
    finally:
        server.shutdown()
        server.server_close()
        pipeline.close()
        thread.join(timeout=2.0)


# --------------------------------------------------------------------------- #
# 静态资源
# --------------------------------------------------------------------------- #
def test_index_served(env):
    status, headers, body = http_get(env.base + "/")
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    html = body.decode("utf-8")
    assert "2eyes" in html.lower()
    assert "/static/style.css" in html
    assert "/static/app.js" in html


def test_static_assets_served(env):
    for name, ctype in (("style.css", "text/css"), ("app.js", "javascript")):
        status, headers, body = http_get(f"{env.base}/static/{name}")
        assert status == 200, name
        assert ctype in headers["Content-Type"], name
        assert len(body) > 100
    assert http_get(env.base + "/static/../server.py")[0] == 404
    assert http_get(env.base + "/static/missing.js")[0] == 404


def test_healthz_and_404(env):
    status, _headers, body = http_get(env.base + "/healthz")
    assert status == 200
    assert json.loads(body)["version"] == __version__
    status, _headers, body = http_get(env.base + "/nope")
    assert status == 404
    assert json.loads(body)["ok"] is False
    status, _headers, body = http_get(env.base + "/api/snapshot?view=bogus")
    assert status == 400
    status, _headers, body = http_get(env.base + "/stream/bogus")
    assert status == 404


def test_favicon_no_content(env):
    status, _headers, body = http_get(env.base + "/favicon.ico")
    assert status == 204 and body == b""


# --------------------------------------------------------------------------- #
# 状态与测距
# --------------------------------------------------------------------------- #
def test_api_status(env):
    status, headers, body = http_get(env.base + "/api/status")
    assert status == 200
    assert headers["Content-Type"].startswith("application/json")
    data = json.loads(body)
    assert data["ok"] is True
    assert data["version"] == __version__
    assert data["mode"] == "demo"
    assert data["source"] == "demo"
    assert data["calibrated"] is True
    assert data["depth_enabled"] is True
    assert data["width"] == 640 and data["height"] == 480
    assert data["baseline_m"] == pytest.approx(0.06)
    assert data["focal_px"] == pytest.approx(520.0)
    assert data["colormap"] == "turbo"
    assert data["max_depth_m"] == 5.0
    assert data["recording"] is False
    assert data["error"] is None
    assert data["frames"] >= 1
    assert data["fps"] >= 0


def test_api_measure_valid(env):
    # (120, 80) 在合成场景中始终是 1.6 m 远的背景墙
    deadline = time.monotonic() + 5.0
    data = None
    while time.monotonic() < deadline:
        status, _headers, body = http_get(env.base + "/api/measure?u=120&v=80")
        assert status == 200
        data = json.loads(body)
        if data.get("valid"):
            break
        time.sleep(0.05)
    assert data is not None and data["ok"] is True
    assert data["valid"] is True
    assert data["u"] == 120 and data["v"] == 80
    assert data["depth_m"] == pytest.approx(1.6, abs=0.1)
    expected = 1.6 * float(np.sqrt(1 + ((120 - 320) / 520.0) ** 2 + ((80 - 240) / 520.0) ** 2))
    assert data["distance_m"] == pytest.approx(expected, rel=0.1)
    assert data["disparity_px"] == pytest.approx(19.5, abs=1.5)
    assert set(data["point"].keys()) == {"x", "y", "z"}
    assert data["samples"] > 0
    assert data["reason"] is None and data["error"] is None


def test_api_measure_invalid_and_bad_params(env):
    status, _headers, body = http_get(env.base + "/api/measure?u=abc&v=10")
    assert status == 400 and json.loads(body)["ok"] is False
    status, _headers, body = http_get(env.base + "/api/measure")
    assert status == 400
    status, _headers, body = http_get(env.base + "/api/measure?u=nan&v=10")
    assert status == 400
    status, _headers, body = http_get(env.base + "/api/measure?u=9999&v=10")
    assert status == 200
    data = json.loads(body)
    assert data["ok"] is True and data["valid"] is False
    assert data["reason"] == "out_of_range"
    assert data["error"]
    assert data["distance_m"] is None and data["point"] is None


def test_api_measure_too_far(env):
    http_post_json(env.base + "/api/settings", {"max_depth_m": 0.5})
    try:
        status, _headers, body = http_get(env.base + "/api/measure?u=120&v=80")
        assert status == 200
        data = json.loads(body)
        if data["valid"]:
            # 极少数情况下首帧尚未稳定，重试一次
            time.sleep(0.2)
            status, _headers, body = http_get(env.base + "/api/measure?u=120&v=80")
            data = json.loads(body)
        assert data["valid"] is False
        assert data["reason"] == "too_far"
    finally:
        http_post_json(env.base + "/api/settings", {"max_depth_m": 5.0})


# --------------------------------------------------------------------------- #
# 快照 / 流
# --------------------------------------------------------------------------- #
def test_snapshot_depth_and_all(env):
    status, headers, body = http_get(env.base + "/api/snapshot?view=depth")
    assert status == 200
    assert headers["Content-Type"] == "image/jpeg"
    assert "attachment" in headers.get("Content-Disposition", "")
    assert body[:2] == b"\xff\xd8"
    depth_img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    assert depth_img is not None and depth_img.shape == (480, 640, 3)

    status, _headers, body = http_get(env.base + "/api/snapshot?view=all")
    assert status == 200
    all_img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    assert all_img is not None and all_img.shape == (480, 1920, 3)

    for view in ("left", "right"):
        status, _headers, body = http_get(f"{env.base}/api/snapshot?view={view}")
        assert status == 200 and body[:2] == b"\xff\xd8"


def test_mjpeg_streams(env):
    for view in ("left", "right", "depth"):
        resp = urllib.request.urlopen(f"{env.base}/stream/{view}", timeout=5.0)
        try:
            assert resp.status == 200
            assert resp.headers["Content-Type"].startswith("multipart/x-mixed-replace")
            assert "boundary=frame" in resp.headers["Content-Type"]
            data = b""
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                chunk = resp.read(4096)
                if not chunk:
                    break
                data += chunk
                if b"--frame" in data and b"Content-Type: image/jpeg" in data and b"\xff\xd8" in data:
                    break
            assert b"--frame\r\n" in data, view
            assert b"Content-Type: image/jpeg" in data
            assert b"\xff\xd8" in data
        finally:
            resp.close()


def test_head_request(env):
    request = urllib.request.Request(env.base + "/api/status", method="HEAD")
    with urllib.request.urlopen(request, timeout=5.0) as resp:
        assert resp.status == 200
        assert resp.headers["Content-Type"].startswith("application/json")
        assert resp.read() == b""


# --------------------------------------------------------------------------- #
# 设置
# --------------------------------------------------------------------------- #
def test_settings_update(env):
    status, _headers, body = http_post_json(env.base + "/api/settings", {"colormap": "viridis", "max_depth_m": 3.5})
    assert status == 200
    data = json.loads(body)
    assert data["ok"] is True
    assert data["colormap"] == "viridis"
    assert data["max_depth_m"] == 3.5
    st = json.loads(http_get(env.base + "/api/status")[2])
    assert st["colormap"] == "viridis" and st["max_depth_m"] == 3.5
    # 深度视图使用新的 colormap，能够正常出图
    status, _headers, body = http_get(env.base + "/api/snapshot?view=depth")
    assert status == 200 and body[:2] == b"\xff\xd8"

    for payload, expected in (
        ({"colormap": "bogus"}, 400),
        ({"max_depth_m": 0.01}, 400),
        ({"max_depth_m": "abc"}, 400),
        ({"max_depth_m": True}, 400),
        ({}, 400),
        ([1, 2, 3], 400),
    ):
        status, _headers, body = http_post_json(env.base + "/api/settings", payload)
        assert status == expected, payload
        assert json.loads(body)["ok"] is False


def test_post_invalid_json(env):
    status, _headers, body = http_post_json(env.base + "/api/settings", None, raw=b"{not json")
    assert status == 400
    assert json.loads(body)["ok"] is False
    status, _headers, body = http_post_json(env.base + "/api/unknown", {})
    assert status == 404


# --------------------------------------------------------------------------- #
# 录像
# --------------------------------------------------------------------------- #
def test_record_start_stop(env):
    status, _headers, body = http_post_json(env.base + "/api/record", {"action": "start"})
    assert status == 200
    data = json.loads(body)
    assert data["ok"] is True and data["recording"] is True
    path = data["path"]
    assert path.endswith(".mp4") and str(env.record_dir) in path
    # 再次 start 幂等
    status, _headers, body = http_post_json(env.base + "/api/record", {"action": "start"})
    assert status == 200 and json.loads(body)["path"] == path
    st = json.loads(http_get(env.base + "/api/status")[2])
    assert st["recording"] is True and st["record_path"] == path

    first = env.pipeline.latest().index
    assert wait_until(lambda: env.pipeline.latest().index >= first + 4, timeout=4.0)
    status, _headers, body = http_post_json(env.base + "/api/record", {"action": "stop"})
    assert status == 200
    data = json.loads(body)
    assert data["ok"] is True and data["recording"] is False
    assert data["path"] == path
    assert data["elapsed_s"] >= 0
    import os
    assert os.path.isfile(path) and os.path.getsize(path) > 0
    st = json.loads(http_get(env.base + "/api/status")[2])
    assert st["recording"] is False
    # 再次 stop 幂等
    status, _headers, body = http_post_json(env.base + "/api/record", {"action": "stop"})
    assert status == 200 and json.loads(body)["recording"] is False and json.loads(body)["path"] is None
    # 非法 action
    status, _headers, body = http_post_json(env.base + "/api/record", {"action": "pause"})
    assert status == 400


# --------------------------------------------------------------------------- #
# 未标定 / 无深度
# --------------------------------------------------------------------------- #
def test_web_app_without_depth(tmp_path):
    source = DemoSource(fps=30)
    pipeline = LivePipeline(source, None, DepthConfig())
    try:
        pipeline.start()
        assert wait_until(lambda: pipeline.latest() is not None, timeout=5.0)
        app = WebApp(pipeline, record_dir=tmp_path / "r", jpeg_quality=70)
        status = app.status()
        assert status["calibrated"] is False
        assert status["depth_enabled"] is False
        assert status["baseline_m"] is None
        code, payload = app.measure(320, 240)
        assert code == 409 and payload["ok"] is False
        code, ctype, body, _name = app.snapshot("depth")
        assert code == 200 and ctype == "image/jpeg" and body[:2] == b"\xff\xd8"
        img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (480, 640, 3)
        code, ctype, body, _name = app.snapshot("all")
        assert code == 200
        img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (480, 1280, 3)
        # 深度流返回占位图而不是卡住
        gen = app.stream_frames("depth")
        jpeg = next(gen)
        assert jpeg[:2] == b"\xff\xd8"
        gen.close()
    finally:
        pipeline.close()
