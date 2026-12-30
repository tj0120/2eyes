"""路线测试台（Route Lab）测试：路线表、切换/失败/恢复、代理接口与 HTTP 端点。"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import cv2
import numpy as np
import pytest

from twoeyes.capture import NativeDepthFrame
from twoeyes.demo import DemoScene
from twoeyes.depth import DepthConfig
from twoeyes.errors import TwoEyesError
from twoeyes.foundation import FoundationPrediction, MonocularSource
from twoeyes.lab import (
    DemoColorCamera,
    LabConfig,
    RouteLab,
    RouteSpec,
    _resolve_mono_input,
    default_routes,
)
from twoeyes.pipeline import LivePipeline
from twoeyes.server import TwoEyesHTTPServer, WebApp


def wait_until(condition, timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


# --------------------------------------------------------------------------- #
# 默认路线表
# --------------------------------------------------------------------------- #
def test_default_routes_listing(tmp_path):
    cfg = LabConfig(calib=str(tmp_path / "missing-calib.json"), mono_input="demo")
    lab = RouteLab(cfg)
    routes = lab.routes()
    ids = {r["id"] for r in routes}
    assert ids == {
        "demo", "stereo", "astra", "depthpro2-s", "depthpro2-b", "lotus+depthpro2-s",
        "astra+lingbot", "stereo+lingbot", "depthpro2-s+lingbot", "depthpro2-b+lingbot",
    }
    by_id = {r["id"]: r for r in routes}
    for r in routes:
        assert set(r) >= {"id", "name", "group", "description", "requires", "available", "reason"}
        assert isinstance(r["available"], bool)
        if not r["available"]:
            assert r["reason"]
    assert by_id["demo"]["available"] is True and by_id["demo"]["group"] == "single"
    assert by_id["stereo"]["available"] is False
    assert "标定" in by_id["stereo"]["reason"]
    assert by_id["stereo+lingbot"]["available"] is False
    assert by_id["stereo+lingbot"]["group"] == "combo"
    assert by_id["depthpro2-s"]["group"] == "single"
    assert by_id["astra+lingbot"]["group"] == "combo"
    # 单目输入解析为 demo 时，描述中应注明
    assert "合成演示画面" in by_id["depthpro2-s"]["description"]
    pub = lab.public_config()
    assert pub["mono_input"] == "demo" and pub["width"] == 640 and pub["max_depth_m"] == 8.0
    # 与 default_routes 直接调用一致
    assert [r.id for r in default_routes(cfg)] == [r["id"] for r in routes]


def test_mono_input_resolution():
    assert _resolve_mono_input(LabConfig(mono_input="demo")) == "demo"
    assert _resolve_mono_input(LabConfig(mono_input="astra-color")) == "astra-color"
    assert _resolve_mono_input(LabConfig(mono_input="camera")) == "camera"
    assert _resolve_mono_input(LabConfig(mono_input="auto")) in ("astra-color", "camera")
    with pytest.raises(TwoEyesError, match="未知的 --mono-input"):
        _resolve_mono_input(LabConfig(mono_input="bogus"))


def test_select_unknown_and_unavailable(tmp_path):
    lab = RouteLab(LabConfig(calib=str(tmp_path / "missing.json"), mono_input="demo"))
    with pytest.raises(TwoEyesError, match="未知的测试路线"):
        lab.select("does-not-exist")
    with pytest.raises(TwoEyesError, match="不可用"):
        lab.select("stereo")
    assert lab.status()["state"] == "idle"
    assert lab.latest() is None
    assert lab.depth_enabled is False and lab.native_depth is False and lab.calibration is None
    with pytest.raises(TwoEyesError, match="当前没有运行中的路线"):
        lab.set_settings(colormap="viridis")
    lab.close()


# --------------------------------------------------------------------------- #
# 假路线：验证切换 / 失败 / 恢复 / 代理
# --------------------------------------------------------------------------- #
def _build_demo_pipeline() -> LivePipeline:
    scene = DemoScene(width=320, height=240, focal_px=260.0, baseline_m=0.06, seed=3)
    source = _FastDemoSource(scene)
    return LivePipeline(source, scene.calibration, DepthConfig(), colormap="turbo", max_depth_m=5.0)


class _FastDemoSource:
    kind = "demo"
    label = "demo"

    def __init__(self, scene: DemoScene, fps: float = 400.0) -> None:
        self.scene = scene
        self.calibration = scene.calibration
        self.fps = fps
        self.error = None
        self._t0 = time.monotonic()
        self._closed = False
        self._next = self._t0

    def start(self):
        return self

    def read(self, timeout: float = 1.0):
        if self._closed:
            return None
        from twoeyes.capture import StereoFrame

        wait = self._next - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._next = max(self._next + 1.0 / self.fps, time.monotonic())
        left, right = self.scene.render(time.monotonic() - self._t0)
        now = time.monotonic()
        return StereoFrame(left=left, right=right, timestamp=now, sync_ms=0.0, left_timestamp=now, right_timestamp=now)

    def close(self):
        self._closed = True


def _fake_routes(created: list[Any], sources: list[Any]) -> list[RouteSpec]:
    def build_ok():
        pipeline = _build_demo_pipeline()
        created.append(pipeline)
        sources.append(pipeline.source)
        return pipeline

    def build_fail():
        raise TwoEyesError("fake build boom")

    return [
        RouteSpec("fake-ok", "假路线（正常）", "single", "用于测试切换的合成演示路线", requires=("无需硬件",), check=lambda: (True, None), build=build_ok),
        RouteSpec("fake-fail", "假路线（启动失败）", "combo", "构造时抛错", check=lambda: (True, None), build=build_fail),
        RouteSpec("fake-unavailable", "假路线（不可用）", "combo", "缺少假依赖", check=lambda: (False, "缺少依赖 X"), build=build_ok),
    ]


def test_lab_switch_fail_recover(tmp_path):
    created: list[Any] = []
    sources: list[Any] = []
    lab = RouteLab(LabConfig(mono_input="demo"), routes=_fake_routes(created, sources))
    routes = {r["id"]: r for r in lab.routes()}
    assert routes["fake-ok"]["available"] is True
    assert routes["fake-unavailable"]["available"] is False and routes["fake-unavailable"]["reason"] == "缺少依赖 X"
    try:
        st = lab.select("fake-ok")
        assert st["state"] == "loading" and st["route_id"] == "fake-ok"
        assert wait_until(lambda: lab.status()["state"] == "running", timeout=8.0), lab.status()
        assert wait_until(lambda: lab.latest() is not None, timeout=5.0)
        frame = lab.latest()
        assert frame is not None and frame.index >= 1_000_000       # 跨路线全局帧号
        assert frame.left.shape == (240, 320, 3)
        nxt = lab.wait_next(frame.index, timeout=3.0)
        assert nxt is not None and nxt.index > frame.index
        m = lab.measure(160, 120)
        assert m is not None and m.valid
        snap = lab.snapshot("all")
        assert snap is not None and snap.shape[0] == 240 and snap.shape[1] % 320 == 0
        st = lab.status()
        assert st["ok"] is True and st["lab"] is True and st["state"] == "running"
        assert st["route_id"] == "fake-ok" and st["route_name"] == "假路线（正常）"
        assert st["source"] == "demo" and st["mode"] == "demo" and st["depth_enabled"] is True
        assert st["width"] == 320 and st["height"] == 240
        assert lab.depth_enabled is True and lab.native_depth is False and lab.calibration is not None
        assert lab.colormap == "turbo" and lab.max_depth_m == 5.0
        assert lab.error is None
        lab.set_settings(colormap="viridis", max_depth_m=4.0)
        assert lab.status()["colormap"] == "viridis" and lab.max_depth_m == 4.0

        # WebApp 复用（代理）
        app = WebApp(lab, record_dir=tmp_path / "rec", jpeg_quality=70)
        code, payload = app.measure(160, 120)
        assert code == 200 and payload["valid"] is True
        status_code, ctype, body, _name = app.snapshot("all")
        assert status_code == 200 and ctype == "image/jpeg" and body[:2] == b"\xff\xd8"
        assert app.status()["ok"] is True and app.status()["route_id"] == "fake-ok"

        # 切到会失败的路线：旧管线关闭、状态为 error、不留下旧画面
        lab.select("fake-fail")
        assert wait_until(lambda: lab.status()["state"] == "error", timeout=5.0)
        st = lab.status()
        assert "fake build boom" in st["error"] and st["route_id"] == "fake-fail"
        assert lab.latest() is None
        assert wait_until(lambda: sources[0]._closed is True, timeout=3.0)
        assert lab.depth_enabled is False

        # 再切回正常路线：帧号跨越路线继续单调，且可以恢复预览/测距
        lab.select("fake-ok")
        assert wait_until(lambda: lab.status()["state"] == "running", timeout=8.0)
        assert wait_until(lambda: lab.latest() is not None, timeout=5.0)
        frame2 = lab.latest()
        assert frame2 is not None and frame2.index >= 2_000_000
        assert lab.measure(160, 120).valid is True
        assert len(created) == 2
    finally:
        lab.close()
    assert wait_until(lambda: all(s._closed for s in sources), timeout=3.0)


# --------------------------------------------------------------------------- #
# HTTP 端点（真实端口）
# --------------------------------------------------------------------------- #
def _http(url: str, timeout: float = 5.0, method: str = "GET", payload: Any = None, raw: bytes | None = None):
    data = raw if raw is not None else (json.dumps(payload).encode("utf-8") if payload is not None else None)
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


@pytest.fixture
def lab_server(tmp_path):
    created: list[Any] = []
    sources: list[Any] = []
    lab = RouteLab(LabConfig(mono_input="demo"), routes=_fake_routes(created, sources))
    app = WebApp(lab, record_dir=tmp_path / "rec", jpeg_quality=70)
    app.lab = lab
    server = TwoEyesHTTPServer(("127.0.0.1", 0), app)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield base, lab
    finally:
        server.shutdown()
        server.server_close()
        lab.close()
        thread.join(timeout=2.0)


def test_lab_page_and_static_assets(lab_server):
    base, _lab = lab_server
    status, headers, body = _http(base + "/lab")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    html = body.decode("utf-8")
    assert "路线测试台" in html and "/static/lab.css" in html and "/static/lab.js" in html
    for name, ctype in (("lab.css", "text/css"), ("lab.js", "javascript")):
        status, headers, body = _http(f"{base}/static/{name}")
        assert status == 200 and ctype in headers["Content-Type"] and len(body) > 500
    # 主工作台仍可访问
    status, _headers, body = _http(base + "/")
    assert status == 200 and b"2eyes" in body.lower()


def test_lab_http_routes_select_status_streams(lab_server):
    base, lab = lab_server
    status, _headers, body = _http(base + "/api/lab/routes")
    assert status == 200
    data = json.loads(body)
    assert data["ok"] is True and data["config"]["mono_input"] == "demo"
    ids = {r["id"] for r in data["routes"]}
    assert {"fake-ok", "fake-fail", "fake-unavailable"} <= ids
    assert any(r["id"] == "fake-unavailable" and r["available"] is False for r in data["routes"])

    st = json.loads(_http(base + "/api/lab/status")[2])
    assert st["ok"] is True and st["state"] == "idle" and st["route_id"] is None

    # 选择路线（POST）
    status, _headers, body = _http(base + "/api/lab/select", method="POST", payload={"route": "fake-ok"})
    assert status == 200, body[:200]
    data = json.loads(body)
    assert data["ok"] is True and data["route_id"] == "fake-ok" and data["state"] in ("loading", "running")
    assert wait_until(lambda: json.loads(_http(base + "/api/lab/status")[2])["state"] == "running", timeout=8.0)

    st = json.loads(_http(base + "/api/lab/status")[2])
    assert st["ok"] is True and st["state"] == "running" and st["source"] == "demo"
    assert st["lab"] is True and st["route_id"] == "fake-ok" and st["width"] == 320 and st["height"] == 240
    assert st["version"]

    # 等待首帧后测距 / 快照 / 流
    def _valid_measure():
        code, _h, b = _http(base + "/api/measure?u=160&v=120")
        d = json.loads(b)
        return code == 200 and d.get("ok") is True and d.get("valid") is True

    assert wait_until(_valid_measure, timeout=5.0)
    code, _h, body = _http(base + "/api/measure?u=9999&v=10")
    assert code == 200 and json.loads(body)["valid"] is False
    status, headers, body = _http(base + "/api/snapshot?view=all")
    assert status == 200 and headers["Content-Type"] == "image/jpeg" and body[:2] == b"\xff\xd8"
    resp = urllib.request.urlopen(base + "/stream/left", timeout=5.0)
    try:
        assert resp.status == 200
        assert resp.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        chunk = b""
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            piece = resp.read(4096)
            if not piece:
                break
            chunk += piece
            if b"--frame" in chunk and b"\xff\xd8" in chunk:
                break
        assert b"--frame" in chunk and b"Content-Type: image/jpeg" in chunk
    finally:
        resp.close()

    # 错误情况
    code, _h, body = _http(base + "/api/lab/select", method="POST", payload={"route": "nope"})
    assert code == 400 and json.loads(body)["ok"] is False
    code, _h, body = _http(base + "/api/lab/select", method="POST", payload={"route": "fake-unavailable"})
    assert code == 400 and "缺少依赖 X" in json.loads(body)["error"]
    code, _h, body = _http(base + "/api/lab/select", method="POST", payload={})
    assert code == 400
    code, _h, body = _http(base + "/api/lab/select", method="POST", raw=b"{not json")
    assert code == 400

    # 切换到失败路线：状态接口报 error，但页面与路由列表仍可用
    code, _h, _b = _http(base + "/api/lab/select", method="POST", payload={"route": "fake-fail"})
    assert code == 200
    assert wait_until(lambda: json.loads(_http(base + "/api/lab/status")[2])["state"] == "error", timeout=5.0)
    st = json.loads(_http(base + "/api/lab/status")[2])
    assert "fake build boom" in st["error"]


def test_lab_endpoints_absent_on_normal_server(tmp_path):
    source_scene = DemoScene(width=160, height=120, focal_px=130.0, baseline_m=0.06, seed=3)
    src = _FastDemoSource(source_scene, fps=100.0)
    pipeline = LivePipeline(src, source_scene.calibration, DepthConfig(), max_depth_m=5.0)
    pipeline.start()
    app = WebApp(pipeline, record_dir=tmp_path / "r", jpeg_quality=70)
    server = TwoEyesHTTPServer(("127.0.0.1", 0), app)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert _http(base + "/api/lab/routes")[0] == 404
        assert _http(base + "/api/lab/status")[0] == 404
        code, _h, body = _http(base + "/api/lab/select", method="POST", payload={"route": "demo"})
        assert code == 404 and json.loads(body)["ok"] is False
    finally:
        server.shutdown()
        server.server_close()
        pipeline.close()
        thread.join(timeout=2.0)


# --------------------------------------------------------------------------- #
# DemoColorCamera / MonocularSource 对“提供 NativeDepthFrame 的源”的支持
# --------------------------------------------------------------------------- #
def test_demo_color_camera_and_monocular_color_sources():
    cam = DemoColorCamera(width=160, height=120, fps=200.0)
    cam.start()
    out = cam.read(timeout=1.0)
    assert isinstance(out, tuple) and len(out) == 3
    frame = out[0]
    assert frame.shape == (120, 160, 3) and frame.dtype == np.uint8
    cam.close()
    assert cam.read(timeout=1.0) is None

    class FakeMetric:
        kind = "metric"
        model_label = "fake-metric"

        def load(self):
            return self

        def predict(self, color_bgr, focal_px=None):
            return FoundationPrediction(depth=np.full(color_bgr.shape[:2], 1.5, np.float32), focal_px=500.0)

    src = MonocularSource(camera=DemoColorCamera(width=160, height=120, fps=200.0), estimator=FakeMetric(), align_model=None, max_depth_m=8.0)
    src.start()
    out_frame = src.read()
    assert isinstance(out_frame, NativeDepthFrame)
    assert out_frame.color.shape == (120, 160, 3) and out_frame.depth.shape == (120, 160)
    assert float(np.median(out_frame.depth)) == pytest.approx(1.5)
    src.close()

    class NativeLikeCamera:
        """模拟 AstraSource：read 直接返回带 .color 的 NativeDepthFrame。"""

        actual_size = (96, 64)
        actual_fps = 100.0

        def __init__(self):
            self.closed = False

        def start(self):
            return self

        def read(self, timeout: float = 1.0):
            if self.closed:
                return None
            color = np.full((64, 96, 3), 77, np.uint8)
            depth = np.zeros((64, 96), np.float32)
            return NativeDepthFrame(color=color, depth=depth, valid=np.zeros((64, 96), bool), timestamp=time.monotonic())

        def close(self):
            self.closed = True

    cam2 = NativeLikeCamera()
    src2 = MonocularSource(camera=cam2, estimator=FakeMetric(), align_model=None, max_depth_m=8.0)
    src2.start()
    frame2 = src2.read()
    assert frame2 is not None and frame2.color.shape == (64, 96, 3)
    assert frame2.color[0, 0].tolist() == [77, 77, 77]
    assert src2.width == 96 and src2.height == 64
    src2.close()
    assert cam2.closed is True


def test_cli_lab_options():
    from twoeyes.cli import build_parser

    parser = build_parser()
    args = parser.parse_args([
        "lab", "--port", "9001", "--mono-input", "demo", "--lingbot-level", "5",
        "--lotus-repo", "/tmp/Lotus", "--calib", "/tmp/calib.json", "--max-depth", "10",
    ])
    assert args.command == "lab" and args.port == 9001 and args.mono_input == "demo"
    assert args.lingbot_level == 5 and args.lotus_repo == "/tmp/Lotus"
    assert args.calib == "/tmp/calib.json" and args.max_depth == 10.0 and args.host == "127.0.0.1"
    args = parser.parse_args(["lab"])
    assert args.port == 8740 and args.mono_input == "auto" and args.width == 640
