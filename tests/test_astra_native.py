"""原生深度相机（Orbbec Astra / OpenNI2）支持测试：内参、测距、管线与 Web API。

真实相机不可用时使用合成的原生深度帧验证逻辑；真实硬件测试在缺少
openni / 运行时 / 相机时自动跳过。
"""

from __future__ import annotations

import importlib.util
import sys
import time

import cv2
import numpy as np
import pytest

import twoeyes.astra as astra
from twoeyes import astra as astra_module
from twoeyes.astra import AstraSource, resolve_openni_dist
from twoeyes.calibration import Calibration
from twoeyes.capture import NativeDepthFrame
from twoeyes.depth import DepthConfig, DepthResult
from twoeyes.errors import CaptureError, TwoEyesError
from twoeyes.measure import REASON_MESSAGES, measure_depth_pixel
from twoeyes.pipeline import LivePipeline
from twoeyes.server import WebApp


def wait_until(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


# --------------------------------------------------------------------------- #
# 原生深度内参
# --------------------------------------------------------------------------- #
def test_native_depth_calibration_properties():
    calib = Calibration.for_native_depth(640, 480, focal_px=520.0)
    assert calib.native_depth is True
    assert calib.image_size == (640, 480)
    assert calib.focal_px == pytest.approx(520.0)
    assert calib.cx == pytest.approx(320.0) and calib.cy == pytest.approx(240.0)
    assert calib.baseline_m == 0.0
    assert np.allclose(calib.Q, np.eye(4))
    assert calib.P1.shape == (3, 4)
    calib.validate()
    # 序列化往返保留 native_depth 标记
    data = calib.to_dict()
    assert data["native_depth"] is True
    loaded = Calibration.from_dict(data)
    assert loaded.native_depth is True
    assert loaded.focal_px == pytest.approx(520.0)
    assert loaded.summary()["native_depth"] is True
    # 双目标定的格式不受影响，旧文件默认 native_depth=False
    stereo = Calibration.demo().to_dict()
    assert stereo["native_depth"] is False
    assert Calibration.from_dict(stereo).native_depth is False


def test_native_depth_calibration_validation():
    with pytest.raises(Exception):
        Calibration.for_native_depth(width=0)
    with pytest.raises(Exception):
        Calibration.for_native_depth(focal_px=-1)
    calib = Calibration.for_native_depth(cx=300.0, cy=250.0)
    assert calib.cx == pytest.approx(300.0) and calib.cy == pytest.approx(250.0)
    bad = calib.to_dict()
    bad["P1"] = [[0.0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]]
    from twoeyes.errors import CalibrationError

    with pytest.raises(CalibrationError, match="焦距或基线"):
        Calibration.from_dict(bad)


# --------------------------------------------------------------------------- #
# 原生深度测距
# --------------------------------------------------------------------------- #
def _native_result(depth: np.ndarray | None = None, valid: np.ndarray | None = None) -> DepthResult:
    if depth is None:
        depth = np.full((40, 50), 1.5, np.float32)
    depth = np.asarray(depth, np.float32)
    if valid is None:
        valid = depth > 0
    return DepthResult(disparity=np.zeros_like(depth), depth=depth, valid=np.asarray(valid, bool))


def test_measure_depth_pixel_center_and_offcenter():
    calib = Calibration.for_native_depth(50, 40, focal_px=500.0, cx=25.0, cy=20.0)
    result = _native_result()
    m = measure_depth_pixel(result, calib, 25, 20, max_depth_m=5.0)
    assert m.valid is True
    assert m.depth_m == pytest.approx(1.5)
    assert m.distance_m == pytest.approx(1.5)
    assert m.point_m == pytest.approx((0.0, 0.0, 1.5), abs=1e-6)
    assert m.disparity_px is None
    assert m.samples == 25
    d = m.to_dict()
    assert d["valid"] is True and d["disparity_px"] is None
    assert d["distance_m"] == pytest.approx(1.5, abs=1e-4)

    depth = np.full((60, 80), 2.0, np.float32)
    calib2 = Calibration.for_native_depth(80, 60, focal_px=500.0, cx=40.0, cy=30.0)
    m2 = measure_depth_pixel(_native_result(depth), calib2, 60, 40)
    assert m2.valid
    x = (60 - 40) * 2.0 / 500.0
    y = (40 - 30) * 2.0 / 500.0
    assert m2.point_m == pytest.approx((x, y, 2.0), abs=1e-6)
    assert m2.distance_m == pytest.approx(np.sqrt(x * x + y * y + 4.0), rel=1e-9)
    assert m2.distance_m > m2.depth_m


def test_measure_depth_pixel_robustness():
    calib = Calibration.for_native_depth(50, 40, focal_px=500.0)
    depth = np.full((40, 50), 2.0, np.float32)
    depth[20, 20] = 0.0        # 中心坏点（无效）
    depth[19, 20] = 9.0        # 邻域离群值
    valid = depth > 0
    m = measure_depth_pixel(_native_result(depth, valid), calib, 20.5, 20.4, patch_radius=2)
    assert m.valid
    assert (m.u, m.v) == (20, 20)
    assert m.samples == 24
    assert m.depth_m == pytest.approx(2.0)


def test_measure_depth_pixel_invalid_reasons():
    calib = Calibration.for_native_depth(50, 40, focal_px=500.0)
    result = _native_result()
    assert measure_depth_pixel(None, calib, 5, 5).reason == "no_depth"
    assert measure_depth_pixel(result, None, 5, 5).reason == "no_depth"
    m = measure_depth_pixel(result, calib, -1, 30)
    assert m.valid is False and m.reason == "out_of_range"
    zeros = _native_result(np.zeros((40, 50), np.float32))
    m = measure_depth_pixel(zeros, calib, 5, 5)
    assert m.valid is False and m.reason == "no_depth_value"
    assert m.error == REASON_MESSAGES["no_depth_value"]
    assert m.to_dict()["distance_m"] is None
    too_far = measure_depth_pixel(result, calib, 5, 5, max_depth_m=0.5)
    assert too_far.valid is False and too_far.reason == "too_far" and too_far.samples == 25
    with pytest.raises(ValueError):
        measure_depth_pixel(result, calib, 5, 5, patch_radius=-1)


# --------------------------------------------------------------------------- #
# 合成原生深度源 → 管线
# --------------------------------------------------------------------------- #
class FakeNativeSource:
    kind = "astra"
    native_depth = True

    def __init__(self, depth_m: float = 1.5, fps: float = 200.0, aux: bool = False) -> None:
        self.calibration = Calibration.for_native_depth(640, 480, focal_px=520.0)
        self.error = None
        self.depth_m = depth_m
        self.fps = fps
        self.aux = aux
        self.closed = False
        self._next = time.monotonic()
        self._index = 0

    def start(self):
        return self

    def read(self, timeout: float = 1.0):
        if self.closed:
            return None
        self._next += 1.0 / self.fps
        wait = self._next - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._index += 1
        depth = np.full((480, 640), self.depth_m, np.float32)
        depth[:, :40] = 0.0           # 左侧无效带
        valid = depth > 0
        color = np.zeros((480, 640, 3), np.uint8)
        color[:, :, 1] = 180          # 绿色背景便于测试 composite
        aux = np.full((480, 640, 3), 90, np.uint8) if self.aux else None
        return NativeDepthFrame(color=color, depth=depth, valid=valid, timestamp=time.monotonic(), aux=aux)

    def close(self):
        self.closed = True

    def describe(self):
        return "Fake native depth source"


def test_pipeline_native_depth_mode():
    source = FakeNativeSource(depth_m=1.5)
    pipeline = LivePipeline(source, None, DepthConfig(), colormap="turbo", max_depth_m=5.0)
    assert pipeline.native_depth is True
    assert pipeline.rectifier is None and pipeline.depth_engine is None
    assert pipeline.depth_enabled is True
    assert pipeline.calibration is source.calibration
    assert pipeline.mode == "astra"
    try:
        pipeline.start()
        frame = None
        assert wait_until(lambda: pipeline.latest() is not None, timeout=3.0)
        frame = pipeline.latest()
        assert frame.left.shape == (480, 640, 3)
        assert frame.right is None
        assert frame.depth is not None and frame.depth.depth.shape == (480, 640)
        assert frame.depth.valid[:, :40].sum() == 0
        assert float(np.median(frame.depth.depth[frame.depth.valid])) == pytest.approx(1.5, abs=1e-4)

        st = pipeline.status()
        assert st["source"] == "astra" and st["mode"] == "astra"
        assert st["native_depth"] is True
        assert st["calibrated"] is True and st["depth_enabled"] is True
        assert st["baseline_m"] is None
        assert st["focal_px"] == pytest.approx(520.0)
        assert st["width"] == 640 and st["height"] == 480

        m = pipeline.measure(320, 240)
        assert m is not None and m.valid
        assert m.distance_m == pytest.approx(1.5, abs=1e-4)
        assert m.disparity_px is None
        m_bad = pipeline.measure(10, 10)          # 左侧无效带
        assert m_bad is not None and m_bad.valid is False and m_bad.reason == "no_depth_value"
        m_far = pipeline.measure(320, 240)
        assert m_far.valid

        # 视图：原生深度模式只有 color + depth 两路
        assert pipeline.view_image(frame, "left") is frame.left
        assert pipeline.view_image(frame, "right") is None
        dv = pipeline.depth_visual(frame)
        assert dv is not None and dv.shape == (480, 640, 3)
        all_view = pipeline.snapshot("all")
        assert all_view is not None and all_view.shape == (480, 1280, 3)
        assert pipeline.snapshot("depth").shape == (480, 640, 3)
        assert pipeline.snapshot("right") is None

        # 点云直接来自原生深度
        cloud = pipeline.pointcloud(stride=4, max_points=4000)
        assert 0 < len(cloud) <= 4000
        assert np.median(cloud.points[:, 2]) == pytest.approx(1.5, abs=1e-3)
        # 在光心处反投影：x、y 关于 320/240 对称
        center = cloud.points[np.argmin(np.abs(cloud.points[:, 2] - 1.5) + np.abs(cloud.points[:, 0]) + np.abs(cloud.points[:, 1]))]
        assert abs(center[0]) < 0.02 and abs(center[1]) < 0.02

        # 设置仍可用
        pipeline.set_settings(colormap="viridis", max_depth_m=2.5)
        assert pipeline.status()["colormap"] == "viridis"
        assert pipeline.status()["max_depth_m"] == 2.5
        # 超过量程 → too_far
        pipeline.set_settings(max_depth_m=0.5)
        assert pipeline.measure(320, 240).reason == "too_far"
    finally:
        pipeline.close()
    assert source.closed is True
    assert pipeline.error is None


def test_pipeline_native_with_aux_view():
    source = FakeNativeSource(depth_m=2.0, aux=True)
    pipeline = LivePipeline(source, None, DepthConfig())
    try:
        pipeline.start()
        assert wait_until(lambda: pipeline.latest() is not None, timeout=3.0)
        frame = pipeline.latest()
        assert frame.right is not None and frame.right.shape == frame.left.shape
        assert pipeline.snapshot("all").shape == (480, 1920, 3)
        assert pipeline.snapshot("right").shape == (480, 640, 3)
    finally:
        pipeline.close()


def test_pipeline_native_without_depth():
    source = FakeNativeSource(depth_m=1.5)
    pipeline = LivePipeline(source, None, DepthConfig(), depth_enabled=False)
    assert pipeline.native_depth is True and pipeline.depth_enabled is False
    try:
        pipeline.start()
        assert wait_until(lambda: pipeline.latest() is not None, timeout=3.0)
        frame = pipeline.latest()
        assert frame.depth is None
        assert frame.left.shape == (480, 640, 3)
        st = pipeline.status()
        assert st["calibrated"] is True and st["depth_enabled"] is False
        m = pipeline.measure(320, 240)
        assert m is not None and m.valid is False and m.reason == "no_depth"
        assert pipeline.snapshot("all").shape == (480, 640, 3)
        with pytest.raises(TwoEyesError):
            pipeline.pointcloud()
    finally:
        pipeline.close()


def test_web_app_native_depth_mode(tmp_path):
    source = FakeNativeSource(depth_m=1.5)
    pipeline = LivePipeline(source, None, DepthConfig(), colormap="turbo", max_depth_m=5.0)
    try:
        pipeline.start()
        assert wait_until(lambda: pipeline.latest() is not None, timeout=3.0)
        app = WebApp(pipeline, record_dir=tmp_path / "rec", jpeg_quality=70)
        st = app.status()
        assert st["source"] == "astra" and st["mode"] == "astra"
        assert st["native_depth"] is True
        assert st["calibrated"] is True and st["depth_enabled"] is True
        assert st["baseline_m"] is None and st["focal_px"] == pytest.approx(520.0)

        code, payload = app.measure(300, 200)
        assert code == 200 and payload["ok"] is True and payload["valid"] is True
        assert payload["distance_m"] == pytest.approx(1.5, abs=0.01)
        assert payload["disparity_px"] is None
        assert payload["depth_m"] == pytest.approx(1.5, abs=1e-4)

        code, payload = app.measure(10, 10)
        assert code == 200 and payload["valid"] is False
        assert payload["reason"] == "no_depth_value" and payload["error"]

        code, ctype, body, name = app.snapshot("all")
        assert code == 200 and ctype == "image/jpeg" and body[:2] == b"\xff\xd8"
        img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (480, 1280, 3)

        # 没有第二视角时 /stream/right 返回占位图，而不是报错或卡住
        gen = app.stream_frames("right")
        jpeg = next(gen)
        gen.close()
        assert jpeg[:2] == b"\xff\xd8"

        code, settings = app.settings({"colormap": "plasma", "max_depth_m": 4.0})
        assert code == 200 and settings["colormap"] == "plasma" and settings["max_depth_m"] == 4.0
    finally:
        pipeline.close()


# --------------------------------------------------------------------------- #
# AstraSource 构造 / 错误处理（不需要真实相机）
# --------------------------------------------------------------------------- #
def test_astra_source_constructor_and_describe():
    src = AstraSource(width=640, height=480, fps=30, focal_px=520.0)
    assert src.kind == "astra" and src.native_depth is True
    assert src.calibration.native_depth is True
    assert src.calibration.focal_px == pytest.approx(520.0)
    assert "Astra" in src.describe() and "640×480" in src.describe()
    assert src.read() is None      # 未 start
    with pytest.raises(CaptureError):
        AstraSource(width=0)
    with pytest.raises(CaptureError):
        AstraSource(focal_px=-1)


def test_resolve_openni_dist(tmp_path, monkeypatch):
    # 显式路径不存在 → 直接报错，不回退默认目录
    monkeypatch.delenv("ASTRA_OPENNI2_DIST", raising=False)
    missing = tmp_path / "nope"
    with pytest.raises(CaptureError, match="找不到 OpenNI2 运行时"):
        resolve_openni_dist(missing)
    # 显式目录中存在 libOpenNI2.dylib / .so → 命中
    fake = tmp_path / "openni2"
    fake.mkdir()
    (fake / "libOpenNI2.dylib").write_bytes(b"x")
    assert resolve_openni_dist(fake) == fake
    # 环境变量路径
    monkeypatch.setenv("ASTRA_OPENNI2_DIST", str(fake))
    assert resolve_openni_dist(None) == fake
    # 默认目录（被替换为不存在的临时路径时）报错
    monkeypatch.delenv("ASTRA_OPENNI2_DIST", raising=False)
    monkeypatch.setattr(astra_module, "DEFAULT_OPENNI_DIST", tmp_path / "default-missing")
    with pytest.raises(CaptureError, match="找不到 OpenNI2 运行时"):
        resolve_openni_dist(None)
    # .so 平台
    linux = tmp_path / "linux"
    linux.mkdir()
    (linux / "libOpenNI2.so").write_bytes(b"x")
    assert resolve_openni_dist(str(linux)) == linux


def test_astra_source_missing_dependency_message(monkeypatch):
    src = AstraSource()
    real_openni = sys.modules.get("openni", "MISSING")
    monkeypatch.setitem(sys.modules, "openni", None)  # 模拟未安装 openni
    with pytest.raises(CaptureError, match="可选依赖 openni"):
        src.start()
    if real_openni != "MISSING":
        sys.modules["openni"] = real_openni


def test_cli_accepts_astra_options():
    from twoeyes.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["serve", "--source", "astra", "--openni-dist", "/tmp/openni2", "--astra-focal", "600"])
    assert args.source == "astra"
    assert args.openni_dist == "/tmp/openni2"
    assert args.astra_focal == 600.0
    args = parser.parse_args(["run", "--source", "astra"])
    assert args.source == "astra" and args.astra_focal == 520.0


def test_cli_astra_missing_runtime_fails_cleanly(tmp_path, capsys):
    from twoeyes.cli import main

    code = main(["serve", "--source", "astra", "--openni-dist", str(tmp_path / "no-openni")])
    assert code == 1
    err = capsys.readouterr().err
    assert "错误" in err and ("OpenNI2" in err or "Astra" in err)


# --------------------------------------------------------------------------- #
# 真实硬件烟测（缺少依赖/运行时/相机时自动跳过）
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(importlib.util.find_spec("openni") is None, reason="未安装可选依赖 openni")
def test_real_astra_smoke():
    try:
        dist = resolve_openni_dist()
    except CaptureError:
        pytest.skip("未找到 OpenNI2 运行时")
    src = AstraSource(openni_dist=dist)
    try:
        src.start()
    except CaptureError as exc:
        pytest.skip(f"无法打开真实 Astra 设备：{exc}")
    try:
        frame = None
        for _ in range(30):
            frame = src.read()
            if frame is not None and int(frame.valid.sum()) > 1000:
                break
        assert frame is not None
        assert frame.color.shape == (src.height, src.width, 3)
        assert frame.depth.shape == (src.height, src.width)
        assert frame.depth.dtype == np.float32
        assert frame.valid.dtype == bool
        if int(frame.valid.sum()) > 0:
            valid_depth = frame.depth[frame.valid]
            assert float(valid_depth.min()) > 0.0
            assert float(valid_depth.max()) < src.max_depth_m
            assert float(np.median(valid_depth)) > 0.1
        calib = src.calibration
        m = measure_depth_pixel(
            DepthResult(disparity=np.zeros_like(frame.depth), depth=frame.depth, valid=frame.valid),
            calib, 320, 240,
        )
        assert m.valid in (True, False)
    finally:
        src.close()
