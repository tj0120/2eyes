"""采集源与实时处理管线测试（使用合成演示源，不依赖真实摄像头）。"""

from __future__ import annotations

import time

import numpy as np
import pytest

from twoeyes.capture import (
    CameraConfig,
    CameraSource,
    DemoSource,
    StereoCameraSource,
    create_source,
    list_cameras,
)
from twoeyes.demo import DEMO_BASELINE_M, DEMO_FOCAL_PX, BALL_DEPTH_M, WALL_DEPTH_M, DemoScene
from twoeyes.depth import DepthConfig
from twoeyes.errors import CaptureError, TwoEyesError
from twoeyes.pipeline import LivePipeline


def wait_for_frame(pipeline: LivePipeline, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = pipeline.latest()
        if frame is not None:
            return frame
        if pipeline.error:
            raise AssertionError(f"pipeline error: {pipeline.error}")
        time.sleep(0.02)
    raise AssertionError("等待首帧超时")


def wait_until(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


# --------------------------------------------------------------------------- #
# 采集源
# --------------------------------------------------------------------------- #
def test_demo_source_basic():
    scene = DemoScene(width=320, height=240, focal_px=260.0, baseline_m=0.05, seed=1)
    source = DemoSource(fps=60, scene=scene)
    assert source.kind == "demo"
    assert source.calibration.baseline_m == pytest.approx(0.05)
    assert "合成演示场景" in source.describe()
    source.start()
    frame = source.read(timeout=1.0)
    assert frame is not None
    assert frame.left.shape == frame.right.shape == (240, 320, 3)
    assert frame.sync_ms == 0.0
    assert frame.shape == (320, 240)
    assert frame.left_timestamp == frame.right_timestamp
    source.close()
    assert source.read(timeout=1.0) is None


def test_demo_source_rejects_bad_fps():
    with pytest.raises(CaptureError):
        DemoSource(fps=0)


def test_demo_scene_rejects_tiny_size():
    with pytest.raises(ValueError):
        DemoScene(width=100, height=80)


def test_demo_scene_ground_truth():
    scene = DemoScene()
    assert scene.ground_truth_depth() == {"wall_m": WALL_DEPTH_M, "ball_m": BALL_DEPTH_M}
    left, right = scene.render(0.5)
    assert left.shape == right.shape == (480, 640, 3)
    assert left.dtype == np.uint8
    assert not np.array_equal(left, right)
    # 场景中球体位置随时间变化
    assert scene.ball_center(0.0) != scene.ball_center(1.5)


def test_create_source():
    src = create_source("demo", demo_fps=30)
    assert isinstance(src, DemoSource)
    assert src.fps == 30
    with pytest.raises(CaptureError, match="未知的输入源"):
        create_source("bogus")
    with pytest.raises(CaptureError, match="同一个摄像头索引"):
        StereoCameraSource(0, 0)


def test_camera_source_rejects_bad_backend_without_opening_device():
    source = CameraSource(0, CameraConfig(backend="no-such-backend"))
    with pytest.raises(CaptureError, match="不支持的采集后端"):
        source.start()
    source.close()


def test_list_cameras_empty_range():
    assert list_cameras(max_index=0) == []


# --------------------------------------------------------------------------- #
# 处理管线
# --------------------------------------------------------------------------- #
def test_pipeline_end_to_end(tmp_path):
    source = DemoSource(fps=30)
    calib = source.scene.calibration
    pipeline = LivePipeline(source, calib, DepthConfig(), colormap="turbo", max_depth_m=5.0)
    assert pipeline.mode == "demo"
    assert pipeline.depth_enabled
    try:
        pipeline.start()
        frame = wait_for_frame(pipeline)
        assert frame.index >= 1
        assert frame.left.shape == (480, 640, 3)
        assert frame.right.shape == (480, 640, 3)
        assert frame.depth is not None
        assert frame.depth.depth.shape == (480, 640)
        second = pipeline.wait_next(frame.index, timeout=3.0)
        assert second is not None and second.index > frame.index

        # 等待测速稳定
        assert wait_until(lambda: pipeline.fps > 0, timeout=3.0)
        status = pipeline.status()
        assert status["ok"] is True
        assert status["mode"] == "demo"
        assert status["calibrated"] is True
        assert status["depth_enabled"] is True
        assert status["width"] == 640 and status["height"] == 480
        assert status["baseline_m"] == pytest.approx(DEMO_BASELINE_M, abs=1e-6)
        assert status["focal_px"] == pytest.approx(DEMO_FOCAL_PX, abs=1e-3)
        assert status["colormap"] == "turbo"
        assert status["max_depth_m"] == 5.0
        assert status["frames"] >= 2
        assert status["recording"] is False
        assert status["error"] is None
        assert status["sync_ms"] == 0.0

        # 左上背景墙像素 (120, 80)：球体永远不会经过 → 深度稳定在 1.6 m 附近
        measured = None
        for _ in range(10):
            measured = pipeline.measure(120, 80)
            if measured is not None and measured.valid:
                break
            time.sleep(0.05)
        assert measured is not None and measured.valid
        assert measured.depth_m == pytest.approx(WALL_DEPTH_M, abs=0.1)
        expected_distance = np.sqrt(
            WALL_DEPTH_M ** 2 * (1 + ((120 - 320) / DEMO_FOCAL_PX) ** 2 + ((80 - 240) / DEMO_FOCAL_PX) ** 2)
        )
        assert measured.distance_m == pytest.approx(expected_distance, rel=0.1)
        invalid = pipeline.measure(-5, 10)
        assert invalid is not None and invalid.reason == "out_of_range"

        # 视图与快照
        deepest = pipeline.latest()
        assert pipeline.view_image(deepest, "left") is deepest.left
        assert pipeline.view_image(deepest, "right") is deepest.right
        depth_vis = pipeline.depth_visual(deepest)
        assert depth_vis is not None and depth_vis.shape == (480, 640, 3)
        all_view = pipeline.snapshot("all")
        assert all_view is not None and all_view.shape == (480, 1920, 3)
        assert pipeline.snapshot("depth").shape == (480, 640, 3)
        with pytest.raises(ValueError):
            pipeline.view_image(deepest, "bogus")

        # 设置
        pipeline.set_settings(colormap="viridis", max_depth_m=2.5)
        assert pipeline.status()["colormap"] == "viridis"
        assert pipeline.status()["max_depth_m"] == 2.5
        with pytest.raises(TwoEyesError):
            pipeline.set_settings(colormap="nope")
        with pytest.raises(TwoEyesError):
            pipeline.set_settings(max_depth_m=0.01)
        with pytest.raises(TwoEyesError):
            pipeline.set_settings(max_depth_m="abc")

        # 点云
        cloud = pipeline.pointcloud(stride=4, max_points=3000)
        assert 0 < len(cloud) <= 3000
        assert cloud.points[:, 2].min() > 0.4

        # 录制
        rec_path = tmp_path / "clip.mp4"
        started = pipeline.start_recording(rec_path)
        assert started == rec_path
        assert pipeline.recording is True
        assert pipeline.status()["recording"] is True
        with pytest.raises(TwoEyesError, match="已经在录制中"):
            pipeline.start_recording(tmp_path / "other.mp4")
        last_index = pipeline.latest().index
        for _ in range(4):
            nxt = pipeline.wait_next(last_index, timeout=2.0)
            if nxt is None:
                break
            last_index = nxt.index
        stopped = pipeline.stop_recording()
        assert stopped == rec_path
        assert pipeline.recording is False
        assert pipeline.stop_recording() is None
        assert rec_path.is_file() and rec_path.stat().st_size > 0
    finally:
        pipeline.close()
    assert pipeline.error is None
    assert pipeline.wait_next(pipeline.latest().index, timeout=0.1) is None


def test_pipeline_uncalibrated():
    source = DemoSource(fps=30)
    pipeline = LivePipeline(source, None, DepthConfig())
    assert pipeline.depth_enabled is False
    assert pipeline.mode == "demo"
    try:
        pipeline.start()
        frame = wait_for_frame(pipeline)
        assert frame.depth is None
        assert frame.left.shape == (480, 640, 3)
        status = pipeline.status()
        assert status["calibrated"] is False
        assert status["depth_enabled"] is False
        assert status["baseline_m"] is None
        assert status["focal_px"] is None
        assert status["width"] == 640 and status["height"] == 480
        m = pipeline.measure(320, 240)
        assert m is not None and m.valid is False and m.reason == "no_depth"
        assert pipeline.depth_visual(frame) is None
        assert pipeline.snapshot("depth") is None
        assert pipeline.snapshot("all").shape == (480, 1280, 3)
        with pytest.raises(TwoEyesError):
            pipeline.pointcloud()
    finally:
        pipeline.close()


def test_pipeline_no_depth_flag():
    source = DemoSource(fps=30)
    pipeline = LivePipeline(source, source.scene.calibration, DepthConfig(), depth_enabled=False)
    assert pipeline.depth_enabled is False
    assert pipeline.depth_engine is None
    try:
        pipeline.start()
        frame = wait_for_frame(pipeline)
        assert frame.depth is None
        status = pipeline.status()
        assert status["calibrated"] is True
        assert status["depth_enabled"] is False
        assert pipeline.measure(320, 240).reason == "no_depth"
    finally:
        pipeline.close()


def test_pipeline_constructor_validation():
    source = DemoSource(fps=30)
    calib = source.scene.calibration
    with pytest.raises(TwoEyesError, match="colormap"):
        LivePipeline(source, calib, DepthConfig(), colormap="nope")
    with pytest.raises(TwoEyesError, match="max_depth_m"):
        LivePipeline(source, calib, DepthConfig(), max_depth_m=0)
    with pytest.raises(TwoEyesError):
        LivePipeline(source, calib, DepthConfig(num_disparities=10))


def test_pipeline_recording_requires_frame(tmp_path):
    source = DemoSource(fps=30)
    pipeline = LivePipeline(source, source.scene.calibration, DepthConfig())
    try:
        with pytest.raises(TwoEyesError, match="还没有画面"):
            pipeline.start_recording(tmp_path / "x.mp4")
        with pytest.raises(TwoEyesError):
            pipeline.pointcloud()
    finally:
        pipeline.close()


class _FailingSource:
    kind = "camera"

    def start(self):
        return self

    def read(self, timeout: float = 0.5):
        raise CaptureError("摄像头测试故障")

    def close(self):
        pass


def test_pipeline_reports_source_errors():
    pipeline = LivePipeline(_FailingSource(), None, DepthConfig())
    try:
        pipeline.start()
        assert wait_until(lambda: pipeline.error is not None, timeout=3.0)
        assert "摄像头测试故障" in pipeline.error
        assert pipeline.latest() is None
        assert pipeline.wait_next(timeout=0.1) is None
        assert pipeline.status()["error"] == pipeline.error
        assert pipeline.measure(10, 10) is None
    finally:
        pipeline.close()
