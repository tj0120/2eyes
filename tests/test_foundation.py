"""AI 深度基础模型集成测试：尺度对齐、工厂、依赖报错、单目数据源与 LingBot 增强管线。

重模型（Depth Pro 2 / LingBot-Depth / Lotus）的真实推理测试在没有依赖/权重时自动跳过；
逻辑与管线集成则用假估计器/假相机/假增强器覆盖，保证 CI 无需 GPU 或大权重。
"""

from __future__ import annotations

import importlib.util
import sys
import time

import cv2
import numpy as np
import pytest

from twoeyes.calibration import Calibration
from twoeyes.capture import CameraConfig, NativeDepthFrame
from twoeyes.demo import DemoScene
from twoeyes.depth import DepthConfig
from twoeyes.errors import CaptureError, TwoEyesError
from twoeyes.foundation import (
    DepthPro2Estimator,
    FoundationPrediction,
    LingBotRefiner,
    LotusEstimator,
    MonocularSource,
    align_affine_to_metric,
    create_foundation_model,
)
from twoeyes.pipeline import LivePipeline


def wait_until(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


# --------------------------------------------------------------------------- #
# 仿射深度 → 度量深度对齐
# --------------------------------------------------------------------------- #
def test_align_affine_to_metric_disparity_reference():
    h, w = 40, 60
    true_z = np.linspace(1.0, 5.0, w, dtype=np.float32)[None, :].repeat(h, axis=0)
    true_disp = 1.0 / true_z
    # 任意正尺度 + 偏移后的“视差型”仿射输出
    a_true, b_true = 3.5, 0.7
    rel = (true_disp - b_true) / a_true
    rel = rel.astype(np.float32)
    depth, info = align_affine_to_metric(rel, true_z, is_disparity=True)
    assert depth.shape == true_z.shape
    assert np.allclose(depth, true_z, rtol=1e-3, atol=1e-3)
    assert info["a"] == pytest.approx(a_true, rel=1e-3)
    assert info["b"] == pytest.approx(b_true, rel=1e-3)
    assert info["samples"] > 0


def test_align_affine_to_metric_depth_like_reference_and_mask():
    h, w = 30, 50
    true_z = np.linspace(2.0, 6.0, w, dtype=np.float32)[None, :].repeat(h, axis=0)
    disp_affine = 2.0 * (1.0 / true_z) + 0.5
    rel_depth = (1.0 / disp_affine).astype(np.float32)  # 数值越大越远
    mask = np.ones((h, w), bool)
    mask[:, :5] = False
    ref = true_z.copy()
    ref[0, 0] = 0.0  # 无效参考像素
    rel_depth_with_invalid = rel_depth.copy()
    rel_depth_with_invalid[~mask] = 0
    depth, info = align_affine_to_metric(
        rel_depth_with_invalid, ref, is_disparity=False, mask=mask
    )
    inside = mask[1:]
    assert np.allclose(depth[1:][inside], true_z[1:][inside], rtol=2e-3, atol=2e-3)
    assert info["samples"] <= int(mask.sum())


def test_align_affine_to_metric_errors():
    ref = np.full((10, 10), 2.0, np.float32)
    with pytest.raises(TwoEyesError, match="尺寸不一致"):
        align_affine_to_metric(np.ones((8, 8), np.float32), ref)
    with pytest.raises(TwoEyesError, match="有效参考像素不足"):
        align_affine_to_metric(np.ones((10, 10), np.float32), np.zeros((10, 10), np.float32), min_samples=10)
    with pytest.raises(TwoEyesError, match="缺乏变化"):
        align_affine_to_metric(np.ones((10, 10), np.float32), ref, min_samples=10)


def test_align_affine_robust_ransac_handles_outliers():
    h, w = 60, 80
    z = np.linspace(1.0, 6.0, w, dtype=np.float32)[None, :].repeat(h, axis=0)
    rel = ((1.0 / z - 0.7) / 3.5).astype(np.float32)
    rng = np.random.default_rng(1)
    bad = rng.random((h, w)) < 0.2
    corrupt = rel.copy()
    corrupt[bad] += 2.0                       # 20% 高杠杆离群值
    good = ~bad
    d_robust, info_r = align_affine_to_metric(corrupt, z, is_disparity=True, robust=True)
    d_ols, info_o = align_affine_to_metric(corrupt, z, is_disparity=True, robust=False)
    assert info_r["robust"] is True and info_r["iterations"] > 0
    assert info_o["robust"] is False and info_o["iterations"] == 0
    assert info_r["a"] == pytest.approx(3.5, rel=1e-3)
    assert info_r["b"] == pytest.approx(0.7, abs=1e-3)
    err_r = np.abs(d_robust[good] - z[good]) / z[good]
    err_o = np.abs(d_ols[good] - z[good]) / z[good]
    assert float(np.median(err_r)) < 1e-3
    assert float(np.median(err_r)) < float(np.median(err_o)) * 0.01
    assert info_r["inliers"] >= int(good.sum())
    assert info_r["samples"] == h * w


# --------------------------------------------------------------------------- #
# 工厂与依赖报错
# --------------------------------------------------------------------------- #
def test_create_foundation_model_factory():
    refiner = create_foundation_model("lingbot")
    assert isinstance(refiner, LingBotRefiner)
    assert refiner.name == "lingbot" and refiner.kind == "refine"
    assert "lingbot-depth" in refiner.model_id
    assert refiner.model_label and isinstance(refiner.model_label, str)

    for alias, expected in (
        ("depthpro2-s", "depthpro2-s"), ("depthpro2-b", "depthpro2-b"), ("depthpro2-l", "depthpro2-l"),
        ("depthpro2-h", "depthpro2-h"), ("depthpro2", "depthpro2-s"), ("depthpro", "depthpro2-s"),
        ("depth-pro", "depthpro2-s"), ("s", "depthpro2-s"), ("h", "depthpro2-h"),
    ):
        est = create_foundation_model(alias)
        assert isinstance(est, DepthPro2Estimator)
        assert est.preset == expected and est.kind == "metric"

    lotus = create_foundation_model("lotus")
    assert isinstance(lotus, LotusEstimator)
    assert lotus.kind == "affine" and lotus.name == "lotus"

    with pytest.raises(TwoEyesError, match="未知的深度模型"):
        create_foundation_model("nope")
    with pytest.raises(TwoEyesError, match="未知的 Depth Pro 2 预设"):
        DepthPro2Estimator(preset="depthpro2-xl")


def test_lingbot_refiner_missing_mdm(monkeypatch):
    monkeypatch.setitem(sys.modules, "mdm.model.v2", None)
    monkeypatch.setitem(sys.modules, "mdm", None)
    refiner = LingBotRefiner()
    with pytest.raises(TwoEyesError, match="LingBot-Depth 需要 mdm"):
        refiner.load()


def test_depthpro2_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "depth_pro_2", None)
    est = DepthPro2Estimator()
    with pytest.raises(TwoEyesError, match="Depth Pro 2 需要 depth_pro_2"):
        est.load()


def test_lotus_requires_repo_or_deps(monkeypatch, tmp_path):
    # 用临时 HOME 避免命中本机默认仓库（~/.local/share/2eyes/ai/Lotus），使测试结果与是否安装权重无关
    monkeypatch.delenv("LOTUS_REPO", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    est = LotusEstimator(lotus_repo=None)
    with pytest.raises(TwoEyesError, match=r"Lotus 需要"):
        est.load()
    # 指向一个没有 pipeline.py 的目录也应给出清晰错误（依赖已安装时）
    if importlib.util.find_spec("diffusers") is not None and importlib.util.find_spec("transformers") is not None:
        bad = tmp_path / "not-lotus"
        bad.mkdir()
        with pytest.raises(TwoEyesError, match=r"Lotus 需要|Lotus 仓库目录无效"):
            LotusEstimator(lotus_repo=bad).load()


# --------------------------------------------------------------------------- #
# 假估计器 / 假相机
# --------------------------------------------------------------------------- #
class FakeCamera:
    def __init__(self, width: int = 64, height: int = 48, fps: float = 200.0) -> None:
        self.actual_size = (width, height)
        self.actual_fps = fps
        self.closed = False
        self.started = False
        self._n = 0

    def start(self):
        self.started = True
        return self

    def read(self, timeout: float = 1.0):
        if self.closed:
            return None
        self._n += 1
        frame = np.full((self.actual_size[1], self.actual_size[0], 3), 100, np.uint8)
        frame[:, :, 1] = 150
        return frame, time.monotonic(), self._n

    def close(self):
        self.closed = True


class FakeMetricEstimator:
    kind = "metric"

    def __init__(self, depth: float = 1.5, focal: float | None = 600.0, model_label: str = "fake-metric") -> None:
        self.depth_value = float(depth)
        self.focal = focal
        self.model_label = model_label
        self.loaded = False
        self.calls = 0

    def load(self):
        self.loaded = True
        return self

    def predict(self, color_bgr, focal_px=None):
        self.calls += 1
        depth = np.full(color_bgr.shape[:2], self.depth_value, np.float32)
        return FoundationPrediction(depth=depth, focal_px=self.focal)


class FakeAffineEstimator:
    kind = "affine"
    model_label = "fake-lotus"

    def __init__(self) -> None:
        self.true_z: np.ndarray | None = None
        self.loaded = False

    def load(self):
        self.loaded = True
        return self

    def predict(self, color_bgr, focal_px=None):
        h, w = color_bgr.shape[:2]
        z = np.full((h, w), 2.0, np.float32)
        z[:, w // 2:] = 4.0
        self.true_z = z
        true_disp = 1.0 / z
        rel = (2.0 * true_disp + 3.0).astype(np.float32)  # 任意正尺度 + 偏移
        return FoundationPrediction(depth=rel, focal_px=None, is_disparity=True)


class FakeAnchorEstimator:
    kind = "metric"
    model_label = "fake-anchor"

    def __init__(self, focal: float | None = 600.0) -> None:
        self.focal = focal
        self.true_z: np.ndarray | None = None
        self.loaded = False

    def load(self):
        self.loaded = True
        return self

    def predict(self, color_bgr, focal_px=None):
        h, w = color_bgr.shape[:2]
        z = np.full((h, w), 2.0, np.float32)
        z[:, w // 2:] = 4.0
        self.true_z = z
        return FoundationPrediction(depth=z, focal_px=self.focal)


class FakeRefiner:
    name = "lingbot"
    kind = "refine"
    model_label = "fake-lingbot"

    def __init__(self, fill_value: float = 2.5) -> None:
        self.fill_value = float(fill_value)
        self.loaded = False
        self.calls = 0

    def load(self):
        self.loaded = True
        return self

    def refine(self, color_bgr, depth_m, calibration):
        self.calls += 1
        out = np.array(depth_m, np.float32, copy=True)
        out[~np.isfinite(out) | (out <= 0)] = self.fill_value
        return out


# --------------------------------------------------------------------------- #
# MonocularSource
# --------------------------------------------------------------------------- #
def test_monocular_source_metric_estimator():
    camera = FakeCamera(64, 48)
    estimator = FakeMetricEstimator(depth=1.5, focal=600.0)
    src = MonocularSource(camera=camera, estimator=estimator, model="depthpro2-s", max_depth_m=8.0)
    assert src.kind == "mono" and src.native_depth is True
    src.start()
    assert camera.started and estimator.loaded
    assert src.model_label == "fake-metric"
    frame = src.read()
    assert isinstance(frame, NativeDepthFrame)
    assert frame.color.shape == (48, 64, 3)
    assert frame.depth.shape == (48, 64) and frame.depth.dtype == np.float32
    assert frame.valid.all()
    assert float(np.median(frame.depth)) == pytest.approx(1.5)
    assert src.calibration.focal_px == pytest.approx(600.0)
    assert src.calibration.P1[0, 2] == pytest.approx(32.0) and src.calibration.P1[1, 2] == pytest.approx(24.0)
    assert src.calibration.native_depth is True
    assert "单目深度 AI" in src.describe() and "fake-metric" in src.describe()
    src.close()
    assert camera.closed and src.read() is None


def test_monocular_source_depth_clipping():
    camera = FakeCamera(32, 24)
    src = MonocularSource(camera=camera, estimator=FakeMetricEstimator(depth=12.0, focal=500.0), max_depth_m=5.0)
    src.start()
    frame = src.read()
    assert frame is not None
    assert not frame.valid.any()
    assert float(frame.depth.max()) == 0.0
    src.close()


def test_monocular_source_affine_requires_anchor():
    camera = FakeCamera(32, 24)
    src = MonocularSource(
        camera=camera, estimator=FakeAffineEstimator(), align_estimator=None, align_model="none"
    )
    with pytest.raises(TwoEyesError, match="仿射不变深度"):
        src.start()
    assert camera.closed


def test_monocular_source_affine_aligned_to_anchor():
    camera = FakeCamera(64, 48)
    affine = FakeAffineEstimator()
    anchor = FakeAnchorEstimator(focal=610.0)
    src = MonocularSource(
        camera=camera, estimator=affine, align_estimator=anchor, align_model="depthpro2-s", max_depth_m=8.0
    )
    src.start()
    assert affine.loaded and anchor.loaded
    assert src.model_label == "fake-lotus + fake-anchor"
    frame = src.read()
    assert frame is not None
    # 对齐后应恢复真实的两平面深度：左半 2.0 m、右半 4.0 m
    assert float(np.median(frame.depth[:, :28])) == pytest.approx(2.0, abs=0.02)
    assert float(np.median(frame.depth[:, 36:])) == pytest.approx(4.0, abs=0.04)
    assert src.align_info is not None and src.align_info["samples"] > 0
    assert src.calibration.focal_px == pytest.approx(610.0)
    src.close()


def test_monocular_source_via_factory(monkeypatch):
    # 通过名称工厂创建估计器（用假类替换工厂以验证参数传递路径）
    import twoeyes.foundation as foundation

    created = {}

    def fake_factory(name, **kwargs):
        created.setdefault(name, []).append(kwargs)
        if name == "lotus":
            return FakeAffineEstimator()
        if name == "depthpro2-s":
            return FakeAnchorEstimator()
        return FakeMetricEstimator()

    monkeypatch.setattr(foundation, "create_foundation_model", fake_factory)
    src = MonocularSource(
        camera=FakeCamera(32, 24), model="lotus", model_kwargs={"lotus_repo": "/x"}, align_model="depthpro2-s"
    )
    src.start()
    assert "lotus" in created and created["lotus"][0] == {"lotus_repo": "/x"}
    assert "depthpro2-s" in created
    frame = src.read()
    assert frame is not None and frame.valid.any()
    src.close()


# --------------------------------------------------------------------------- #
# 管线集成：mono 源、LingBot 增强
# --------------------------------------------------------------------------- #
def test_pipeline_mono_source():
    src = MonocularSource(
        camera=FakeCamera(64, 48), estimator=FakeMetricEstimator(depth=1.5, focal=600.0), max_depth_m=8.0
    )
    pipeline = LivePipeline(src, None, DepthConfig(), colormap="turbo", max_depth_m=5.0)
    assert pipeline.native_depth is True and pipeline.mode == "mono"
    assert pipeline.depth_enabled is True and pipeline.calibration is src.calibration
    try:
        pipeline.start()
        assert wait_until(lambda: pipeline.latest() is not None, timeout=3.0)
        frame = pipeline.latest()
        assert frame.left.shape == (48, 64, 3)
        assert frame.right is None
        assert frame.depth is not None and float(np.median(frame.depth.depth)) == pytest.approx(1.5)
        st = pipeline.status()
        assert st["source"] == "mono" and st["mode"] == "mono"
        assert st["native_depth"] is True and st["calibrated"] is True and st["depth_enabled"] is True
        assert st["baseline_m"] is None
        assert st["model"] == "fake-metric"
        assert st["refiner"] is None and st["refiner_model"] is None
        assert st["focal_px"] == pytest.approx(600.0)
        m = pipeline.measure(32, 24)
        assert m is not None and m.valid and m.distance_m == pytest.approx(1.5, abs=1e-3)
        assert m.disparity_px is None
        assert pipeline.snapshot("all").shape == (48, 128, 3)
        assert pipeline.snapshot("right") is None
        cloud = pipeline.pointcloud(stride=2)
        assert len(cloud) > 0 and float(np.median(cloud.points[:, 2])) == pytest.approx(1.5, abs=1e-3)
    finally:
        pipeline.close()


def test_pipeline_mono_refiner_fills_holes():
    class HoleEstimator(FakeMetricEstimator):
        def predict(self, color_bgr, focal_px=None):
            depth = np.full(color_bgr.shape[:2], 1.5, np.float32)
            depth[:, :8] = 0.0  # 左侧空洞
            return FoundationPrediction(depth=depth, focal_px=self.focal)

    refiner = FakeRefiner(fill_value=2.5)
    src = MonocularSource(camera=FakeCamera(64, 48), estimator=HoleEstimator(), max_depth_m=8.0)
    pipeline = LivePipeline(src, None, DepthConfig(), max_depth_m=5.0, refiner=refiner)
    assert pipeline.refined_depth is True
    try:
        pipeline.start()
        assert refiner.loaded is True
        assert wait_until(lambda: pipeline.latest() is not None, timeout=3.0)
        frame = pipeline.latest()
        assert frame.depth is not None and frame.depth.valid.all()
        assert float(np.median(frame.depth.depth[:, :6])) == pytest.approx(2.5, abs=1e-4)
        assert float(np.median(frame.depth.depth[:, 20:])) == pytest.approx(1.5, abs=1e-4)
        m = pipeline.measure(3, 24)  # 原始空洞位置，被补全为 2.5 m
        assert m is not None and m.valid
        assert m.depth_m == pytest.approx(2.5, abs=1e-4)
        expected_dist = float(np.hypot((3 - 32) * 2.5 / 600.0, 2.5))
        assert m.distance_m == pytest.approx(expected_dist, abs=1e-3)
        st = pipeline.status()
        assert st["refiner"] == "lingbot" and st["refiner_model"] == "fake-lingbot"
        assert st["mode"] == "mono"
        assert refiner.calls >= 1
    finally:
        pipeline.close()


def test_pipeline_stereo_with_refiner_uses_depth_measurement():
    source = DemoSourceForTest()
    calib = source.calibration
    refiner = FakeRefiner(fill_value=2.5)
    pipeline = LivePipeline(source, calib, DepthConfig(), colormap="turbo", max_depth_m=5.0, refiner=refiner)
    assert pipeline.native_depth is False and pipeline.refined_depth is True
    assert pipeline.rectifier is not None and pipeline.depth_engine is not None
    try:
        pipeline.start()
        assert refiner.loaded
        assert wait_until(lambda: pipeline.latest() is not None, timeout=5.0)
        frame = pipeline.latest()
        assert frame.depth is not None
        # 立体匹配原本在左边界区域没有视差；增强后空洞被填成 2.5 m
        assert frame.depth.valid.all()
        m = pipeline.measure(3, 120)
        assert m is not None and m.valid
        assert m.depth_m == pytest.approx(2.5, abs=1e-4)
        expected_dist = float(np.hypot((3 - 160) * 2.5 / 260.0, 2.5))
        assert m.distance_m == pytest.approx(expected_dist, abs=1e-3)
        assert m.disparity_px is None
        st = pipeline.status()
        assert st["mode"] == "demo" and st["refiner"] == "lingbot" and st["native_depth"] is False
        assert st["baseline_m"] is not None
        assert pipeline.snapshot("all").shape == (240, 960, 3)
    finally:
        pipeline.close()


class DemoSourceForTest:
    """用合成双目场景 + 快速假帧率，避免依赖真实摄像头。"""

    kind = "demo"
    label = "demo"

    def __init__(self, fps: float = 60.0) -> None:
        self.scene = DemoScene(width=320, height=240, focal_px=260.0, baseline_m=0.06, seed=3)
        self.calibration = self.scene.calibration
        self.fps = fps
        self.error = None
        self._t0 = time.monotonic()
        self._closed = False

    def start(self):
        return self

    def read(self, timeout: float = 1.0):
        if self._closed:
            return None
        time.sleep(1.0 / self.fps)
        from twoeyes.capture import StereoFrame

        left, right = self.scene.render(time.monotonic() - self._t0)
        now = time.monotonic()
        return StereoFrame(left=left, right=right, timestamp=now, sync_ms=0.0, left_timestamp=now, right_timestamp=now)

    def close(self):
        self._closed = True

    def describe(self):
        return "demo"


class SlowRefiner(FakeRefiner):
    def __init__(self, fill_value: float = 2.5, delay: float = 0.03) -> None:
        super().__init__(fill_value)
        self.delay = float(delay)

    def refine(self, color_bgr, depth_m, calibration):
        time.sleep(self.delay)
        return super().refine(color_bgr, depth_m, calibration)


class FailingRefiner:
    name = "lingbot"
    kind = "refine"
    model_label = "failing"

    def load(self):
        return self

    def refine(self, color_bgr, depth_m, calibration):
        raise RuntimeError("refiner boom")


def test_async_refinement_keeps_preview_running_then_attaches_result():
    class HoleEstimator(FakeMetricEstimator):
        def predict(self, color_bgr, focal_px=None):
            depth = np.full(color_bgr.shape[:2], 1.5, np.float32)
            depth[:, :8] = 0.0
            return FoundationPrediction(depth=depth, focal_px=self.focal)

    refiner = SlowRefiner(fill_value=2.5, delay=0.04)
    src = MonocularSource(camera=FakeCamera(64, 48, fps=200.0), estimator=HoleEstimator(), max_depth_m=8.0)
    pipeline = LivePipeline(src, None, DepthConfig(), max_depth_m=5.0, refiner=refiner, refine_async=True)
    assert pipeline.refine_async is True and pipeline.refined_depth is True
    try:
        pipeline.start()
        assert wait_until(lambda: pipeline.latest() is not None, timeout=3.0)
        first = pipeline.latest()
        # 增强尚未完成时，预览已按采集帧率发布原始深度（左侧仍为空洞）
        assert first.depth is not None and not bool(first.depth.valid[:, :4].any())
        # 等待后台增强完成并附加到后续帧
        assert wait_until(lambda: pipeline.status()["refined_frames"] >= 1, timeout=3.0)
        assert wait_until(
            lambda: pipeline.latest() is not None and pipeline.latest().depth is not None
            and bool(pipeline.latest().depth.valid.all()), timeout=3.0,
        )
        latest = pipeline.latest()
        assert latest.index > first.index + 2          # 增强进行期间预览仍在连续发布
        assert float(np.median(latest.depth.depth[:, :6])) == pytest.approx(2.5, abs=1e-4)
        st = pipeline.status()
        assert st["refine_async"] is True and st["refine_error"] is None and st["refiner"] == "lingbot"
        m = pipeline.measure(3, 24)
        assert m is not None and m.valid and m.depth_m == pytest.approx(2.5, abs=1e-3)
    finally:
        pipeline.close()


def test_async_refinement_failure_does_not_stop_preview():
    class HoleEstimator(FakeMetricEstimator):
        def predict(self, color_bgr, focal_px=None):
            depth = np.full(color_bgr.shape[:2], 1.5, np.float32)
            depth[:, :8] = 0.0
            return FoundationPrediction(depth=depth, focal_px=self.focal)

    src = MonocularSource(camera=FakeCamera(64, 48, fps=150.0), estimator=HoleEstimator(), max_depth_m=8.0)
    pipeline = LivePipeline(src, None, DepthConfig(), max_depth_m=5.0, refiner=FailingRefiner(), refine_async=True)
    try:
        pipeline.start()
        assert wait_until(lambda: pipeline.status()["refine_error"] is not None, timeout=3.0)
        assert "refiner boom" in str(pipeline.status()["refine_error"])
        assert pipeline.error is None
        idx = pipeline.latest().index
        assert wait_until(lambda: pipeline.latest() is not None and pipeline.latest().index > idx + 2, timeout=3.0)
        assert pipeline.status()["refined_frames"] == 0
        assert not bool(pipeline.latest().depth.valid[:, :4].any())   # 仍使用原始深度
    finally:
        pipeline.close()


# --------------------------------------------------------------------------- #
# CLI 参数
# --------------------------------------------------------------------------- #
def test_cli_foundation_options():
    from twoeyes.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["serve", "--source", "mono", "--mono-model", "lotus", "--align-model", "depthpro2-s"])
    assert args.source == "mono" and args.mono_model == "lotus" and args.align_model == "depthpro2-s"
    args = parser.parse_args([
        "run", "--source", "astra", "--refine", "lingbot", "--lingbot-model", "/tmp/model.pt",
        "--lotus-repo", "/tmp/Lotus", "--lotus-model", "jingheya/lotus-depth-d-v1-1",
    ])
    assert args.refine == "lingbot" and args.lingbot_model == "/tmp/model.pt"
    assert args.lotus_repo == "/tmp/Lotus" and args.lotus_model == "jingheya/lotus-depth-d-v1-1"
    args = parser.parse_args(["serve"])
    assert args.refine == "none" and args.mono_model == "depthpro2-s" and args.align_model == "depthpro2-s"
    assert args.lingbot_level == 9 and args.lotus_res == 0
    args = parser.parse_args(["serve", "--source", "astra", "--refine", "lingbot", "--lingbot-level", "5"])
    assert args.lingbot_level == 5 and args.refine == "lingbot"
    args = parser.parse_args(["serve", "--source", "mono", "--mono-model", "lotus", "--lotus-res", "384"])
    assert args.lotus_res == 384 and args.mono_model == "lotus"
    args = parser.parse_args(["bench", "--data", "/tmp/ds", "--models", "raw,lingbot", "--json", "/tmp/r.json"])
    assert args.command == "bench" and args.models == "raw,lingbot" and args.json_out == "/tmp/r.json"
    assert args.min_depth == 0.3 and args.max_depth == 8.0 and args.capture == 0


# --------------------------------------------------------------------------- #
# 可选：真实模型烟测（缺少依赖/权重/网络时自动跳过）
# --------------------------------------------------------------------------- #
def _demo_color() -> np.ndarray:
    scene = DemoScene(width=640, height=480, seed=11)
    left, _right = scene.render(0.4)
    return left


@pytest.mark.skipif(importlib.util.find_spec("depth_pro_2") is None, reason="未安装 depth_pro_2")
def test_real_depthpro2_smoke():
    est = DepthPro2Estimator("depthpro2-s")
    try:
        est.load()
    except TwoEyesError as exc:
        pytest.skip(f"Depth Pro 2 权重不可用：{exc}")
    color = _demo_color()
    pred = est.predict(color)
    assert pred.depth.shape == (480, 640)
    assert pred.depth.dtype == np.float32
    valid = np.isfinite(pred.depth) & (pred.depth > 0)
    assert valid.mean() > 0.5
    assert float(np.median(pred.depth[valid])) > 0.2
    assert pred.focal_px is None or pred.focal_px > 50.0


@pytest.mark.skipif(importlib.util.find_spec("mdm") is None, reason="未安装 LingBot-Depth mdm")
def test_real_lingbot_smoke():
    import twoeyes.foundation as foundation

    refiner = LingBotRefiner()
    try:
        refiner.load()
    except TwoEyesError as exc:
        pytest.skip(f"LingBot-Depth 权重不可用：{exc}")
    color = _demo_color()
    h, w = color.shape[:2]
    raw = np.full((h, w), 1.5, np.float32)
    raw[:, : w // 3] = 0.0  # 大空洞
    calib = Calibration.for_native_depth(w, h, focal_px=520.0)
    refined = refiner.refine(color, raw, calib)
    assert refined.shape == (h, w) and refined.dtype == np.float32
    assert float((refined > 0).mean()) > 0.9
    assert float(np.median(refined)) > 0.1


@pytest.mark.skipif(
    importlib.util.find_spec("diffusers") is None or not __import__("os").environ.get("LOTUS_REPO"),
    reason="未安装 diffusers 或未设置 LOTUS_REPO",
)
def test_real_lotus_smoke():
    est = LotusEstimator()
    try:
        est.load()
    except TwoEyesError as exc:
        pytest.skip(f"Lotus 不可用：{exc}")
    pred = est.predict(_demo_color())
    assert pred.depth.ndim == 2 and pred.depth.size > 0
    assert est.is_disparity is True
