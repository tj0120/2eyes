"""深度估计测试：视差精度、深度换算、参数校验与伪彩色渲染。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from twoeyes.demo import WALL_DEPTH_M, BALL_DEPTH_M
from twoeyes.depth import (
    COLORMAPS,
    DepthConfig,
    StereoDepth,
    colorize_depth,
    disparity_to_depth,
)
from twoeyes.errors import DepthError


def make_textured_plane(disparity: int = 20, width: int = 640, height: int = 480, seed: int = 5):
    """生成一对恒定视差（±0 误差）的合成校正图像。"""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (height, width + disparity + 8), dtype=np.uint8)
    tex = cv2.GaussianBlur(noise, (0, 0), 1.5)
    tex = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX)
    tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
    left = tex[:, :width].copy()
    right = np.empty_like(left)
    right[:, : width - disparity] = left[:, disparity:]
    right[:, width - disparity:] = left[:, width - 1: width]
    return left, right


# --------------------------------------------------------------------------- #
def test_disparity_to_depth_formula():
    disp = np.array([[0.0, 10.0], [20.0, -5.0]], np.float32)
    depth = disparity_to_depth(disp, focal_px=500.0, baseline_m=0.1)
    assert depth.dtype == np.float32
    assert depth[0, 0] == 0.0
    assert depth[1, 1] == 0.0
    assert depth[0, 1] == pytest.approx(5.0)
    assert depth[1, 0] == pytest.approx(2.5)


def test_disparity_to_depth_rejects_bad_calibration():
    with pytest.raises(DepthError):
        disparity_to_depth(np.ones((2, 2)), 0.0, 0.1)
    with pytest.raises(DepthError):
        disparity_to_depth(np.ones((2, 2)), 500.0, -1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "bad"},
        {"num_disparities": 40},
        {"num_disparities": 8},
        {"num_disparities": 1024},
        {"block_size": 8},
        {"block_size": 3},
        {"block_size": 300},
        {"min_disparity": -1},
        {"median_blur": 7},
        {"max_depth_m": 0},
        {"min_depth_m": -1},
        {"min_depth_m": 10.0, "max_depth_m": 5.0},
        {"min_valid_disparity": -0.1},
        {"p1_scale": 0},
        {"p1_scale": 40.0, "p2_scale": 32.0},
        {"mode": "bm", "use_wls": True},
    ],
)
def test_depth_config_validation_rejects_invalid(kwargs):
    with pytest.raises(DepthError):
        DepthConfig(**kwargs).validate()


def test_depth_config_defaults_valid_and_roundtrip():
    cfg = DepthConfig()
    cfg.validate()
    again = DepthConfig.from_dict(cfg.to_dict())
    assert again == cfg
    with pytest.raises(DepthError, match="未知字段"):
        DepthConfig.from_dict({"bogus": 1})


def test_depth_config_from_dict_validates():
    with pytest.raises(DepthError):
        DepthConfig.from_dict({"num_disparities": 7})


def test_sgbm_constant_disparity_plane(demo_calib):
    left, right = make_textured_plane(disparity=20)
    engine = StereoDepth(demo_calib, DepthConfig(num_disparities=64))
    result = engine.compute(left, right)
    assert result.disparity.shape == (480, 640)
    assert result.depth.shape == (480, 640)
    assert result.valid.shape == (480, 640)
    assert result.valid.dtype == bool
    assert result.disparity.dtype == np.float32
    assert result.valid_ratio > 0.6
    region = slice(60, 420), slice(120, 600)
    disp = result.disparity[region][result.valid[region]]
    depth = result.depth[region][result.valid[region]]
    assert float(np.median(disp)) == pytest.approx(20.0, abs=0.5)
    # depth = f * B / d = 520 * 0.06 / 20 = 1.56 m
    assert float(np.median(depth)) == pytest.approx(1.56, rel=0.03)
    assert result.elapsed_ms > 0
    assert result.stats()["valid_ratio"] == pytest.approx(result.valid_ratio, abs=1e-4)


def test_bm_mode_constant_disparity_plane(demo_calib):
    left, right = make_textured_plane(disparity=20)
    engine = StereoDepth(demo_calib, DepthConfig(mode="bm", block_size=15, num_disparities=64, median_blur=0))
    result = engine.compute(left, right)
    assert result.valid_ratio > 0.5
    region = slice(60, 420), slice(120, 600)
    disp = result.disparity[region][result.valid[region]]
    assert float(np.median(disp)) == pytest.approx(20.0, abs=1.0)


def test_demo_scene_depth_accuracy(demo_scene, demo_calib):
    scene = demo_scene
    t = 0.35
    left, right = scene.render(t)
    engine = StereoDepth(demo_calib, DepthConfig())
    result = engine.compute(left, right)
    assert result.valid_ratio > 0.6

    # 球体中心深度 ≈ 0.6 m
    cx, cy = scene.ball_center(t)
    patch = result.depth[cy - 25:cy + 25, cx - 25:cx + 25]
    valid = result.valid[cy - 25:cy + 25, cx - 25:cx + 25]
    assert valid.sum() > 200
    assert float(np.median(patch[valid])) == pytest.approx(BALL_DEPTH_M, abs=0.06)

    # 左上角背景墙深度 ≈ 1.6 m（球体永远不会经过该区域）
    wall_patch = result.depth[40:140, 100:260]
    wall_valid = result.valid[40:140, 100:260]
    assert wall_valid.sum() > 500
    assert float(np.median(wall_patch[wall_valid])) == pytest.approx(WALL_DEPTH_M, abs=0.08)
    assert result.stats()["depth_min_m"] >= 0.4
    assert result.stats()["depth_max_m"] < 2.0


def test_compute_rejects_bad_inputs(demo_calib):
    engine = StereoDepth(demo_calib)
    left, right = make_textured_plane()
    with pytest.raises(DepthError, match="尺寸不一致"):
        engine.compute(left, right[:100])
    with pytest.raises(DepthError, match="为空"):
        engine.compute(None, right)


def test_compute_accepts_grayscale_images(demo_calib):
    left, right = make_textured_plane()
    engine = StereoDepth(demo_calib)
    result = engine.compute(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right, cv2.COLOR_BGR2GRAY))
    assert result.valid_ratio > 0.5


def test_low_texture_gives_few_or_no_valid_disparity(demo_calib):
    left = np.full((480, 640, 3), 120, np.uint8)
    right = left.copy()
    engine = StereoDepth(demo_calib, DepthConfig(speckle_window_size=0))
    result = engine.compute(left, right)
    # 无纹理区域可能匹配出任意视差，但至少不应崩溃，且结果结构正确
    assert result.depth.shape == (480, 640)
    assert np.all(np.isfinite(result.depth))
    assert np.all(result.depth[~result.valid] == 0)


def test_wls_without_contrib_raises_or_works(demo_calib):
    if hasattr(cv2, "ximgproc"):
        pytest.skip("当前环境包含 opencv-contrib，WLS 可用")
    with pytest.raises(DepthError, match="opencv-contrib-python"):
        StereoDepth(demo_calib, DepthConfig(use_wls=True))


def test_colorize_depth(demo_calib):
    left, right = make_textured_plane(disparity=20)
    result = StereoDepth(demo_calib).compute(left, right)
    for name in COLORMAPS:
        vis = colorize_depth(result.depth, result.valid, 5.0, name)
        assert vis.shape == (480, 640, 3)
        assert vis.dtype == np.uint8
        assert np.all(vis[~result.valid] == 0)
    vis = colorize_depth(result.depth, result.valid, 5.0, "turbo")
    assert int(vis[result.valid].sum()) > 0
    with pytest.raises(DepthError, match="不支持的 colormap"):
        colorize_depth(result.depth, result.valid, 5.0, "not-a-map")
    with pytest.raises(DepthError):
        colorize_depth(result.depth, result.valid, 0.0, "turbo")
    with pytest.raises(DepthError):
        colorize_depth(np.zeros((2, 2, 2), np.float32), None, 5.0, "turbo")


def test_colorize_depth_near_and_far_colors_differ():
    depth = np.array([[0.5, 4.5]], np.float32)
    valid = np.array([[True, True]])
    vis = colorize_depth(depth, valid, 5.0, "turbo")
    near, far = vis[0, 0], vis[0, 1]
    assert near.tolist() != far.tolist()
    # 无效像素为黑色
    vis2 = colorize_depth(depth, np.array([[False, True]]), 5.0, "turbo")
    assert vis2[0, 0].tolist() == [0, 0, 0]
