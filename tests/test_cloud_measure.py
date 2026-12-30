"""点云与测距测试。"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import TRUE_K

from twoeyes.calibration import Calibration
from twoeyes.cloud import PointCloud, depth_to_pointcloud
from twoeyes.demo import BALL_DEPTH_M, WALL_DEPTH_M, DemoScene
from twoeyes.depth import DepthConfig, DepthResult, StereoDepth
from twoeyes.errors import DepthError
from twoeyes.measure import REASON_MESSAGES, Measurement, measure_pixel


@pytest.fixture(scope="module")
def demo_result_and_scene():
    scene = DemoScene()
    t = 0.35
    left, right = scene.render(t)
    result = StereoDepth(scene.calibration, DepthConfig()).compute(left, right)
    return result, left, scene, t


# --------------------------------------------------------------------------- #
# 点云
# --------------------------------------------------------------------------- #
def test_depth_to_pointcloud_from_demo(demo_result_and_scene):
    result, left, scene, _t = demo_result_and_scene
    calib = scene.calibration
    cloud = depth_to_pointcloud(result, left, calib, max_depth_m=5.0, min_depth_m=0.05, stride=2)
    assert len(cloud) > 5000
    assert cloud.points.shape == (len(cloud), 3)
    assert cloud.colors.shape == (len(cloud), 3)
    assert cloud.points.dtype == np.float32
    assert cloud.colors.dtype == np.uint8
    z = cloud.points[:, 2]
    assert z.min() == pytest.approx(0.6, abs=0.1)
    assert z.max() <= 5.0 + 1e-6
    assert z.max() < 2.0
    bounds = cloud.bounds()
    assert bounds is not None and len(bounds["min"]) == 3

    # 反投影校验：取一个有效像素，直接由深度公式计算坐标
    ys, xs = np.nonzero(result.valid)
    k = len(xs) // 2
    u, v = int(xs[k]), int(ys[k])
    z0 = float(result.depth[v, u])
    fx, fy = calib.P1[0, 0], calib.P1[1, 1]
    cx, cy = calib.P1[0, 2], calib.P1[1, 2]
    expected = np.array([(u - cx) * z0 / fx, (v - cy) * z0 / fy, z0])
    one = depth_to_pointcloud(result, left, calib, stride=1)
    diffs = np.abs(one.points - expected).sum(axis=1)
    nearest = one.points[np.argmin(diffs)]
    assert np.allclose(nearest, expected, atol=1e-4)


def test_pointcloud_filters_and_downsampling(demo_result_and_scene):
    result, left, scene, _t = demo_result_and_scene
    calib = scene.calibration
    full = depth_to_pointcloud(result, left, calib, stride=1)
    half = depth_to_pointcloud(result, left, calib, stride=2)
    assert 0 < len(half) < len(full)

    # 只保留近处球体
    near = depth_to_pointcloud(result, left, calib, max_depth_m=0.8)
    assert len(near) > 500
    assert near.points[:, 2].max() <= 0.8 + 1e-6
    assert near.points[:, 2].min() == pytest.approx(BALL_DEPTH_M, abs=0.08)

    # 只保留远处背景
    far = depth_to_pointcloud(result, left, calib, min_depth_m=1.2, max_depth_m=5.0)
    assert len(far) > 500
    assert far.points[:, 2].min() >= 1.2 - 1e-6
    assert np.median(far.points[:, 2]) == pytest.approx(WALL_DEPTH_M, abs=0.1)

    voxel = depth_to_pointcloud(result, left, calib, stride=1, voxel_size_m=0.05)
    assert 0 < len(voxel) < len(full)
    # 体素下采样后任意两点不会落在同一个 5cm 体素内
    quant = np.floor(voxel.points / 0.05).astype(np.int64)
    assert len(np.unique(quant, axis=0)) == len(voxel)


def test_pointcloud_validation(demo_result_and_scene):
    result, left, scene, _t = demo_result_and_scene
    calib = scene.calibration
    with pytest.raises(DepthError, match="stride"):
        depth_to_pointcloud(result, left, calib, stride=0)
    with pytest.raises(DepthError, match="voxel_size_m"):
        depth_to_pointcloud(result, left, calib, voxel_size_m=0)
    with pytest.raises(DepthError, match="尺寸不一致"):
        depth_to_pointcloud(result, left[:10], calib)
    gray = left[:, :, 0]
    cloud = depth_to_pointcloud(result, gray, calib, stride=4)
    assert len(cloud) > 0
    # 灰度图作为颜色时 R=G=B
    assert np.all(cloud.colors[:, 0] == cloud.colors[:, 1])
    with pytest.raises(DepthError):
        depth_to_pointcloud(result, np.zeros((480, 640, 2), np.uint8), calib)


def test_pointcloud_empty_and_post_init():
    empty = DepthResult(
        disparity=np.zeros((10, 10), np.float32),
        depth=np.zeros((10, 10), np.float32),
        valid=np.zeros((10, 10), bool),
    )
    calib = Calibration.demo(width=10, height=10)
    cloud = depth_to_pointcloud(empty, np.zeros((10, 10, 3), np.uint8), calib)
    assert len(cloud) == 0
    assert cloud.bounds() is None
    with pytest.raises(DepthError, match="数量不一致"):
        PointCloud(np.zeros((3, 3), np.float32), np.zeros((2, 3), np.uint8))


def test_pointcloud_bounds():
    cloud = PointCloud(np.array([[1, 2, 3], [-1, 0, 5]], np.float32), np.array([[1, 2, 3], [4, 5, 6]], np.uint8))
    assert cloud.bounds() == {"min": [-1.0, 0.0, 3.0], "max": [1.0, 2.0, 5.0]}


def test_write_ply_ascii_and_binary(tmp_path):
    points = np.array([[1.0, 2.0, 3.5], [-0.25, 0.5, 1.0]], np.float32)
    colors = np.array([[255, 0, 10], [1, 2, 3]], np.uint8)
    cloud = PointCloud(points, colors)

    ascii_path = cloud.write_ply(tmp_path / "ascii.ply")
    text = ascii_path.read_text(encoding="ascii").splitlines()
    assert text[0] == "ply"
    assert text[1] == "format ascii 1.0"
    assert "element vertex 2" in text
    header_end = text.index("end_header")
    assert header_end == 10
    rows = text[header_end + 1:]
    assert len(rows) == 2
    vals = rows[0].split()
    assert len(vals) == 6
    assert float(vals[0]) == pytest.approx(1.0)
    assert [int(v) for v in vals[3:]] == [255, 0, 10]

    bin_path = cloud.write_ply(tmp_path / "nested" / "cloud.ply", binary=True)
    raw = bin_path.read_bytes()
    header = raw.split(b"end_header\n", 1)
    assert header[0].startswith(b"ply\nformat binary_little_endian 1.0")
    payload = header[1]
    assert len(payload) == 2 * 15  # 3*float32 + 3*uint8
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr = np.frombuffer(payload, dtype=dtype)
    assert arr["x"].tolist() == pytest.approx([1.0, -0.25])
    assert arr["b"].tolist() == [10, 3]


def test_write_ply_empty(tmp_path):
    cloud = PointCloud(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8))
    path = cloud.write_ply(tmp_path / "empty.ply")
    text = path.read_text(encoding="ascii")
    assert "element vertex 0" in text
    assert text.strip().splitlines()[-1] == "end_header"


# --------------------------------------------------------------------------- #
# 测距
# --------------------------------------------------------------------------- #
def test_measure_pixel_demo_values(demo_result_and_scene):
    result, _left, scene, t = demo_result_and_scene
    calib = scene.calibration
    cx, cy = scene.ball_center(t)
    m = measure_pixel(result, calib, cx, cy, max_depth_m=5.0)
    assert m.valid
    assert m.u == cx and m.v == cy
    assert m.depth_m == pytest.approx(BALL_DEPTH_M, abs=0.06)
    assert m.distance_m == pytest.approx(np.linalg.norm(m.point_m), abs=1e-6)
    assert m.disparity_px == pytest.approx(520.0 * 0.06 / BALL_DEPTH_M, abs=1.0)
    assert m.samples == 25
    assert m.reason is None and m.error is None
    d = m.to_dict()
    assert d["valid"] is True
    assert set(d["point"].keys()) == {"x", "y", "z"}
    assert d["distance_m"] == pytest.approx(m.distance_m, abs=1e-4)

    # 背景墙像素：Z ≈ 1.6 m，但斜向距离大于 Z
    m2 = measure_pixel(result, calib, 120, 80, max_depth_m=5.0)
    assert m2.valid
    assert m2.depth_m == pytest.approx(WALL_DEPTH_M, abs=0.08)
    assert m2.distance_m > m2.depth_m
    expected = np.sqrt(m2.depth_m ** 2 + m2.point_m[0] ** 2 + m2.point_m[1] ** 2)
    assert m2.distance_m == pytest.approx(expected, abs=1e-6)


def test_measure_pixel_invalid_reasons(demo_result_and_scene, demo_calib):
    result, _left, _scene, _t = demo_result_and_scene
    # 超出画面
    m = measure_pixel(result, demo_calib, -1, 10)
    assert not m.valid and m.reason == "out_of_range"
    assert m.error == REASON_MESSAGES["out_of_range"]
    assert measure_pixel(result, demo_calib, 10, 9999).reason == "out_of_range"
    # 没有深度图
    m = measure_pixel(None, demo_calib, 10, 10)
    assert not m.valid and m.reason == "no_depth"
    assert m.to_dict()["distance_m"] is None
    # 该位置没有有效视差
    zeros = DepthResult(
        disparity=np.zeros((10, 10), np.float32),
        depth=np.zeros((10, 10), np.float32),
        valid=np.zeros((10, 10), bool),
    )
    m = measure_pixel(zeros, demo_calib, 5, 5)
    assert not m.valid and m.reason == "no_disparity"
    # 超出最大测距距离
    m = measure_pixel(result, demo_calib, 120, 80, max_depth_m=0.5)
    assert not m.valid and m.reason == "too_far"
    assert m.samples == 25
    # 四舍五入到最近像素；边缘处窗口自动裁剪
    m = measure_pixel(result, demo_calib, 120.4, 80.6)
    assert (m.u, m.v) == (120, 81)
    assert m.samples <= 25


def test_measure_pixel_patch_median_robustness():
    calib = Calibration.demo(width=50, height=40)
    disp = np.full((40, 50), 20.0, np.float32)
    disp[20, 20] = 0.0       # 中心坏点
    disp[19, 20] = 200.0     # 邻域离群值
    valid = disp > 0
    result = DepthResult(disparity=disp, depth=np.where(valid, 520.0 * 0.06 / np.maximum(disp, 1e-6), 0).astype(np.float32), valid=valid)
    m = measure_pixel(result, calib, 20, 20, patch_radius=2)
    assert m.valid
    assert m.samples == 24
    assert m.disparity_px == pytest.approx(20.0)
    with pytest.raises(ValueError):
        measure_pixel(result, calib, 20, 20, patch_radius=-1)


def test_measurement_to_dict_rounding():
    m = Measurement(u=1, v=2, valid=True, distance_m=1.23456, depth_m=1.2, disparity_px=3.14159,
                    point_m=(0.1, -0.2, 1.2), samples=9)
    d = m.to_dict()
    assert d["distance_m"] == 1.2346
    assert d["depth_m"] == 1.2
    assert d["disparity_px"] == 3.142
    assert d["point"] == {"x": 0.1, "y": -0.2, "z": 1.2}
    assert d["error"] is None
    invalid = Measurement(u=0, v=0, valid=False, reason="no_disparity")
    dd = invalid.to_dict()
    assert dd["valid"] is False
    assert dd["error"] == REASON_MESSAGES["no_disparity"]
    assert dd["point"] is None
