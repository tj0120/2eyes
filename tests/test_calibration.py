"""标定模块测试：角点检测、排序、标定精度、持久化与异常处理。"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from conftest import (
    COLS,
    IMAGE_SIZE,
    ROWS,
    SQ,
    TRUE_K,
    centered_object_points,
    projected_stereo_corners,
    render_checkerboard,
    rendered_stereo_pairs,
)

from twoeyes.calibration import (
    CALIBRATION_FORMAT,
    Calibration,
    _canonical_order,
    _reconcile_pair,
    calibrate_from_corners,
    calibrate_from_images,
    detect_corners,
    find_image_pairs,
)
from twoeyes.errors import CalibrationError


# --------------------------------------------------------------------------- #
# Calibration 数据类
# --------------------------------------------------------------------------- #
def test_demo_calibration_properties():
    calib = Calibration.demo()
    assert calib.image_size == (640, 480)
    assert calib.baseline_m == pytest.approx(0.06, abs=1e-9)
    assert calib.focal_px == pytest.approx(520.0, abs=1e-9)
    assert calib.cx == pytest.approx(320.0)
    assert calib.cy == pytest.approx(240.0)
    assert calib.T.ravel().tolist() == pytest.approx([-0.06, 0.0, 0.0])
    # Q 矩阵反投影：视差 20 px → 深度 f*B/d = 1.56 m
    point = calib.Q @ np.array([320.0, 240.0, 20.0, 1.0])
    xyz = point[:3] / point[3]
    assert xyz == pytest.approx([0.0, 0.0, 520.0 * 0.06 / 20.0], abs=1e-6)


def test_demo_calibration_rejects_bad_arguments():
    with pytest.raises(CalibrationError):
        Calibration.demo(width=0)
    with pytest.raises(CalibrationError):
        Calibration.demo(baseline_m=-0.1)


def test_save_load_roundtrip(tmp_path):
    calib = Calibration.demo()
    path = tmp_path / "sub" / "calib.json"
    calib.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == CALIBRATION_FORMAT
    assert data["image_size"] == [640, 480]
    assert data["baseline_m"] == pytest.approx(0.06)

    loaded = Calibration.load(path)
    for name in ("K1", "K2", "d1", "d2", "R", "T", "R1", "R2", "P1", "P2", "Q"):
        assert np.allclose(getattr(loaded, name), getattr(calib, name)), name
    assert loaded.image_size == calib.image_size
    assert loaded.baseline_m == pytest.approx(calib.baseline_m)
    assert loaded.summary()["baseline_mm"] == pytest.approx(60.0)


def test_load_missing_file(tmp_path):
    with pytest.raises(CalibrationError, match="找不到标定文件"):
        Calibration.load(tmp_path / "nope.json")


def test_load_invalid_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CalibrationError, match="合法 JSON"):
        Calibration.load(path)


def test_from_dict_validation():
    data = Calibration.demo().to_dict()
    with pytest.raises(CalibrationError, match="不支持的标定文件格式"):
        Calibration.from_dict({**data, "format": "other/1"})
    with pytest.raises(CalibrationError):
        Calibration.from_dict({**data, "K1": [[1, 0], [0, 1]]})
    with pytest.raises(CalibrationError, match="缺少或含有非法字段"):
        Calibration.from_dict({"format": CALIBRATION_FORMAT})
    bad = dict(data)
    bad["P1"] = [[0.0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]]
    with pytest.raises(CalibrationError, match="焦距或基线"):
        Calibration.from_dict(bad)
    bad_q = json.loads(json.dumps(data))
    bad_q["Q"][3][2] = 0.0
    with pytest.raises(CalibrationError, match="Q 缺少基线"):
        Calibration.from_dict(bad_q)
    with pytest.raises(CalibrationError):
        Calibration.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]


def test_rectify_maps_and_points():
    calib = Calibration.demo()
    map1x, map1y, map2x, map2y = calib.rectify_maps()
    for m in (map1x, map1y, map2x, map2y):
        assert m.shape == (480, 640)
        assert m.dtype == np.float32
    assert np.allclose(map1x[0], np.arange(640))
    assert np.allclose(map1y[:, 0], np.arange(480))
    left, right = calib.rectify_points(np.array([[10.0, 20.0]]), np.array([[8.0, 20.0]]))
    assert np.allclose(left, [[10.0, 20.0]], atol=1e-3)
    assert np.allclose(right, [[8.0, 20.0]], atol=1e-3)


# --------------------------------------------------------------------------- #
# 角点检测与排序
# --------------------------------------------------------------------------- #
def test_detect_corners_on_rendered_board():
    rvec = np.array([0.15, -0.2, 0.05], np.float64).reshape(3, 1)
    tvec = np.array([0.02, -0.01, 0.65], np.float64).reshape(3, 1)
    image = render_checkerboard(rvec, tvec)
    assert image is not None
    corners = detect_corners(image, (COLS, ROWS))
    assert corners is not None
    assert corners.shape == (COLS * ROWS, 2)
    assert corners.dtype == np.float32
    objp = centered_object_points()
    expected, _ = cv2.projectPoints(objp, rvec, tvec, TRUE_K, None)
    expected = expected.reshape(-1, 2)
    err = np.abs(corners - expected).mean()
    assert err < 1.0


def test_detect_corners_returns_none_for_blank_image():
    blank = np.zeros((480, 640), np.uint8)
    assert detect_corners(blank, (9, 6)) is None


def test_detect_corners_rejects_invalid_pattern():
    blank = np.zeros((480, 640), np.uint8)
    with pytest.raises(CalibrationError):
        detect_corners(blank, (1, 6))


def test_detect_corners_accepts_color_and_path(tmp_path):
    rvec = np.array([0.1, 0.1, 0.0]).reshape(3, 1)
    tvec = np.array([0.0, 0.0, 0.7]).reshape(3, 1)
    gray = render_checkerboard(rvec, tvec)
    color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    assert detect_corners(color, (COLS, ROWS)) is not None
    path = tmp_path / "board.png"
    cv2.imwrite(str(path), gray)
    assert detect_corners(path, (COLS, ROWS)) is not None
    with pytest.raises(CalibrationError, match="无法读取图像"):
        detect_corners(tmp_path / "missing.png", (COLS, ROWS))


def _flat_grid(cols=9, rows=6):
    xs, ys = np.meshgrid(np.arange(cols, dtype=np.float32) * 20.0, np.arange(rows, dtype=np.float32) * 20.0)
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


def test_canonical_order_flips_reversed_grid():
    grid = _flat_grid()
    assert np.allclose(_canonical_order(grid.copy(), (9, 6)), grid)
    reversed_grid = grid[::-1].copy()
    assert np.allclose(_canonical_order(reversed_grid, (9, 6)), grid)


def test_canonical_order_vertical_axis_tiebreak():
    # +x 方向竖直向下，且 +y 方向朝上 → 规则要求翻转，使 +y 朝下
    grid = np.array([[0, 0], [0, 20], [20, -20], [20, 0]], np.float32)
    canon = _canonical_order(grid, (2, 2))
    ex = canon[1] - canon[0]
    ey = canon[2] - canon[0]
    assert abs(ex[0]) <= 1e-6
    assert ex[1] < 0
    assert ey[1] >= 0


def test_reconcile_pair_aligns_right_order():
    grid = _flat_grid()
    left = grid
    right = (grid[::-1] + np.array([5.0, 1.0], np.float32)).copy()
    lc, rc = _reconcile_pair(left, right, (9, 6))
    assert np.allclose(lc, left)
    assert np.allclose(rc, grid + np.array([5.0, 1.0], np.float32))
    # 已一致时不改动
    lc2, rc2 = _reconcile_pair(left, grid + 1.0, (9, 6))
    assert np.allclose(rc2, grid + 1.0)


# --------------------------------------------------------------------------- #
# 标定求解
# --------------------------------------------------------------------------- #
def test_calibrate_from_noise_free_corners():
    left, right, K_true, R_true, T_true = projected_stereo_corners()
    calib = calibrate_from_corners(left, right, IMAGE_SIZE, (COLS, ROWS), SQ)
    assert calib.views == len(left)
    assert calib.pattern == (COLS, ROWS)
    assert calib.square_size_m == SQ
    assert np.allclose(calib.K1, K_true, atol=0.5)
    assert np.allclose(calib.K2, K_true, atol=0.5)
    assert np.allclose(calib.R, R_true, atol=1e-4)
    assert calib.T.ravel() == pytest.approx(T_true.ravel(), abs=2e-4)
    assert calib.baseline_m == pytest.approx(0.06, abs=1e-4)
    assert calib.rms_left < 0.05
    assert calib.rms_right < 0.05
    assert calib.rms_stereo < 0.05
    assert calib.rms_stereo > 0 or calib.rms_stereo == 0  # 不强制正值
    assert calib.P1.shape == (3, 4)
    assert calib.P2[0, 3] == pytest.approx(-calib.P2[0, 0] * 0.06, rel=1e-3)
    # 校正后的焦距会因 alpha=0 裁剪而略大于原始焦距
    assert calib.focal_px >= 600.0
    assert all(v >= 0 for v in calib.per_view_rms)


def test_calibrate_from_corners_input_validation():
    left, right, *_ = projected_stereo_corners(n=3)
    with pytest.raises(CalibrationError, match="数量不一致"):
        calibrate_from_corners(left, right[:2], IMAGE_SIZE, (COLS, ROWS), SQ)
    with pytest.raises(CalibrationError, match="至少需要 3 对"):
        calibrate_from_corners(left[:2], right[:2], IMAGE_SIZE, (COLS, ROWS), SQ)
    with pytest.raises(CalibrationError, match="方格边长"):
        calibrate_from_corners(left, right, IMAGE_SIZE, (COLS, ROWS), 0.0)
    with pytest.raises(CalibrationError, match="角点数量与棋盘格不符"):
        bad = [c[:-1] for c in left]
        calibrate_from_corners(bad, right, IMAGE_SIZE, (COLS, ROWS), SQ)


def test_calibrate_from_corners_tolerates_reversed_right():
    left, right, *_ = projected_stereo_corners()
    reversed_right = [c[::-1].copy() for c in right]
    calib_a = calibrate_from_corners(left, right, IMAGE_SIZE, (COLS, ROWS), SQ)
    calib_b = calibrate_from_corners(left, reversed_right, IMAGE_SIZE, (COLS, ROWS), SQ)
    assert np.allclose(calib_a.K1, calib_b.K1, atol=1e-6)
    assert np.allclose(calib_a.R, calib_b.R, atol=1e-6)
    assert calib_b.T.ravel() == pytest.approx(calib_a.T.ravel(), abs=1e-6)


def test_calibrate_from_rendered_images(tmp_path):
    pairs = rendered_stereo_pairs(n=12, seed=3)
    assert len(pairs) == 12
    left_dir, right_dir = tmp_path / "left", tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()
    for i, (l, r) in enumerate(pairs):
        cv2.imwrite(str(left_dir / f"left_{i:02d}.png"), l)
        cv2.imwrite(str(right_dir / f"right_{i:02d}.png"), r)
    left_files, right_files = find_image_pairs(left_dir, right_dir)
    assert len(left_files) == len(right_files) == 12

    calls: list[tuple[int, int, bool]] = []
    calib, stats = calibrate_from_images(
        left_files, right_files, (COLS, ROWS), SQ,
        progress=lambda i, total, ok: calls.append((i, total, ok)),
    )
    assert stats == {"total": 12, "used": 12, "failed": [], "used_indices": list(range(12))}
    assert [c[0] for c in calls] == list(range(1, 13))
    assert all(c[2] for c in calls)
    assert calib.views == 12
    assert calib.image_size == (640, 480)
    # 渲染的合成图像有亚像素量化误差，但几何量应接近真值
    assert calib.K1[0, 0] == pytest.approx(600.0, rel=0.05)
    assert calib.K2[0, 0] == pytest.approx(600.0, rel=0.05)
    assert calib.baseline_m == pytest.approx(0.06, abs=0.002)
    assert calib.T[0, 0] == pytest.approx(-0.06, abs=0.002)
    assert calib.rms_left < 1.0
    assert calib.rms_stereo < 1.0
    # 保存后再读取仍可用
    path = calib.save(tmp_path / "calibration.json")
    reloaded = Calibration.load(path)
    assert reloaded.baseline_m == pytest.approx(calib.baseline_m)
    assert reloaded.rectify_maps()[0].shape == (480, 640)


def test_calibrate_from_images_with_partial_failures():
    pairs = rendered_stereo_pairs(n=4, seed=5)
    left = [p[0] for p in pairs] + [np.zeros((480, 640), np.uint8)]
    right = [p[1] for p in pairs] + [np.zeros((480, 640), np.uint8)]
    calib, stats = calibrate_from_images(left, right, (COLS, ROWS), SQ)
    assert stats["total"] == 5
    assert stats["used"] == 4
    assert stats["failed"] == [4]
    assert calib.views == 4


def test_calibrate_from_images_error_cases():
    with pytest.raises(CalibrationError, match="数量不一致"):
        calibrate_from_images([np.zeros((10, 10), np.uint8)], [], (COLS, ROWS), SQ)
    with pytest.raises(CalibrationError, match="至少需要 3 对"):
        calibrate_from_images([np.zeros((10, 10), np.uint8)] * 2, [np.zeros((10, 10), np.uint8)] * 2, (COLS, ROWS), SQ)
    blank = np.zeros((480, 640), np.uint8)
    with pytest.raises(CalibrationError, match="仅检测到 0 对"):
        calibrate_from_images([blank] * 3, [blank] * 3, (COLS, ROWS), SQ)


def test_find_image_pairs(tmp_path):
    left = tmp_path / "l"
    right = tmp_path / "r"
    left.mkdir()
    right.mkdir()
    for name in ("b.png", "a.jpg", "note.txt"):
        (left / name).write_bytes(b"x")
    for name in ("y.jpg", "x.png"):
        (right / name).write_bytes(b"x")
    lf, rf = find_image_pairs(left, right)
    assert [p.name for p in lf] == ["a.jpg", "b.png"]
    assert [p.name for p in rf] == ["x.png", "y.jpg"]
    (right / "z.png").write_bytes(b"x")
    with pytest.raises(CalibrationError, match="数量不一致"):
        find_image_pairs(left, right)
    with pytest.raises(CalibrationError, match="目录不存在"):
        find_image_pairs(tmp_path / "missing", right)


def test_find_image_pairs_empty_dir(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(CalibrationError, match="没有图像文件"):
        find_image_pairs(empty, empty)
