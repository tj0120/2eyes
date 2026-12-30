"""pytest 共享夹具与合成数据生成辅助函数。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from twoeyes.calibration import Calibration, _object_points
from twoeyes.demo import DemoScene

TRUE_K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
COLS, ROWS, SQ = 9, 6, 0.03
IMAGE_SIZE = (640, 480)


@pytest.fixture(scope="session")
def demo_calib() -> Calibration:
    return Calibration.demo()


@pytest.fixture(scope="session")
def demo_scene() -> DemoScene:
    return DemoScene()


def centered_object_points(cols: int = COLS, rows: int = ROWS, square: float = SQ) -> np.ndarray:
    """以棋盘格中心为原点的内角点 3D 坐标 (N,3) float32。"""
    objp = _object_points((cols, rows), square)
    objp[:, 0] -= (cols - 1) * square / 2.0
    objp[:, 1] -= (rows - 1) * square / 2.0
    return objp


def render_checkerboard(
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray = TRUE_K,
    cols: int = COLS,
    rows: int = ROWS,
    square: float = SQ,
    size: tuple[int, int] = IMAGE_SIZE,
    margin: float = 0.01,
) -> np.ndarray | None:
    """把一块虚拟棋盘格投影渲染成灰度图；棋盘格超出画面时返回 None。"""
    w, h = size
    img = np.zeros((h, w), np.uint8)
    bw, bh = (cols + 1) * square, (rows + 1) * square
    board = np.array(
        [
            [-bw / 2 - margin, -bh / 2 - margin, 0],
            [bw / 2 + margin, -bh / 2 - margin, 0],
            [bw / 2 + margin, bh / 2 + margin, 0],
            [-bw / 2 - margin, bh / 2 + margin, 0],
        ],
        np.float32,
    )
    pts, _ = cv2.projectPoints(board, rvec, tvec, K, None)
    pts = pts.reshape(-1, 2)
    if not np.all(np.isfinite(pts)):
        return None
    if pts[:, 0].min() < 2 or pts[:, 0].max() > w - 3 or pts[:, 1].min() < 2 or pts[:, 1].max() > h - 3:
        return None
    cv2.fillConvexPoly(img, np.round(pts * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                x0 = -bw / 2 + c * square
                y0 = -bh / 2 + r * square
                quad = np.array(
                    [[x0, y0, 0], [x0 + square, y0, 0], [x0 + square, y0 + square, 0], [x0, y0 + square, 0]],
                    np.float32,
                )
                p, _ = cv2.projectPoints(quad, rvec, tvec, K, None)
                p = p.reshape(-1, 2)
                cv2.fillConvexPoly(img, np.round(p * 16).astype(np.int32), 0, cv2.LINE_AA, 4)
    return img


def projected_stereo_corners(
    n: int = 18,
    seed: int = 7,
    cols: int = COLS,
    rows: int = ROWS,
    square: float = SQ,
):
    """生成无噪声的投影角点对（不经过图像渲染），用于验证标定求解逻辑。

    Returns:
        (left_corners, right_corners, K, R_rel, T_rel)
    """
    rng = np.random.default_rng(seed)
    R_rel, _ = cv2.Rodrigues(np.array([0.0, 0.06, 0.0]))
    T_rel = np.array([-0.06, 0.0, 0.0]).reshape(3, 1)
    objp = centered_object_points(cols, rows, square)
    left, right = [], []
    while len(left) < n:
        rv = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-0.4, 0.4)]).reshape(3, 1)
        tv = np.array([rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.06), rng.uniform(0.45, 0.8)]).reshape(3, 1)
        pl, _ = cv2.projectPoints(objp, rv, tv, TRUE_K, None)
        Rr = R_rel @ cv2.Rodrigues(rv)[0]
        rvr, _ = cv2.Rodrigues(Rr)
        tvr = R_rel @ tv + T_rel
        pr, _ = cv2.projectPoints(objp, rvr, tvr, TRUE_K, None)
        pl, pr = pl.reshape(-1, 2).astype(np.float32), pr.reshape(-1, 2).astype(np.float32)
        if pl[:, 0].min() < 5 or pl[:, 0].max() > IMAGE_SIZE[0] - 5:
            continue
        if pl[:, 1].min() < 5 or pl[:, 1].max() > IMAGE_SIZE[1] - 5:
            continue
        left.append(pl)
        right.append(pr)
    return left, right, TRUE_K.copy(), R_rel, T_rel


def rendered_stereo_pairs(
    n: int = 12,
    seed: int = 3,
    cols: int = COLS,
    rows: int = ROWS,
    square: float = SQ,
    max_tries: int = 500,
):
    """渲染 n 对能成功检测到棋盘格的合成左右目图像。"""
    from twoeyes.calibration import detect_corners

    rng = np.random.default_rng(seed)
    R_rel, _ = cv2.Rodrigues(np.array([0.0, 0.06, 0.0]))
    T_rel = np.array([-0.06, 0.0, 0.0]).reshape(3, 1)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    tries = 0
    while len(pairs) < n and tries < max_tries:
        tries += 1
        rv = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.6, 0.6), rng.uniform(-0.5, 0.5)]).reshape(3, 1)
        tv = np.array([rng.uniform(-0.10, 0.10), rng.uniform(-0.07, 0.07), rng.uniform(0.5, 0.85)]).reshape(3, 1)
        left = render_checkerboard(rv, tv, cols=cols, rows=rows, square=square)
        if left is None:
            continue
        Rl = cv2.Rodrigues(rv)[0]
        Rr = R_rel @ Rl
        rvr, _ = cv2.Rodrigues(Rr)
        tvr = R_rel @ tv + T_rel
        right = render_checkerboard(rvr, tvr, cols=cols, rows=rows, square=square)
        if right is None:
            continue
        if detect_corners(left, (cols, rows)) is None or detect_corners(right, (cols, rows)) is None:
            continue
        pairs.append((left, right))
    return pairs
