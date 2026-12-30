"""合成双目演示场景：无需任何摄像头也能体验完整的标定→校正→深度→测距流程。

场景包含一面 1.6 m 远的纹理墙和一个在 0.6 m 处摆动的彩色球体，左右目图像由
已知视差精确合成，因此深度真值已知（墙 1.6 m、球 0.6 m）。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .calibration import Calibration

DEMO_WIDTH = 640
DEMO_HEIGHT = 480
DEMO_FOCAL_PX = 520.0
DEMO_BASELINE_M = 0.06
WALL_DEPTH_M = 1.6
BALL_DEPTH_M = 0.6
BALL_RADIUS_PX = 78


def demo_calibration(
    width: int = DEMO_WIDTH,
    height: int = DEMO_HEIGHT,
    focal_px: float = DEMO_FOCAL_PX,
    baseline_m: float = DEMO_BASELINE_M,
) -> Calibration:
    """与 :class:`DemoScene` 匹配的内置标定参数。"""
    return Calibration.demo(width=width, height=height, focal_px=focal_px, baseline_m=baseline_m)


class DemoScene:
    """按时间生成一对已校正的合成双目 BGR 图像。"""

    def __init__(
        self,
        width: int = DEMO_WIDTH,
        height: int = DEMO_HEIGHT,
        focal_px: float = DEMO_FOCAL_PX,
        baseline_m: float = DEMO_BASELINE_M,
        seed: int = 7,
    ) -> None:
        if width < 160 or height < 120:
            raise ValueError("演示场景分辨率过小（至少 160×120）")
        self.width = int(width)
        self.height = int(height)
        self.focal_px = float(focal_px)
        self.baseline_m = float(baseline_m)
        self.calibration = demo_calibration(self.width, self.height, self.focal_px, self.baseline_m)
        self.wall_disparity = self.focal_px * self.baseline_m / WALL_DEPTH_M
        self.ball_disparity = self.focal_px * self.baseline_m / BALL_DEPTH_M
        self.ball_radius = max(24, int(round(BALL_RADIUS_PX * self.height / 480.0)))
        self._rng = np.random.default_rng(seed)
        self._texture = self._make_wall_texture()
        self._sprite, self._mask = self._make_ball_sprite()
        self._grid_x, self._grid_y = np.meshgrid(
            np.arange(self.width, dtype=np.float32), np.arange(self.height, dtype=np.float32)
        )

    # ------------------------------------------------------------------ #
    # 资源生成
    # ------------------------------------------------------------------ #
    def _make_wall_texture(self) -> np.ndarray:
        w, h = self.width * 2, self.height
        rng = self._rng
        # 纵向渐变底色（暖调深蓝 → 青绿），给 SGBM 提供稳定的低频纹理
        top = np.array([70, 40, 22], np.float32)
        bottom = np.array([28, 92, 110], np.float32)
        ramp = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        tex = np.broadcast_to(top * (1 - ramp) + bottom * ramp, (h, w, 3)).astype(np.float32).copy()
        colors = [
            (60, 190, 250), (120, 230, 140), (240, 170, 70), (90, 120, 250),
            (230, 100, 200), (250, 240, 210), (40, 200, 200), (180, 110, 255),
        ]
        for _ in range(260):
            color = colors[int(rng.integers(0, len(colors)))]
            color = tuple(int(c * rng.uniform(0.55, 1.0)) for c in color)
            kind = int(rng.integers(0, 3))
            cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
            if kind == 0:
                r = int(rng.integers(6, 46))
                cv2.circle(tex, (cx, cy), r, color, -1, lineType=cv2.LINE_AA)
            elif kind == 1:
                rw, rh = int(rng.integers(10, 90)), int(rng.integers(8, 60))
                cv2.rectangle(tex, (cx - rw // 2, cy - rh // 2), (cx + rw // 2, cy + rh // 2), color, -1)
            else:
                r = int(rng.integers(10, 36))
                pts = np.array([[cx, cy - r], [cx - r, cy + r], [cx + r, cy + r]], np.int32)
                cv2.fillPoly(tex, [pts], color, lineType=cv2.LINE_AA)
        # 细网格线增强高频纹理
        for gx in range(0, w, 64):
            cv2.line(tex, (gx, 0), (gx, h), (200, 200, 200), 1)
        for gy in range(0, h, 64):
            cv2.line(tex, (0, gy), (w, gy), (200, 200, 200), 1)
        tex = np.clip(tex, 0, 255).astype(np.uint8)
        return cv2.GaussianBlur(tex, (3, 3), 0)

    def _make_ball_sprite(self) -> tuple[np.ndarray, np.ndarray]:
        r = self.ball_radius
        size = 2 * r + 1
        sprite = np.zeros((size, size, 3), np.uint8)
        center = (r, r)
        ring_colors = [(40, 60, 235), (40, 200, 250), (90, 230, 140), (230, 120, 60), (200, 90, 240)]
        cv2.circle(sprite, center, r, ring_colors[0], -1, lineType=cv2.LINE_AA)
        k = 1
        rad = int(r * 0.82)
        while rad > 6:
            cv2.circle(sprite, center, rad, ring_colors[k % len(ring_colors)], -1, lineType=cv2.LINE_AA)
            rad = int(rad * 0.72)
            k += 1
        # 高光与小圆点，增加纹理细节
        cv2.circle(sprite, (int(r * 0.55), int(r * 0.5)), max(3, r // 9), (245, 245, 245), -1, lineType=cv2.LINE_AA)
        for i in range(12):
            ang = i * math.pi / 6.0
            px = int(r + math.cos(ang) * r * 0.9)
            py = int(r + math.sin(ang) * r * 0.9)
            cv2.circle(sprite, (px, py), max(2, r // 12), (255, 255, 255), -1, lineType=cv2.LINE_AA)
        mask = np.zeros((size, size), np.uint8)
        cv2.circle(mask, center, r, 255, -1, lineType=cv2.LINE_AA)
        return sprite, mask

    # ------------------------------------------------------------------ #
    # 渲染
    # ------------------------------------------------------------------ #
    def ball_center(self, t: float) -> tuple[int, int]:
        cx = self.width * 0.5 + 0.22 * self.width * math.sin(0.9 * t)
        cy = self.height * 0.5 + 30.0 * math.sin(0.6 * t + 0.5)
        r = self.ball_radius + 3
        cx = float(np.clip(cx, r + 2, self.width - r - 2))
        cy = float(np.clip(cy, r + 2, self.height - r - 2))
        return int(round(cx)), int(round(cy))

    def render(self, t: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """返回 ``(left_bgr, right_bgr)``，均为 H×W×3 uint8 且已行对齐。"""
        w, h = self.width, self.height
        offset = int((t * 60.0) % w)
        left = self._texture[:, offset:offset + w].copy()

        cx, cy = self.ball_center(t)
        r = self.ball_radius
        x0, y0 = cx - r, cy - r
        sprite, mask = self._sprite, self._mask
        roi = left[y0:y0 + sprite.shape[0], x0:x0 + sprite.shape[1]]
        alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
        roi[:] = (roi.astype(np.float32) * (1.0 - alpha) + sprite.astype(np.float32) * alpha).astype(np.uint8)

        disparity = np.full((h, w), self.wall_disparity, dtype=np.float32)
        disparity[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]][mask > 127] = self.ball_disparity
        # right(x) = left(x + d)
        map_x = self._grid_x + disparity
        map_y = self._grid_y
        right = cv2.remap(left, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return left, right

    def ground_truth_depth(self) -> dict[str, float]:
        """场景中两类目标的真实深度（米）。"""
        return {"wall_m": WALL_DEPTH_M, "ball_m": BALL_DEPTH_M}
