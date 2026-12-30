"""像素级测距：在深度图上取局部中值视差并换算成立体坐标。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .calibration import Calibration
from .depth import DepthResult

#: 无效原因 → 中文提示
REASON_MESSAGES: dict[str, str] = {
    "no_depth": "尚未生成深度图（未标定或深度已关闭）",
    "out_of_range": "像素坐标超出图像范围",
    "no_disparity": "该位置没有有效视差，请换一个纹理丰富的位置",
    "too_far": "该位置超出最大测距距离",
    "no_depth_value": "该位置没有有效深度值，请换一个位置或靠近目标",
}


@dataclass
class Measurement:
    u: int
    v: int
    valid: bool
    distance_m: float | None = None
    depth_m: float | None = None
    disparity_px: float | None = None
    point_m: tuple[float, float, float] | None = None
    samples: int = 0
    reason: str | None = None

    @property
    def error(self) -> str | None:
        return REASON_MESSAGES.get(self.reason) if self.reason else None

    def to_dict(self) -> dict[str, Any]:
        point = None
        if self.point_m is not None:
            point = {"x": round(self.point_m[0], 4), "y": round(self.point_m[1], 4), "z": round(self.point_m[2], 4)}
        return {
            "u": self.u,
            "v": self.v,
            "valid": bool(self.valid),
            "distance_m": round(self.distance_m, 4) if self.distance_m is not None else None,
            "depth_m": round(self.depth_m, 4) if self.depth_m is not None else None,
            "disparity_px": round(self.disparity_px, 3) if self.disparity_px is not None else None,
            "point": point,
            "samples": int(self.samples),
            "reason": self.reason,
            "error": self.error,
        }


def measure_pixel(
    result: DepthResult | None,
    calibration: Calibration,
    u: float,
    v: float,
    *,
    max_depth_m: float | None = None,
    patch_radius: int = 2,
) -> Measurement:
    """测量校正后左目图像中像素 ``(u, v)`` 对应目标到相机光心的距离。

    在 ``(2*patch_radius+1)^2`` 的邻域内对有效视差取中值，再按
    ``depth = fx * baseline / disparity`` 计算 Z，并按校正投影矩阵反算 X、Y。
    返回 ``distance_m = sqrt(X^2 + Y^2 + Z^2)``（米）。
    """
    if patch_radius < 0:
        raise ValueError("patch_radius 不能为负数")
    ui, vi = int(round(float(u))), int(round(float(v)))
    if result is None:
        return Measurement(u=ui, v=vi, valid=False, reason="no_depth")
    depth = result.depth
    if depth.ndim != 2:
        return Measurement(u=ui, v=vi, valid=False, reason="no_depth")
    h, w = depth.shape
    if not (0 <= ui < w and 0 <= vi < h):
        return Measurement(u=ui, v=vi, valid=False, reason="out_of_range")

    x0, x1 = max(0, ui - patch_radius), min(w, ui + patch_radius + 1)
    y0, y1 = max(0, vi - patch_radius), min(h, vi + patch_radius + 1)
    disp_patch = result.disparity[y0:y1, x0:x1]
    valid_patch = result.valid[y0:y1, x0:x1] & np.isfinite(disp_patch) & (disp_patch > 0)
    samples = int(valid_patch.sum())
    if samples == 0:
        return Measurement(u=ui, v=vi, valid=False, reason="no_disparity")

    disp = float(np.median(disp_patch[valid_patch]))
    focal = float(calibration.focal_px)
    baseline = float(calibration.baseline_m)
    if disp <= 0 or focal <= 0 or baseline <= 0:
        return Measurement(u=ui, v=vi, valid=False, reason="no_disparity", samples=samples)
    z = focal * baseline / disp
    fx = float(calibration.P1[0, 0])
    fy = float(calibration.P1[1, 1]) if abs(calibration.P1[1, 1]) > 1e-12 else focal
    cx = float(calibration.P1[0, 2])
    cy = float(calibration.P1[1, 2])
    x = (ui - cx) * z / fx
    y = (vi - cy) * z / fy
    distance = math.sqrt(x * x + y * y + z * z)
    if not math.isfinite(distance) or distance <= 0:
        return Measurement(u=ui, v=vi, valid=False, reason="no_disparity", samples=samples)
    if max_depth_m is not None and distance > float(max_depth_m):
        return Measurement(u=ui, v=vi, valid=False, samples=samples, reason="too_far")

    return Measurement(
        u=ui, v=vi, valid=True,
        distance_m=float(distance),
        depth_m=float(z),
        disparity_px=disp,
        point_m=(float(x), float(y), float(z)),
        samples=samples,
    )


def measure_depth_pixel(
    result: DepthResult | None,
    calibration: Calibration | None,
    u: float,
    v: float,
    *,
    max_depth_m: float | None = None,
    patch_radius: int = 2,
) -> Measurement:
    """测量原生深度图（米制，如 Orbbec Astra）中像素 ``(u, v)`` 到相机光心的距离。

    与 :func:`measure_pixel`（基于视差）不同，这里直接对深度邻域取中值（米），
    再用相机内参反算 X、Y，得到欧氏距离。``disparity_px`` 在原生深度模式下为 ``None``。
    """
    if patch_radius < 0:
        raise ValueError("patch_radius 不能为负数")
    ui, vi = int(round(float(u))), int(round(float(v)))
    if result is None or result.depth is None or result.depth.ndim != 2:
        return Measurement(u=ui, v=vi, valid=False, reason="no_depth")
    if calibration is None:
        return Measurement(u=ui, v=vi, valid=False, reason="no_depth")
    depth = np.asarray(result.depth, dtype=np.float32)
    h, w = depth.shape
    if not (0 <= ui < w and 0 <= vi < h):
        return Measurement(u=ui, v=vi, valid=False, reason="out_of_range")
    x0, x1 = max(0, ui - patch_radius), min(w, ui + patch_radius + 1)
    y0, y1 = max(0, vi - patch_radius), min(h, vi + patch_radius + 1)
    depth_patch = depth[y0:y1, x0:x1]
    valid_patch = np.asarray(result.valid[y0:y1, x0:x1], dtype=bool) & np.isfinite(depth_patch) & (depth_patch > 0)
    samples = int(valid_patch.sum())
    if samples == 0:
        return Measurement(u=ui, v=vi, valid=False, reason="no_depth_value")
    z = float(np.median(depth_patch[valid_patch]))
    fx = float(calibration.P1[0, 0])
    fy = float(calibration.P1[1, 1]) if abs(calibration.P1[1, 1]) > 1e-12 else fx
    cx = float(calibration.P1[0, 2])
    cy = float(calibration.P1[1, 2])
    if fx <= 0 or fy <= 0 or z <= 0:
        return Measurement(u=ui, v=vi, valid=False, reason="no_depth_value", samples=samples)
    x = (ui - cx) * z / fx
    y = (vi - cy) * z / fy
    distance = math.sqrt(x * x + y * y + z * z)
    if not math.isfinite(distance) or distance <= 0:
        return Measurement(u=ui, v=vi, valid=False, reason="no_depth_value", samples=samples)
    if max_depth_m is not None and distance > float(max_depth_m):
        return Measurement(u=ui, v=vi, valid=False, samples=samples, reason="too_far")
    return Measurement(
        u=ui, v=vi, valid=True,
        distance_m=float(distance), depth_m=float(z),
        disparity_px=None, point_m=(float(x), float(y), float(z)), samples=samples,
    )
