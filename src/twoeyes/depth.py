"""视差与深度估计。

核心公式::

    depth = focal_px * baseline_m / disparity_px

- ``focal_px``  校正后左目相机焦距（像素）
- ``baseline_m`` 两目光心间距（米）
- ``disparity_px`` 左目到右目的水平视差（像素，左目图中同一点在右目图中偏左）

默认使用 OpenCV 的 Semiglobal Block Matching（SGBM），也可以选择 BM，
安装 ``opencv-contrib-python`` 后还可启用 WLS 滤波。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from .calibration import Calibration
from .errors import DepthError

#: 可选的深度伪彩色映射名
COLORMAPS: tuple[str, ...] = ("turbo", "viridis", "plasma", "inferno", "jet", "magma", "rainbow", "hot")


@dataclass
class DepthConfig:
    """立体匹配参数（默认值适用于 640×480、基线 5~10 cm 的桌面级双摄）。"""

    mode: str = "sgbm"                 # "sgbm" | "bm"
    num_disparities: int = 64          # 视差搜索范围，必须是 16 的倍数
    block_size: int = 9                # 匹配块大小，必须是 >=5 的奇数
    min_disparity: int = 0             # 最小视差（通常为 0）
    uniqueness_ratio: int = 10         # 唯一性约束百分比（越大越严格）
    speckle_window_size: int = 100     # 连通区视差变化检查窗口，0 表示关闭
    speckle_range: int = 2             # 允许的视差变化范围
    disp12_max_diff: int = 1           # 左右一致性检查阈值（像素），负值关闭
    pre_filter_cap: int = 63           # 预处理截断阈值
    p1_scale: float = 8.0              # SGBM P1 = p1_scale * block_size^2
    p2_scale: float = 32.0             # SGBM P2 = p2_scale * block_size^2
    median_blur: int = 5               # 对视差做中值滤波的核大小（0/3/5）
    min_valid_disparity: float = 0.5   # 小于该值的视差视为无效
    max_depth_m: float = 5.0           # 测距 / 点云的最大深度（米）
    min_depth_m: float = 0.05          # 点云的最小深度（米）
    use_wls: bool = False              # 是否使用 ximgproc 的 WLS 滤波（可选依赖）
    wls_lambda: float = 8000.0
    wls_sigma: float = 1.5

    def validate(self) -> None:
        if self.mode not in ("sgbm", "bm"):
            raise DepthError(f"不支持的匹配模式：{self.mode!r}（可选 sgbm / bm）")
        if not isinstance(self.num_disparities, int) or self.num_disparities < 16 or self.num_disparities % 16 != 0:
            raise DepthError(f"num_disparities 必须是 16 的倍数且 >= 16，当前为 {self.num_disparities}")
        if self.num_disparities > 512:
            raise DepthError(f"num_disparities 过大：{self.num_disparities}")
        if self.block_size < 5 or self.block_size % 2 == 0 or self.block_size > 255:
            raise DepthError(f"block_size 必须是 5~255 之间的奇数，当前为 {self.block_size}")
        if self.min_disparity < 0:
            raise DepthError("min_disparity 不能为负数")
        if self.median_blur not in (0, 3, 5):
            raise DepthError("median_blur 只能是 0、3 或 5")
        if self.max_depth_m <= 0 or self.min_depth_m < 0 or self.min_depth_m >= self.max_depth_m:
            raise DepthError("深度范围无效：需要 0 <= min_depth_m < max_depth_m")
        if self.min_valid_disparity < 0:
            raise DepthError("min_valid_disparity 不能为负数")
        if self.p1_scale <= 0 or self.p2_scale <= 0 or self.p2_scale < self.p1_scale:
            raise DepthError("p1_scale / p2_scale 必须为正数，且 p2_scale >= p1_scale")
        if self.use_wls and self.mode != "sgbm":
            raise DepthError("WLS 滤波仅支持 SGBM 模式")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DepthConfig":
        try:
            cfg = cls(**data)
        except TypeError as exc:
            raise DepthError(f"深度参数包含未知字段：{exc}") from exc
        cfg.validate()
        return cfg


@dataclass
class DepthResult:
    """一帧的视差与深度结果。

    ``disparity`` 单位为像素，``depth`` 单位为米；无效像素在两者中均为 0，由 ``valid`` 标记。
    """

    disparity: np.ndarray  # float32 (H, W)
    depth: np.ndarray      # float32 (H, W)，单位米
    valid: np.ndarray      # bool (H, W)
    elapsed_ms: float = 0.0

    @property
    def valid_ratio(self) -> float:
        return float(self.valid.mean()) if self.valid.size else 0.0

    def valid_depths(self) -> np.ndarray:
        return self.depth[self.valid]

    def stats(self) -> dict[str, Any]:
        depths = self.valid_depths()
        if depths.size == 0:
            return {"valid_ratio": 0.0, "depth_min_m": None, "depth_median_m": None, "depth_max_m": None}
        return {
            "valid_ratio": round(float(self.valid.mean()), 4),
            "depth_min_m": round(float(depths.min()), 4),
            "depth_median_m": round(float(np.median(depths)), 4),
            "depth_max_m": round(float(depths.max()), 4),
        }


def disparity_to_depth(disparity: np.ndarray, focal_px: float, baseline_m: float) -> np.ndarray:
    """由视差（像素）计算深度（米）；视差 <= 0 的像素深度为 0。"""
    if focal_px <= 0 or baseline_m <= 0:
        raise DepthError("focal_px 与 baseline_m 必须为正数")
    disp = np.asarray(disparity, dtype=np.float32)
    fb = float(focal_px) * float(baseline_m)
    out = np.zeros_like(disp, dtype=np.float32)
    good = np.isfinite(disp) & (disp > 0)
    out[good] = fb / disp[good]
    return out


def _colormap_code(name: str) -> int:
    key = str(name).strip().lower()
    if key not in COLORMAPS:
        raise DepthError(f"不支持的 colormap：{name!r}（可选：{', '.join(COLORMAPS)}）")
    return int(getattr(cv2, "COLORMAP_" + key.upper()))


def colorize_depth(
    depth: np.ndarray,
    valid: np.ndarray | None = None,
    max_depth_m: float = 5.0,
    colormap: str = "turbo",
) -> np.ndarray:
    """把深度图渲染成伪彩色 BGR 图像（近处暖色、远处冷色，无效像素为黑色）。"""
    if max_depth_m <= 0:
        raise DepthError("max_depth_m 必须为正数")
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        raise DepthError("depth 必须是二维数组")
    if valid is None:
        valid = np.isfinite(depth) & (depth > 0)
    else:
        valid = np.asarray(valid, dtype=bool) & np.isfinite(depth) & (depth > 0)
    norm = np.clip(1.0 - depth / float(max_depth_m), 0.0, 1.0)
    norm8 = (norm * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(norm8, _colormap_code(colormap))
    colored[~valid] = 0
    return colored


class StereoDepth:
    """有状态的立体匹配器：封装 SGBM/BM 参数并提供 :meth:`compute`。"""

    def __init__(self, calibration: Calibration, config: DepthConfig | None = None) -> None:
        calibration.validate()
        self.calibration = calibration
        self.config = config or DepthConfig()
        self.config.validate()
        self._focal = float(calibration.focal_px)
        self._baseline = float(calibration.baseline_m)
        self._matcher: Any = None
        self._right_matcher: Any = None
        self._wls: Any = None
        self._build()

    def _build(self) -> None:
        cfg = self.config
        block = int(cfg.block_size)
        if cfg.mode == "bm":
            matcher = cv2.StereoBM_create(numDisparities=int(cfg.num_disparities), blockSize=block)
            matcher.setMinDisparity(int(cfg.min_disparity))
            matcher.setUniquenessRatio(int(cfg.uniqueness_ratio))
            matcher.setSpeckleWindowSize(int(cfg.speckle_window_size))
            matcher.setSpeckleRange(int(cfg.speckle_range))
            matcher.setPreFilterCap(int(cfg.pre_filter_cap))
            self._matcher = matcher
            self._right_matcher = None
            self._wls = None
            return

        self._matcher = cv2.StereoSGBM_create(
            minDisparity=int(cfg.min_disparity),
            numDisparities=int(cfg.num_disparities),
            blockSize=block,
            P1=int(cfg.p1_scale * block * block),
            P2=int(cfg.p2_scale * block * block),
            disp12MaxDiff=int(cfg.disp12_max_diff),
            preFilterCap=int(cfg.pre_filter_cap),
            uniquenessRatio=int(cfg.uniqueness_ratio),
            speckleWindowSize=int(cfg.speckle_window_size),
            speckleRange=int(cfg.speckle_range),
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        if cfg.use_wls:
            if not hasattr(cv2, "ximgproc"):
                raise DepthError(
                    "启用了 WLS 滤波（use_wls=True），但当前 OpenCV 不包含 ximgproc 模块。"
                    "请安装：pip install opencv-contrib-python"
                )
            self._right_matcher = cv2.ximgproc.createRightMatcher(self._matcher)
            self._wls = cv2.ximgproc.createDisparityWLSFilter(self._matcher)
            self._wls.setLambda(float(cfg.wls_lambda))
            self._wls.setSigmaColor(float(cfg.wls_sigma))

    def compute(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> DepthResult:
        """对一对已校正的左右目图像计算视差与深度。"""
        if left_bgr is None or right_bgr is None:
            raise DepthError("输入图像为空")
        if left_bgr.shape[:2] != right_bgr.shape[:2]:
            raise DepthError(f"左右目图像尺寸不一致：{left_bgr.shape[:2]} vs {right_bgr.shape[:2]}")
        cfg = self.config
        start = time.perf_counter()

        left_gray = left_bgr if left_bgr.ndim == 2 else cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        right_gray = right_bgr if right_bgr.ndim == 2 else cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
        if not left_gray.flags["C_CONTIGUOUS"]:
            left_gray = np.ascontiguousarray(left_gray)
        if not right_gray.flags["C_CONTIGUOUS"]:
            right_gray = np.ascontiguousarray(right_gray)

        raw = self._matcher.compute(left_gray, right_gray)
        if raw is None:
            raise DepthError("立体匹配失败：未得到视差图")
        if cfg.use_wls and self._wls is not None:
            right_raw = self._right_matcher.compute(right_gray, left_gray)
            raw = self._wls.filter(raw, left_gray, None, right_raw)

        disp = np.asarray(raw, dtype=np.float32) / 16.0
        disp[~np.isfinite(disp)] = 0.0
        valid = disp > float(cfg.min_valid_disparity)

        if cfg.median_blur:
            blurred = cv2.medianBlur(disp, int(cfg.median_blur))
            disp = np.where(valid, blurred, 0.0).astype(np.float32)
            valid = disp > float(cfg.min_valid_disparity)

        disp = np.where(valid, disp, 0.0).astype(np.float32)
        depth = disparity_to_depth(disp, self._focal, self._baseline)
        valid = valid & np.isfinite(depth) & (depth > 0)
        depth = np.where(valid, depth, 0.0).astype(np.float32)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return DepthResult(disparity=disp, depth=depth, valid=valid, elapsed_ms=elapsed_ms)
