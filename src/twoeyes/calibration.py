"""双目相机标定：棋盘格角点检测、内参/外参求解、立体校正与参数持久化。

典型用法::

    from twoeyes.calibration import calibrate_from_images, Calibration

    calib, stats = calibrate_from_images(left_files, right_files, pattern_size=(9, 6), square_size_m=0.025)
    calib.save("calibration.json")

    calib = Calibration.load("calibration.json")
    depth = calib.focal_px * calib.baseline_m / disparity_px   # 深度估算公式
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from .errors import CalibrationError

CALIBRATION_FORMAT = "2eyes-calibration/1"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
def _as_gray(source: Any) -> np.ndarray:
    """把路径或 ndarray 统一转成 uint8 灰度图。"""
    if isinstance(source, (str, Path)):
        image = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise CalibrationError(f"无法读取图像：{source}")
        return image
    image = np.asarray(source)
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.ndim == 3 and image.shape[2] in (3, 4):
        code = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(image, code)
    raise CalibrationError(f"不支持的图像数组形状：{image.shape}")


def _object_points(pattern_size: tuple[int, int], square_size_m: float) -> np.ndarray:
    cols, rows = pattern_size
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_m)
    return objp


def detect_corners(image: Any, pattern_size: tuple[int, int] = (9, 6)) -> np.ndarray | None:
    """在图像中检测棋盘格内角点。

    优先使用鲁棒性更好的 ``findChessboardCornersSB``（亚像素精度），失败时退回
    经典的 ``findChessboardCorners`` + ``cornerSubPix``。

    Returns:
        ``(N, 2)`` float32 角点像素坐标；未检测到返回 ``None``。
    """
    cols, rows = int(pattern_size[0]), int(pattern_size[1])
    if cols < 2 or rows < 2:
        raise CalibrationError(f"棋盘格内角点尺寸无效：{pattern_size}（例如 9x6 表示 9 列 6 行内角点）")
    gray = _as_gray(image)
    pattern = (cols, rows)

    corners = None
    if hasattr(cv2, "findChessboardCornersSB"):
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        try:
            ok, found = cv2.findChessboardCornersSB(gray, pattern, flags=flags)
        except cv2.error:
            ok = False
        if ok:
            corners = np.asarray(found, np.float32).reshape(-1, 1, 2)

    if corners is None:
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        ok, found = cv2.findChessboardCorners(gray, pattern, flags=flags)
        if ok:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01)
            corners = cv2.cornerSubPix(gray, np.asarray(found, np.float32), (11, 11), (-1, -1), criteria)

    if corners is None:
        return None
    corners = np.asarray(corners, np.float32).reshape(-1, 2)
    if corners.shape[0] != cols * rows:
        return None
    return _canonical_order(corners, (cols, rows))


def _canonical_order(corners: np.ndarray, pattern_size: tuple[int, int]) -> np.ndarray:
    """统一角点排列方向，避免检测器在部分姿态下返回倒序排列。

    约定：棋盘格 +x 方向（角点 0 → 角点 cols-1）在图像中朝右；若该方向接近竖直，
    则要求 +y 方向（角点 0 → 下一行首角点）朝下。倒序排列等价于棋盘格绕法线
    旋转 180°，是合法的刚体变换，因此两种排列都能用于内参标定——前提是同一组
    图像中保持一致，否则标定会失败或外参错误。
    """
    cols, rows = int(pattern_size[0]), int(pattern_size[1])
    if corners.shape[0] != cols * rows or cols < 2 or rows < 2:
        return corners
    ex = corners[cols - 1] - corners[0]
    ey = corners[(rows - 1) * cols] - corners[0]
    if ex[0] < -1e-6 or (abs(ex[0]) <= 1e-6 and ey[1] < 0):
        return corners[::-1].copy()
    return corners


def _reconcile_pair(
    lc: np.ndarray, rc: np.ndarray, pattern_size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """保证左右目角点排列方向一致（立体标定要求同名角点一一对应）。"""
    cols, rows = int(pattern_size[0]), int(pattern_size[1])
    lc = np.asarray(lc, np.float32).reshape(-1, 2)
    rc = np.asarray(rc, np.float32).reshape(-1, 2)
    if lc.shape[0] == cols * rows and rc.shape[0] == cols * rows and cols >= 2 and rows >= 2:
        ex_l = lc[cols - 1] - lc[0]
        ex_r = rc[cols - 1] - rc[0]
        if float(np.dot(ex_l, ex_r)) < 0:
            rc = rc[::-1].copy()
    return lc, rc


def _reprojection_rms(
    objp: np.ndarray,
    corners: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> float:
    projected, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
    projected = projected.reshape(-1, 2)
    err = projected - corners.reshape(-1, 2)
    return float(math.sqrt(float(np.mean(np.sum(err * err, axis=1)))))


def find_image_pairs(left_dir: str | Path, right_dir: str | Path) -> tuple[list[Path], list[Path]]:
    """按文件名排序配对两个目录里的左右目图像。

    要求两个目录中的图像数量相同，按排序后的顺序一一配对。
    """
    left_dir, right_dir = Path(left_dir), Path(right_dir)
    for d in (left_dir, right_dir):
        if not d.is_dir():
            raise CalibrationError(f"目录不存在：{d}")
    left = sorted(p for p in left_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file())
    right = sorted(p for p in right_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file())
    if not left or not right:
        raise CalibrationError(f"目录中没有图像文件：{left_dir if not left else right_dir}")
    if len(left) != len(right):
        raise CalibrationError(
            f"左右目图像数量不一致：{len(left)} vs {len(right)}。"
            "请保证两个文件夹中的图像按文件名排序后一一对应。"
        )
    return left, right


# --------------------------------------------------------------------------- #
# 标定参数
# --------------------------------------------------------------------------- #
def _mat(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != shape:
        raise CalibrationError(f"标定字段 {name} 形状应为 {shape}，实际为 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise CalibrationError(f"标定字段 {name} 包含非有限数值")
    return arr


@dataclass
class Calibration:
    """双目相机的内参、外参与立体校正参数。

    长度单位统一为米：只要标定时传入的棋盘格方格边长以米为单位，
    ``baseline_m``、``T`` 以及后续的深度/点云就都是米。
    """

    image_size: tuple[int, int]
    K1: np.ndarray
    d1: np.ndarray
    K2: np.ndarray
    d2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    roi1: tuple[int, int, int, int] | None = None
    roi2: tuple[int, int, int, int] | None = None
    rms_stereo: float = 0.0
    rms_left: float = 0.0
    rms_right: float = 0.0
    views: int = 0
    square_size_m: float | None = None
    pattern: tuple[int, int] | None = None
    created: str = ""
    per_view_rms: list[float] = field(default_factory=list)
    #: True 表示这组参数描述的是「原生深度相机」（如 Orbbec Astra，只有内参、没有基线），
    #: 此时 T / baseline_m 为 0 也是合法的。
    native_depth: bool = False

    # ------------------------------------------------------------------ #
    # 派生属性
    # ------------------------------------------------------------------ #
    @property
    def baseline_m(self) -> float:
        """两目相机光心间距（米）。"""
        return float(np.linalg.norm(np.asarray(self.T, dtype=np.float64).reshape(3)))

    @property
    def focal_px(self) -> float:
        """校正后左目相机的等效焦距（像素）。"""
        return float(self.P1[0, 0])

    @property
    def cx(self) -> float:
        return float(self.P1[0, 2])

    @property
    def cy(self) -> float:
        return float(self.P1[1, 2])

    @property
    def depth_range(self) -> tuple[float, float]:
        """由 ``fx * B / d`` 推导的可测深度范围（假设有效视差在 [1, 255] px）。"""
        fb = self.focal_px * self.baseline_m
        if fb <= 0:
            return (0.0, 0.0)
        return (fb / 255.0, fb / 1.0)

    def summary(self) -> dict[str, Any]:
        return {
            "image_size": list(self.image_size),
            "views": self.views,
            "baseline_mm": round(self.baseline_m * 1000.0, 3),
            "focal_px": round(self.focal_px, 2),
            "rms_left_px": round(float(self.rms_left), 4),
            "rms_right_px": round(float(self.rms_right), 4),
            "rms_stereo_px": round(float(self.rms_stereo), 4),
            "square_size_m": self.square_size_m,
            "pattern": list(self.pattern) if self.pattern else None,
            "created": self.created,
            "native_depth": bool(self.native_depth),
        }

    # ------------------------------------------------------------------ #
    # 校验与序列化
    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        size = tuple(self.image_size)
        if len(size) != 2 or int(size[0]) <= 0 or int(size[1]) <= 0:
            raise CalibrationError(f"image_size 无效：{self.image_size}")
        self.image_size = (int(size[0]), int(size[1]))
        self.K1 = _mat(self.K1, (3, 3), "K1")
        self.K2 = _mat(self.K2, (3, 3), "K2")
        self.d1 = np.asarray(self.d1, dtype=np.float64).reshape(-1)
        self.d2 = np.asarray(self.d2, dtype=np.float64).reshape(-1)
        if self.d1.size == 0 or self.d2.size == 0:
            raise CalibrationError("标定字段 d1/d2 不能为空")
        if not (np.all(np.isfinite(self.d1)) and np.all(np.isfinite(self.d2))):
            raise CalibrationError("标定字段 d1/d2 包含非有限数值")
        self.R = _mat(self.R, (3, 3), "R")
        self.T = _mat(self.T, (3, 1), "T")
        self.R1 = _mat(self.R1, (3, 3), "R1")
        self.R2 = _mat(self.R2, (3, 3), "R2")
        self.P1 = _mat(self.P1, (3, 4), "P1")
        self.P2 = _mat(self.P2, (3, 4), "P2")
        self.Q = _mat(self.Q, (4, 4), "Q")
        if self.P1[0, 0] <= 0:
            raise CalibrationError("标定参数无效：焦距或基线必须为正数")
        if self.native_depth:
            if self.P2[0, 0] <= 0 or not np.all(np.isfinite(self.Q)):
                raise CalibrationError("标定参数无效：焦距或基线必须为正数")
        else:
            if not np.isfinite(self.baseline_m) or self.baseline_m <= 0:
                raise CalibrationError("标定参数无效：焦距或基线必须为正数")
            if not (np.isfinite(self.Q[3, 2]) and abs(self.Q[3, 2]) > 1e-12):
                raise CalibrationError("标定参数无效：投影矩阵 Q 缺少基线信息")

    def to_dict(self) -> dict[str, Any]:
        def l(values: np.ndarray) -> Any:
            return np.asarray(values, dtype=np.float64).tolist()

        return {
            "format": CALIBRATION_FORMAT,
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "K1": l(self.K1), "d1": l(self.d1),
            "K2": l(self.K2), "d2": l(self.d2),
            "R": l(self.R), "T": l(self.T),
            "R1": l(self.R1), "R2": l(self.R2),
            "P1": l(self.P1), "P2": l(self.P2),
            "Q": l(self.Q),
            "roi1": list(self.roi1) if self.roi1 else None,
            "roi2": list(self.roi2) if self.roi2 else None,
            "rms_stereo": float(self.rms_stereo),
            "rms_left": float(self.rms_left),
            "rms_right": float(self.rms_right),
            "per_view_rms": [float(x) for x in self.per_view_rms],
            "views": int(self.views),
            "square_size_m": self.square_size_m,
            "pattern": list(self.pattern) if self.pattern else None,
            "created": self.created,
            "baseline_m": self.baseline_m,
            "focal_px": self.focal_px,
            "native_depth": bool(self.native_depth),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Calibration":
        if not isinstance(data, dict):
            raise CalibrationError("标定文件格式错误：顶层应为 JSON 对象")
        fmt = data.get("format")
        if fmt != CALIBRATION_FORMAT:
            raise CalibrationError(f"不支持的标定文件格式：{fmt!r}（期望 {CALIBRATION_FORMAT!r}）")
        try:
            size = data["image_size"]
            calib = cls(
                image_size=(int(size[0]), int(size[1])),
                K1=np.asarray(data["K1"], dtype=np.float64),
                d1=np.asarray(data["d1"], dtype=np.float64).reshape(-1),
                K2=np.asarray(data["K2"], dtype=np.float64),
                d2=np.asarray(data["d2"], dtype=np.float64).reshape(-1),
                R=np.asarray(data["R"], dtype=np.float64),
                T=np.asarray(data["T"], dtype=np.float64).reshape(3, 1),
                R1=np.asarray(data["R1"], dtype=np.float64),
                R2=np.asarray(data["R2"], dtype=np.float64),
                P1=np.asarray(data["P1"], dtype=np.float64),
                P2=np.asarray(data["P2"], dtype=np.float64),
                Q=np.asarray(data["Q"], dtype=np.float64),
                roi1=tuple(data["roi1"]) if data.get("roi1") else None,
                roi2=tuple(data["roi2"]) if data.get("roi2") else None,
                rms_stereo=float(data.get("rms_stereo", 0.0)),
                rms_left=float(data.get("rms_left", 0.0)),
                rms_right=float(data.get("rms_right", 0.0)),
                views=int(data.get("views", 0)),
                square_size_m=data.get("square_size_m"),
                pattern=tuple(data["pattern"]) if data.get("pattern") else None,
                created=str(data.get("created", "")),
                per_view_rms=[float(x) for x in data.get("per_view_rms", [])],
                native_depth=bool(data.get("native_depth", False)),
            )
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise CalibrationError(f"标定文件缺少或含有非法字段：{exc}") from exc
        calib.validate()
        return calib

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        path = Path(path)
        if not path.is_file():
            raise CalibrationError(f"找不到标定文件：{path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CalibrationError(f"标定文件不是合法 JSON：{path}（{exc}）") from exc
        return cls.from_dict(data)

    # ------------------------------------------------------------------ #
    # 校正映射 / 投影
    # ------------------------------------------------------------------ #
    def rectify_maps(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """计算左右目的重映射表 ``(map1x, map1y, map2x, map2y)``（float32）。"""
        size = (int(self.image_size[0]), int(self.image_size[1]))
        map1x, map1y = cv2.initUndistortRectifyMap(
            self.K1, self.d1, self.R1, self.P1[:, :3], size, cv2.CV_32FC1
        )
        map2x, map2y = cv2.initUndistortRectifyMap(
            self.K2, self.d2, self.R2, self.P2[:, :3], size, cv2.CV_32FC1
        )
        return map1x, map1y, map2x, map2y

    def rectify_points(
        self, points_left: np.ndarray, points_right: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """把原始图像像素坐标变换到校正后的像素坐标（float32 (N,2)）。"""
        left = np.asarray(points_left, np.float32).reshape(-1, 1, 2)
        out_left = cv2.undistortPoints(left, self.K1, self.d1, R=self.R1, P=self.P1[:, :3]).reshape(-1, 2)
        if points_right is None:
            return out_left, None
        right = np.asarray(points_right, np.float32).reshape(-1, 1, 2)
        out_right = cv2.undistortPoints(right, self.K2, self.d2, R=self.R2, P=self.P2[:, :3]).reshape(-1, 2)
        return out_left, out_right

    # ------------------------------------------------------------------ #
    # 原生深度相机（如 Orbbec Astra）的纯内参参数
    # ------------------------------------------------------------------ #
    @classmethod
    def for_native_depth(
        cls,
        width: int = 640,
        height: int = 480,
        focal_px: float = 520.0,
        cx: float | None = None,
        cy: float | None = None,
    ) -> "Calibration":
        """构造原生深度相机（结构光 / ToF，深度由相机内部计算）的纯内参标定。

        此类相机没有双目基线：``T = 0``，深度图以米为单位直接给出。参数用于
        点云反投影与斜向距离计算；焦距/主点为近似值时可在 CLI 用 ``--astra-focal`` 覆盖。
        """
        if width <= 0 or height <= 0 or focal_px <= 0:
            raise CalibrationError("原生深度相机参数必须为正数")
        cx = width / 2.0 if cx is None else float(cx)
        cy = height / 2.0 if cy is None else float(cy)
        K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        eye = np.eye(3, dtype=np.float64)
        P = np.array([[focal_px, 0.0, cx, 0.0], [0.0, focal_px, cy, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
        calib = cls(
            image_size=(int(width), int(height)),
            K1=K.copy(), d1=np.zeros(5), K2=K.copy(), d2=np.zeros(5),
            R=eye.copy(), T=np.zeros((3, 1)),
            R1=eye.copy(), R2=eye.copy(),
            P1=P.copy(), P2=P.copy(), Q=np.eye(4),
            roi1=(0, 0, int(width), int(height)),
            roi2=(0, 0, int(width), int(height)),
            created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            native_depth=True,
        )
        calib.validate()
        return calib

    # ------------------------------------------------------------------ #
    # 无硬件演示用标定
    # ------------------------------------------------------------------ #
    @classmethod
    def demo(
        cls,
        width: int = 640,
        height: int = 480,
        focal_px: float = 520.0,
        baseline_m: float = 0.06,
    ) -> "Calibration":
        """构造一组理想（零畸变、平行光轴）的合成相机参数，供 demo/测试使用。"""
        if width <= 0 or height <= 0 or focal_px <= 0 or baseline_m <= 0:
            raise CalibrationError("demo 标定参数必须为正数")
        cx, cy = width / 2.0, height / 2.0
        K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        eye = np.eye(3, dtype=np.float64)
        P1 = np.array([[focal_px, 0.0, cx, 0.0], [0.0, focal_px, cy, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
        P2 = np.array(
            [[focal_px, 0.0, cx, -focal_px * baseline_m], [0.0, focal_px, cy, 0.0], [0.0, 0.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        Q = np.array(
            [
                [1.0, 0.0, 0.0, -cx],
                [0.0, 1.0, 0.0, -cy],
                [0.0, 0.0, 0.0, focal_px],
                [0.0, 0.0, 1.0 / baseline_m, 0.0],
            ],
            dtype=np.float64,
        )
        calib = cls(
            image_size=(int(width), int(height)),
            K1=K.copy(), d1=np.zeros(5), K2=K.copy(), d2=np.zeros(5),
            R=eye.copy(), T=np.array([[-baseline_m], [0.0], [0.0]]),
            R1=eye.copy(), R2=eye.copy(),
            P1=P1, P2=P2, Q=Q,
            roi1=(0, 0, int(width), int(height)),
            roi2=(0, 0, int(width), int(height)),
            rms_stereo=0.0, rms_left=0.0, rms_right=0.0,
            views=0, square_size_m=None, pattern=None,
            created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        calib.validate()
        return calib


# --------------------------------------------------------------------------- #
# 标定流程
# --------------------------------------------------------------------------- #
def calibrate_from_corners(
    left_corners: Sequence[np.ndarray],
    right_corners: Sequence[np.ndarray],
    image_size: tuple[int, int],
    pattern_size: tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
) -> Calibration:
    """由已检测到的左右目角点直接求解标定参数。

    1. 分别用 ``calibrateCamera`` 估计各目内参与畸变；
    2. 用 ``stereoCalibrate(CALIB_FIX_INTRINSIC)`` 固定内参求相对位姿 R、T；
    3. 用 ``stereoRectify(CALIB_ZERO_DISPARITY, alpha=0)`` 计算校正参数。
    """
    if len(left_corners) != len(right_corners):
        raise CalibrationError("左右目角点数量不一致")
    n = len(left_corners)
    if n < 3:
        raise CalibrationError(f"至少需要 3 对有效棋盘格图像，当前只有 {n} 对（建议 15~25 对）")
    if square_size_m <= 0:
        raise CalibrationError("棋盘格方格边长（米）必须为正数")

    cols, rows = int(pattern_size[0]), int(pattern_size[1])
    expected = cols * rows
    objp = _object_points((cols, rows), square_size_m)
    objpoints = [objp.copy() for _ in range(n)]
    left_pts: list[np.ndarray] = []
    right_pts: list[np.ndarray] = []
    for i, (lc, rc) in enumerate(zip(left_corners, right_corners)):
        lc = np.asarray(lc, np.float32).reshape(-1, 2)
        rc = np.asarray(rc, np.float32).reshape(-1, 2)
        if lc.shape[0] != expected or rc.shape[0] != expected:
            raise CalibrationError(f"第 {i} 对图像的角点数量与棋盘格不符（期望 {expected}）")
        lc, rc = _reconcile_pair(lc, rc, (cols, rows))
        left_pts.append(lc.reshape(-1, 1, 2))
        right_pts.append(rc.reshape(-1, 1, 2))

    size = (int(image_size[0]), int(image_size[1]))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-6)

    rms_l, K1, d1, rvecs1, tvecs1 = cv2.calibrateCamera(objpoints, left_pts, size, None, None, criteria=criteria)[:5]
    rms_r, K2, d2, rvecs2, tvecs2 = cv2.calibrateCamera(objpoints, right_pts, size, None, None, criteria=criteria)[:5]

    per_view = []
    for i in range(n):
        el = _reprojection_rms(objp, left_pts[i], K1, d1, rvecs1[i], tvecs1[i])
        er = _reprojection_rms(objp, right_pts[i], K2, d2, rvecs2[i], tvecs2[i])
        per_view.append(max(el, er))

    result = cv2.stereoCalibrate(
        objpoints, left_pts, right_pts, K1, d1, K2, d2, size,
        criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC,
    )
    rms_s, K1, d1, K2, d2, R, T, _E, _F = result[:9]
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, d1, K2, d2, size, R, T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0,
    )

    calib = Calibration(
        image_size=size,
        K1=np.asarray(K1, np.float64), d1=np.asarray(d1, np.float64).reshape(-1),
        K2=np.asarray(K2, np.float64), d2=np.asarray(d2, np.float64).reshape(-1),
        R=np.asarray(R, np.float64), T=np.asarray(T, np.float64).reshape(3, 1),
        R1=np.asarray(R1, np.float64), R2=np.asarray(R2, np.float64),
        P1=np.asarray(P1, np.float64), P2=np.asarray(P2, np.float64),
        Q=np.asarray(Q, np.float64),
        roi1=tuple(int(v) for v in roi1) if roi1 is not None else None,
        roi2=tuple(int(v) for v in roi2) if roi2 is not None else None,
        rms_stereo=float(rms_s), rms_left=float(rms_l), rms_right=float(rms_r),
        views=n, square_size_m=float(square_size_m), pattern=(cols, rows),
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        per_view_rms=per_view,
    )
    calib.validate()
    return calib


def _detect_with_size(source: Any, pattern_size: tuple[int, int]) -> tuple[np.ndarray | None, tuple[int, int]]:
    gray = _as_gray(source)
    size = (int(gray.shape[1]), int(gray.shape[0]))
    return detect_corners(gray, pattern_size), size


def calibrate_from_images(
    left_sources: Sequence[Any],
    right_sources: Sequence[Any],
    pattern_size: tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
    progress: Callable[[int, int, bool], None] | None = None,
) -> tuple[Calibration, dict[str, Any]]:
    """从左右目图像（文件路径或 ndarray）自动检测角点并完成标定。

    Returns:
        ``(calibration, stats)``，``stats`` 包含 ``total/used/failed/used_indices``。
    """
    if len(left_sources) != len(right_sources):
        raise CalibrationError(f"左右目图像数量不一致：{len(left_sources)} vs {len(right_sources)}")
    total = len(left_sources)
    if total < 3:
        raise CalibrationError(f"至少需要 3 对图像，当前只有 {total} 对（建议 15~25 对）")

    left_corners: list[np.ndarray] = []
    right_corners: list[np.ndarray] = []
    used_indices: list[int] = []
    failed: list[int] = []
    image_size: tuple[int, int] | None = None

    for i, (ls, rs) in enumerate(zip(left_sources, right_sources)):
        lc, lsize = _detect_with_size(ls, pattern_size)
        rc, _ = _detect_with_size(rs, pattern_size)
        ok = lc is not None and rc is not None
        if ok:
            left_corners.append(lc)  # type: ignore[arg-type]
            right_corners.append(rc)  # type: ignore[arg-type]
            used_indices.append(i)
            if image_size is None:
                image_size = lsize
        else:
            failed.append(i)
        if progress is not None:
            progress(i + 1, total, ok)

    if len(used_indices) < 3 or image_size is None:
        raise CalibrationError(
            f"仅检测到 {len(used_indices)} 对有效棋盘格图像（共 {total} 对），至少需要 3 对。"
            "请检查棋盘格行列数是否填写正确、画面是否清晰、棋盘格是否完整入镜。"
        )

    calib = calibrate_from_corners(left_corners, right_corners, image_size, pattern_size, square_size_m)
    stats = {
        "total": total,
        "used": len(used_indices),
        "failed": failed,
        "used_indices": used_indices,
    }
    return calib, stats
