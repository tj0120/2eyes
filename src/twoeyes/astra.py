"""Orbbec Astra（初代，OpenNI 协议）原生深度源 —— 可选功能。

Astra 是**结构光深度相机**而不是双目相机：深度由相机内部计算，本模块通过 OpenNI2
直接读取深度流（1 mm 精度，换算为米）与已配准的彩色流，不再需要标定棋盘格或立体匹配。

依赖（均为可选）：

- Python 绑定：``pip install -e ".[astra]"``（即 ``openni==2.3.0``，提供 ``openni2`` API）
- OpenNI2 运行时目录（含 ``libOpenNI2.dylib`` / ``libOpenNI2.so`` 与 ``OpenNI2/Drivers``）：
  用 ``--openni-dist`` 或环境变量 ``ASTRA_OPENNI2_DIST`` 指定，默认查找
  ``~/.local/share/2eyes/astra/openni2``。

Apple Silicon macOS 的官方 SDK 已不支持初代 Astra（USB ``2bc5:0401``）；可参考社区项目
`2urn/orbbec-astra-apple-silicon <https://github.com/2urn/orbbec-astra-apple-silicon>`__
的 OpenNI2 arm64 补丁自行编译，然后按 README 的「Astra 原生深度相机」章节放置运行时目录。
Windows / Linux x64 可使用 Orbbec 官方 OpenNI2 SDK 的运行时目录。
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np

from .calibration import Calibration
from .capture import NativeDepthFrame
from .errors import CaptureError

#: 默认的 OpenNI2 运行时放置位置
DEFAULT_OPENNI_DIST = Path.home() / ".local/share/2eyes/astra/openni2"
#: Astra 彩色/配准后深度图的典型焦距（像素）；精确点云可通过 --astra-focal 覆盖
DEFAULT_ASTRA_FOCAL_PX = 520.0
#: 深度有效上限（米）：Astra 标称 0.4~8 m，超过视为无效/噪声
DEFAULT_MAX_DEPTH_M = 8.0


def resolve_openni_dist(openni_dist: str | Path | None = None) -> Path:
    """定位 OpenNI2 运行时目录。

    显式传入的 ``openni_dist`` 具有最高优先级且不会回退（路径无效直接报错）；
    未传入时依次尝试环境变量 ``ASTRA_OPENNI2_DIST`` 与默认目录。
    """
    if openni_dist is not None and str(openni_dist).strip():
        candidates: list[Path] = [Path(openni_dist).expanduser()]
    else:
        candidates = []
        env = os.environ.get("ASTRA_OPENNI2_DIST")
        if env:
            candidates.append(Path(env).expanduser())
        candidates.append(DEFAULT_OPENNI_DIST)
    for candidate in candidates:
        if (candidate / "libOpenNI2.dylib").is_file() or (candidate / "libOpenNI2.so").is_file() or (
            candidate / "OpenNI2.dll"
        ).is_file():
            return candidate
    tried = "、".join(str(c) for c in candidates)
    raise CaptureError(
        f"找不到 OpenNI2 运行时目录（已尝试：{tried}）。\n"
        "  macOS Apple Silicon：初代 Astra 需使用社区补丁编译的 OpenNI2 arm64 运行时，"
        "参见 README「Astra 原生深度相机（可选）」；\n"
        "  也可用 --openni-dist 或环境变量 ASTRA_OPENNI2_DIST 指定包含 libOpenNI2.dylib 的目录。"
    )


class AstraSource:
    """Orbbec Astra 原生深度 + 彩色数据源（OpenNI2）。

    与 :class:`~twoeyes.capture.StereoCameraSource` 接口兼容（``start`` / ``read`` / ``close``），
    但 ``read`` 返回 :class:`~twoeyes.capture.NativeDepthFrame`，且对象标记 ``native_depth = True``，
    ``LivePipeline`` 会直接采用相机给出的深度图。
    """

    kind = "astra"
    label = "astra"
    native_depth = True

    def __init__(
        self,
        *,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        openni_dist: str | Path | None = None,
        focal_px: float = DEFAULT_ASTRA_FOCAL_PX,
        color: bool = True,
        register: bool = True,
        max_depth_m: float = DEFAULT_MAX_DEPTH_M,
    ) -> None:
        if width <= 0 or height <= 0 or fps <= 0 or focal_px <= 0:
            raise CaptureError("Astra 参数（width/height/fps/focal_px）必须为正数")
        self.width = int(width)
        self.height = int(height)
        self.fps = int(round(fps))
        self.focal_px = float(focal_px)
        self.color_enabled = bool(color)
        self.register = bool(register)
        self.max_depth_m = float(max_depth_m)
        self.openni_dist = Path(openni_dist).expanduser() if openni_dist else None
        #: 原生深度相机只有内参（无基线），可直接用于点云与斜向距离计算
        self.calibration = Calibration.for_native_depth(
            self.width, self.height, focal_px=self.focal_px
        )
        self.error: str | None = None
        self.actual_size: tuple[int, int] | None = None
        self.actual_fps: float = float(self.fps)
        self._openni2 = None
        self._dev = None
        self._depth = None
        self._color = None
        self._started = False
        self._frames = 0

    # ------------------------------------------------------------------ #
    def start(self) -> "AstraSource":
        if self._started:
            return self
        try:
            from openni import openni2  # type: ignore
        except ImportError as exc:  # pragma: no cover - 取决于可选依赖
            raise CaptureError(
                "Astra 需要可选依赖 openni（Python 绑定）。请运行：pip install -e \".[astra]\" 后重试。"
            ) from exc
        dist = resolve_openni_dist(self.openni_dist)
        dev = depth = color = None
        try:
            openni2.initialize(str(dist))
            dev = openni2.Device.open_any()
            depth = dev.create_depth_stream()
            depth.set_video_mode(
                openni2.VideoMode(
                    pixelFormat=openni2.PIXEL_FORMAT_DEPTH_1_MM,
                    resolutionX=self.width, resolutionY=self.height, fps=self.fps,
                )
            )
            depth.start()
            if self.color_enabled:
                color = dev.create_color_stream()
                color.set_video_mode(
                    openni2.VideoMode(
                        pixelFormat=openni2.PIXEL_FORMAT_RGB888,
                        resolutionX=self.width, resolutionY=self.height, fps=self.fps,
                    )
                )
                color.start()
                if self.register:
                    try:  # 把深度配准到彩色视角，点击彩色像素才能对应深度
                        dev.set_image_registration_mode(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR)
                    except Exception:
                        pass
        except Exception as exc:
            for stream in (depth, color):
                if stream is not None:
                    try:
                        stream.stop()
                    except Exception:
                        pass
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass
            try:
                openni2.unload()
            except Exception:
                pass
            raise CaptureError(
                f"打开 Orbbec Astra 失败：{exc}。请确认相机已连接且未被其它程序（如 NiViewer）占用；"
                f"OpenNI2 运行时：{dist}"
            ) from exc
        self._openni2, self._dev, self._depth, self._color = openni2, dev, depth, color
        self._started = True
        self._frames = 0
        self.actual_size = (self.width, self.height)
        return self

    # ------------------------------------------------------------------ #
    def _read_color(self) -> np.ndarray | None:
        if self._color is None:
            return None
        frame = self._color.read_frame()
        rgb = np.frombuffer(frame.get_buffer_as_uint8(), dtype=np.uint8).reshape(
            int(frame.height), int(frame.width), 3
        )
        return rgb[:, :, ::-1].copy()  # RGB -> BGR

    def read(self, timeout: float = 1.0) -> NativeDepthFrame | None:
        """读取一帧深度 + 彩色（阻塞直到相机出帧）；未启动返回 ``None``。"""
        if not self._started:
            return None
        try:
            depth_frame = self._depth.read_frame()
            raw = np.frombuffer(depth_frame.get_buffer_as_uint16(), dtype=np.uint16).reshape(
                int(depth_frame.height), int(depth_frame.width)
            )
            depth_m = raw.astype(np.float32) / 1000.0
            valid = np.isfinite(depth_m) & (depth_m > 0.0) & (depth_m < self.max_depth_m)
            depth_m = np.where(valid, depth_m, 0.0).astype(np.float32)
            color_bgr = self._read_color()
        except Exception as exc:
            self.error = f"Orbbec Astra 读取失败：{exc}"
            raise CaptureError(self.error) from exc

        if color_bgr is None:
            # 隐藏/无彩色流时，用深度灰度图充当左侧视图，仍可点击测距
            gray = np.clip(depth_m / max(self.max_depth_m, 1e-3) * 255.0, 0, 255).astype(np.uint8)
            color_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if color_bgr.shape[0] != depth_m.shape[0] or color_bgr.shape[1] != depth_m.shape[1]:
            color_bgr = cv2.resize(color_bgr, (depth_m.shape[1], depth_m.shape[0]))
        self._frames += 1
        now = time.monotonic()
        return NativeDepthFrame(
            color=color_bgr, depth=depth_m, valid=valid, timestamp=now, aux=None, sync_ms=0.0,
        )

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        for stream in (self._depth, self._color):
            if stream is not None:
                try:
                    stream.stop()
                except Exception:
                    pass
        if self._dev is not None:
            try:
                self._dev.close()
            except Exception:
                pass
        if self._openni2 is not None:
            try:
                self._openni2.unload()
            except Exception:
                pass
        self._depth = self._color = self._dev = self._openni2 = None
        self._started = False

    def describe(self) -> str:
        return f"Orbbec Astra（OpenNI2 原生深度）· {self.width}×{self.height} @ {self.fps} fps"
