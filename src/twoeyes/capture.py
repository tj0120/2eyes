"""双目采集：双 USB 摄像头（各自后台线程持续取帧）与合成演示源。

两个普通 UVC 摄像头无法做到硬件级同步，本模块的做法是：每个摄像头一个线程不停
``read()``，消费端总是取两边最新的一帧并记录时间戳差 ``sync_ms`` 供参考。
若需要更严格的同步，请使用带硬件同步功能的双目模组，或改用 ``--source demo`` 验证流程。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .demo import DEMO_BASELINE_M, DEMO_FOCAL_PX, DEMO_HEIGHT, DEMO_WIDTH, DemoScene
from .errors import CaptureError, TwoEyesError


@dataclass
class CameraConfig:
    """摄像头采集配置。``left``/``right`` 为设备索引，``fourcc`` 例如 "MJPG"。"""

    width: int = 640
    height: int = 480
    fps: float = 30.0
    fourcc: str | None = None
    backend: str | None = None        # auto / avfoundation / v4l2 / dshow / any
    warmup_frames: int = 5
    buffer_size: int | None = 1
    autofocus: bool | None = None


@dataclass
class NativeDepthFrame:
    """原生深度帧（如 Orbbec Astra）：彩色图 + 相机内部计算好的米制深度图。

    使用原生深度源时，``LivePipeline`` 直接采用 ``depth``/``valid``，不再做立体匹配与校正。
    """

    color: np.ndarray            # BGR uint8 (H, W, 3)，已与深度配准
    depth: np.ndarray            # float32 (H, W)，单位米；0 表示无效
    valid: np.ndarray            # bool (H, W)
    timestamp: float
    aux: np.ndarray | None = None   # 可选辅助视图（如红外），显示在右目面板
    sync_ms: float = 0.0

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.color.shape[1]), int(self.color.shape[0])


@dataclass
class StereoFrame:
    """一帧同步后的左右目图像（BGR）及其时间戳信息。"""

    left: np.ndarray
    right: np.ndarray
    timestamp: float
    sync_ms: float = 0.0
    left_timestamp: float | None = None
    right_timestamp: float | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.left.shape[1]), int(self.left.shape[0])


_BACKEND_NAMES = {
    "auto": None,
    "any": None,
    "avfoundation": "CAP_AVFOUNDATION",
    "v4l2": "CAP_V4L2",
    "dshow": "CAP_DSHOW",
    "msmf": "CAP_MSMF",
    "gstreamer": "CAP_GSTREAMER",
}


def _backend_api(name: str | None) -> int:
    if not name:
        return cv2.CAP_ANY
    key = str(name).strip().lower()
    if key not in _BACKEND_NAMES:
        raise CaptureError(f"不支持的采集后端：{name!r}（可选：{', '.join(sorted(_BACKEND_NAMES))}）")
    attr = _BACKEND_NAMES[key]
    if attr is None:
        return cv2.CAP_ANY
    return int(getattr(cv2, attr, cv2.CAP_ANY))


def _quiet_opencv() -> None:
    try:  # 探测设备时会打印大量警告，临时静音
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except Exception:  # pragma: no cover - 取决于 OpenCV 构建
        pass


def _open_capture(index: int, config: CameraConfig) -> cv2.VideoCapture:
    api = _backend_api(config.backend)
    try:
        cap = cv2.VideoCapture(int(index), api) if api != cv2.CAP_ANY else cv2.VideoCapture(int(index))
    except cv2.error as exc:
        raise CaptureError(f"打开摄像头 {index} 失败：{exc}") from exc
    if not cap.isOpened():
        cap.release()
        raise CaptureError(
            f"无法打开摄像头 {index}。请确认设备已连接、未被其它程序占用，"
            "并使用 `2eyes devices` 查看本机可用的摄像头索引。"
        )
    try:
        if config.fourcc:
            fourcc = str(config.fourcc).strip().upper()[:4].ljust(4, " ")
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(config.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(config.height))
        cap.set(cv2.CAP_PROP_FPS, float(config.fps))
        if config.buffer_size is not None:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, float(config.buffer_size))
        if config.autofocus is not None:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1.0 if config.autofocus else 0.0)
    except cv2.error:
        pass
    return cap


class CameraSource:
    """单目摄像头采集线程：持续读取最新帧并带序号/时间戳发布。"""

    def __init__(self, index: int, config: CameraConfig | None = None, name: str = "camera") -> None:
        self.index = int(index)
        self.config = config or CameraConfig()
        self.name = name
        self.actual_size: tuple[int, int] | None = None
        self.actual_fps: float = 0.0
        self.error: str | None = None
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._timestamp = 0.0
        self._seq = 0

    # ------------------------------------------------------------------ #
    def start(self) -> "CameraSource":
        if self._thread is not None:
            return self
        self._cap = _open_capture(self.index, self.config)
        ok, frame = False, None
        for _ in range(max(1, int(self.config.warmup_frames))):
            ok, frame = self._cap.read()
            if not ok or frame is None:
                break
            time.sleep(0.005)
        if not ok or frame is None:
            self._cap.release()
            self._cap = None
            raise CaptureError(
                f"摄像头 {self.index} 已打开但无法读取画面。可能是被占用、权限未授予或分辨率/FOURCC 不受支持。"
            )
        self.actual_size = (int(frame.shape[1]), int(frame.shape[0]))
        try:
            self.actual_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        except cv2.error:
            self.actual_fps = 0.0
        self._publish(frame)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name=f"2eyes-{self.name}-{self.index}", daemon=True)
        self._thread.start()
        return self

    def _publish(self, frame: np.ndarray) -> None:
        now = time.monotonic()
        with self._cond:
            self._frame = frame
            self._timestamp = now
            self._seq += 1
            self._cond.notify_all()

    def _loop(self) -> None:
        cap = self._cap
        failures = 0
        while not self._stop.is_set() and cap is not None:
            try:
                ok, frame = cap.read()
            except cv2.error as exc:
                self.error = f"摄像头 {self.index} 读帧异常：{exc}"
                break
            if not ok or frame is None:
                failures += 1
                if failures >= 30:
                    self.error = f"摄像头 {self.index} 连续读取失败，可能已断开"
                    break
                time.sleep(0.01)
                continue
            failures = 0
            self._publish(frame)
        with self._cond:
            self._cond.notify_all()

    # ------------------------------------------------------------------ #
    @property
    def seq(self) -> int:
        with self._cond:
            return self._seq

    def latest(self, newer_than: int = -1, timeout: float | None = None) -> tuple[np.ndarray, float, int] | None:
        """等待并返回序号大于 ``newer_than`` 的最新帧 ``(frame, timestamp, seq)``。"""
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._cond:
            while self._seq <= newer_than or self._frame is None:
                if self._stop.is_set() or (self.error is not None and self._seq <= newer_than):
                    return None
                if deadline is None:
                    self._cond.wait(0.1)
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._cond.wait(remaining)
            return self._frame, self._timestamp, self._seq

    def read(self, timeout: float | None = 1.0) -> tuple[np.ndarray, float, int] | None:
        return self.latest(self._seq, timeout=timeout)

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None


class StereoCameraSource:
    """左右目双摄像头数据源。"""

    kind = "camera"
    label = "camera"

    def __init__(self, left: int, right: int, config: CameraConfig | None = None) -> None:
        if int(left) == int(right):
            raise CaptureError("左右目不能使用同一个摄像头索引，请用 `2eyes devices` 查看可用设备。")
        self.left_index = int(left)
        self.right_index = int(right)
        self.config = config or CameraConfig()
        self.left = CameraSource(self.left_index, self.config, "left")
        self.right = CameraSource(self.right_index, self.config, "right")
        self._last_left_seq = -1
        self._last_right_seq = -1
        self._started = False

    @property
    def error(self) -> str | None:
        return self.left.error or self.right.error

    @property
    def sync_capable(self) -> bool:
        return False

    def start(self) -> "StereoCameraSource":
        if self._started:
            return self
        try:
            self.left.start()
            try:
                self.right.start()
            except Exception:
                self.left.close()
                raise
        except TwoEyesError:
            raise
        except Exception as exc:  # pragma: no cover - 防御
            self.close()
            raise CaptureError(f"打开摄像头失败：{exc}") from exc
        lsize, rsize = self.left.actual_size, self.right.actual_size
        if lsize is not None and rsize is not None and lsize != rsize:
            self.close()
            raise CaptureError(
                f"左右摄像头实际分辨率不一致：左 {lsize[0]}×{lsize[1]}，右 {rsize[0]}×{rsize[1]}。"
                "请使用相同的摄像头型号，并通过 --width/--height/--fourcc MJPG 设置为一致的分辨率。"
            )
        self._started = True
        return self

    def read(self, timeout: float = 1.0) -> StereoFrame | None:
        """等待左右目都产生新帧后返回一帧同步结果；超时返回 ``None``。"""
        deadline = time.monotonic() + max(0.0, timeout)
        left = self.left.latest(self._last_left_seq, timeout=max(0.0, deadline - time.monotonic()))
        if left is None:
            if self.error:
                raise CaptureError(self.error)
            return None
        right = self.right.latest(self._last_right_seq, timeout=max(0.0, deadline - time.monotonic()))
        if right is None:
            if self.error:
                raise CaptureError(self.error)
            return None
        lframe, lts, lseq = left
        rframe, rts, rseq = right
        self._last_left_seq, self._last_right_seq = lseq, rseq
        if lframe.shape != rframe.shape:
            raise CaptureError(f"左右目帧尺寸不一致：{lframe.shape} vs {rframe.shape}")
        ts = max(lts, rts)
        return StereoFrame(
            left=lframe, right=rframe, timestamp=ts,
            sync_ms=abs(lts - rts) * 1000.0, left_timestamp=lts, right_timestamp=rts,
        )

    def close(self) -> None:
        self.left.close()
        self.right.close()
        self._started = False

    def describe(self) -> str:
        lsize = self.left.actual_size
        fps = self.left.actual_fps or self.config.fps
        size = f"{lsize[0]}×{lsize[1]}" if lsize else f"{self.config.width}×{self.config.height}"
        return f"双摄 #{self.left_index} + #{self.right_index} · {size} @ {fps:.0f} fps"


class DemoSource:
    """合成双目数据源：免硬件演示与测试用。"""

    kind = "demo"
    label = "demo"

    def __init__(self, fps: float = 24.0, scene: DemoScene | None = None) -> None:
        if fps <= 0:
            raise CaptureError("demo 帧率必须为正数")
        self.scene = scene or DemoScene()
        self.fps = float(fps)
        self.error = None
        self._t0 = time.monotonic()
        self._next = self._t0
        self._closed = False
        self.frame_count = 0

    @property
    def calibration(self):
        return self.scene.calibration

    def start(self) -> "DemoSource":
        self._t0 = time.monotonic()
        self._next = self._t0
        self._closed = False
        return self

    def read(self, timeout: float = 1.0) -> StereoFrame | None:
        if self._closed:
            return None
        now = time.monotonic()
        wait = self._next - now
        if wait > 0:
            time.sleep(wait)
        t = time.monotonic() - self._t0
        left, right = self.scene.render(t)
        now = time.monotonic()
        self._next += 1.0 / self.fps
        if self._next < now - 0.25:
            self._next = now
        self.frame_count += 1
        return StereoFrame(left=left, right=right, timestamp=now, sync_ms=0.0, left_timestamp=now, right_timestamp=now)

    def close(self) -> None:
        self._closed = True

    def describe(self) -> str:
        w, h = self.scene.width, self.scene.height
        return f"合成演示场景 · {w}×{h} @ {self.fps:.0f} fps"


def create_source(
    kind: str = "camera",
    *,
    config: CameraConfig | None = None,
    left: int = 0,
    right: int = 1,
    demo_fps: float = 24.0,
) -> Any:
    """创建双目数据源（尚未 ``start``）。"""
    key = str(kind).strip().lower()
    if key == "demo":
        return DemoSource(fps=demo_fps)
    if key == "camera":
        return StereoCameraSource(left, right, config)
    raise CaptureError(f"未知的输入源：{kind!r}（可选 camera / demo）")


def list_cameras(max_index: int = 8, backend: str | None = None) -> list[dict[str, Any]]:
    """探测索引 ``0..max_index-1`` 的可用摄像头（每个设备打开并读取一帧）。"""
    _quiet_opencv()
    api = _backend_api(backend)
    found: list[dict[str, Any]] = []
    for index in range(max(0, int(max_index))):
        cap = None
        try:
            cap = cv2.VideoCapture(index, api) if api != cv2.CAP_ANY else cv2.VideoCapture(index)
            if not cap.isOpened():
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            try:
                backend_name = str(cap.getBackendName())
            except Exception:  # pragma: no cover
                backend_name = ""
            entry: dict[str, Any] = {
                "index": index,
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
                "fps": round(fps, 1),
                "backend": backend_name,
            }
            found.append(entry)
        except cv2.error:
            continue
        finally:
            if cap is not None:
                cap.release()
    return found


__all__ = [
    "CameraConfig", "CameraSource", "DemoSource", "NativeDepthFrame", "StereoCameraSource", "StereoFrame",
    "create_source", "list_cameras", "DEMO_BASELINE_M", "DEMO_FOCAL_PX", "DEMO_HEIGHT", "DEMO_WIDTH",
]
