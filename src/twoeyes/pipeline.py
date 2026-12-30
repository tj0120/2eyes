"""实时处理管线：采集 → 校正 → 视差/深度 → 测距、录像与快照取图。

``LivePipeline`` 在后台线程中持续消费双目数据源，始终保留最新一帧的处理结果，
供 OpenCV 窗口（:mod:`twoeyes.viewer`）与 Web 服务（:mod:`twoeyes.server`）共享。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .calibration import Calibration
from .cloud import depth_to_pointcloud
from .depth import COLORMAPS, DepthConfig, DepthResult, StereoDepth, colorize_depth
from .errors import TwoEyesError
from .measure import Measurement, measure_depth_pixel, measure_pixel
from .rectify import StereoRectifier


@dataclass
class ProcessedFrame:
    """一帧处理结果（图像均为校正后左目坐标系）。"""

    index: int
    left: np.ndarray
    right: np.ndarray | None   # 原生深度模式下可能为空（无第二视角）
    depth: DepthResult | None
    timestamp: float
    sync_ms: float
    fps: float


def _match_height(panels: list[np.ndarray]) -> list[np.ndarray]:
    h = panels[0].shape[0]
    out = []
    for p in panels:
        if p.shape[0] != h:
            scale = h / float(p.shape[0])
            p = cv2.resize(p, (max(1, int(round(p.shape[1] * scale))), h))
        out.append(p)
    return out


class LivePipeline:
    """双目实时处理管线（线程安全）。"""

    def __init__(
        self,
        source: Any,
        calibration: Calibration | None = None,
        depth_config: DepthConfig | None = None,
        *,
        depth_enabled: bool = True,
        colormap: str = "turbo",
        max_depth_m: float | None = None,
        refiner: Any = None,
        refine_async: bool = False,
    ) -> None:
        if colormap not in COLORMAPS:
            raise TwoEyesError(f"不支持的 colormap：{colormap!r}（可选：{', '.join(COLORMAPS)}）")
        self.source = source
        self.source_kind = str(getattr(source, "kind", "camera"))
        #: 可选深度增强模型（如 LingBot-Depth）：对每帧深度图做补全/细化
        self.refiner = refiner
        self.refined_depth = refiner is not None
        #: 异步增强：预览/测距循环按采集帧率发布（先用原始深度），增强线程在后台处理最新一帧，
        #: 完成后自动附加到后续帧上；避免慢模型（如 LingBot-Depth 在 MPS 上）把预览拖到 <1 fps。
        self.refine_async = bool(refine_async and refiner is not None)
        self._refine_request: tuple[np.ndarray, DepthResult, Calibration] | None = None
        self._refined_result: DepthResult | None = None
        self._refine_thread: threading.Thread | None = None
        self._refine_error: str | None = None
        self._refine_count = 0
        #: 原生深度源（如 Orbbec Astra / 单目 AI 深度源）直接提供深度图，跳过校正与立体匹配
        self.native_depth = bool(getattr(source, "native_depth", False))
        if self.native_depth and calibration is None:
            calibration = getattr(source, "calibration", None)
            if calibration is None:
                raise TwoEyesError("原生深度源需要提供相机内参（Calibration.for_native_depth 或源对象的 calibration 属性）")
        self.calibration = calibration
        self.depth_config = depth_config or DepthConfig()
        self.depth_config.validate()
        if max_depth_m is None:
            max_depth_m = self.depth_config.max_depth_m
        if float(max_depth_m) <= 0:
            raise TwoEyesError("max_depth_m 必须为正数")
        self.max_depth_m = float(max_depth_m)
        self.colormap = colormap
        if self.native_depth:
            self.rectifier: StereoRectifier | None = None
            self.depth_engine: StereoDepth | None = None
            self.depth_enabled = bool(depth_enabled)
        else:
            self.rectifier = StereoRectifier(calibration) if calibration is not None else None
            self.depth_engine = (
                StereoDepth(calibration, self.depth_config)
                if calibration is not None and depth_enabled
                else None
            )
            self.depth_enabled = self.depth_engine is not None

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._frame: ProcessedFrame | None = None
        self._error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._fps = 0.0
        self._last_time: float | None = None
        self._index = 0
        self._started_at = time.monotonic()
        self._writer: cv2.VideoWriter | None = None
        self._record_path: Path | None = None
        self._record_started: float | None = None
        self._record_size: tuple[int, int] | None = None

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #
    def start(self) -> "LivePipeline":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._error = None
        self._stop.clear()
        self._started_at = time.monotonic()
        if self.refiner is not None:
            self.refiner.load()
        if self.refine_async and self.refiner is not None:
            self._refine_thread = threading.Thread(target=self._refine_loop, name="2eyes-refiner", daemon=True)
            self._refine_thread.start()
        self.source.start()
        self._thread = threading.Thread(target=self._run, name="2eyes-pipeline", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        refine_thread = self._refine_thread
        self._refine_thread = None
        if refine_thread is not None and refine_thread is not threading.current_thread():
            refine_thread.join(timeout=2.0)
        try:
            self.stop_recording()
        except Exception:
            pass
        try:
            self.source.close()
        except Exception:
            pass
        with self._cond:
            self._cond.notify_all()

    def __enter__(self) -> "LivePipeline":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # 后台循环
    # ------------------------------------------------------------------ #
    def _set_error(self, message: str) -> None:
        with self._cond:
            self._error = message
            self._cond.notify_all()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self.source.read(timeout=0.5)
            except TwoEyesError as exc:
                self._set_error(str(exc))
                return
            except Exception as exc:  # pragma: no cover - 防御
                self._set_error(f"采集失败：{exc}")
                return
            if frame is None:
                err = getattr(self.source, "error", None)
                if err:
                    self._set_error(str(err))
                    return
                continue
            try:
                processed = self._process(frame)
            except Exception as exc:
                self._set_error(f"处理失败：{exc}")
                return
            with self._cond:
                self._frame = processed
                self._write_record_locked(processed)
                self._cond.notify_all()

    def _submit_refine(self, color: np.ndarray, depth: DepthResult, calibration: Calibration) -> None:
        """提交最新一帧给增强线程（若上一帧尚未处理会被覆盖 —— 总是增强最新画面）。"""
        with self._cond:
            self._refine_request = (color, depth, calibration)
            self._cond.notify_all()

    def _refine_loop(self) -> None:
        while not self._stop.is_set():
            with self._cond:
                while self._refine_request is None and not self._stop.is_set():
                    self._cond.wait(0.2)
                request = self._refine_request
                self._refine_request = None
            if request is None:
                continue
            color, depth, calibration = request
            try:
                refined = self.refiner.refine(color, depth.depth, calibration)
                refined_arr = np.asarray(refined, dtype=np.float32)
                refined_valid = np.isfinite(refined_arr) & (refined_arr > 0.0)
                result = DepthResult(
                    disparity=np.zeros(refined_arr.shape, dtype=np.float32),
                    depth=np.where(refined_valid, refined_arr, 0.0).astype(np.float32),
                    valid=refined_valid,
                )
            except Exception as exc:  # 增强失败不拖垮预览：记录错误，继续使用原始深度
                with self._cond:
                    self._refine_error = f"深度增强失败：{exc}"
                    self._cond.notify_all()
                continue
            with self._cond:
                self._refined_result = result
                self._refine_count += 1
                self._refine_error = None
                self._cond.notify_all()

    def _process(self, frame: Any) -> ProcessedFrame:
        if self.native_depth:
            left = frame.color
            right = getattr(frame, "aux", None)
            if self.depth_enabled:
                depth_arr = np.asarray(frame.depth, dtype=np.float32)
                valid = np.asarray(frame.valid, dtype=bool) & np.isfinite(depth_arr) & (depth_arr > 0)
                depth: DepthResult | None = DepthResult(
                    disparity=np.zeros(depth_arr.shape, dtype=np.float32),
                    depth=np.where(valid, depth_arr, 0.0).astype(np.float32),
                    valid=valid,
                )
            else:
                depth = None
        else:
            left, right = frame.left, frame.right
            if self.rectifier is not None:
                left, right = self.rectifier.rectify(left, right)
            depth = self.depth_engine.compute(left, right) if self.depth_engine is not None else None
        if self.refiner is not None and depth is not None:
            if self.refine_async:
                # 先把原始深度帧交给增强线程，再（如有）附加上一次增强的最新结果
                self._submit_refine(left, depth, self.calibration)
                with self._lock:
                    latest_refined = self._refined_result
                if latest_refined is not None and self.depth_enabled:
                    depth = latest_refined
            else:
                try:
                    refined = self.refiner.refine(left, depth.depth, self.calibration)
                except TwoEyesError:
                    raise
                except Exception as exc:
                    raise TwoEyesError(f"深度增强失败：{exc}") from exc
                refined = np.asarray(refined, dtype=np.float32)
                refined_valid = np.isfinite(refined) & (refined > 0.0)
                depth = DepthResult(
                    disparity=np.zeros(refined.shape, dtype=np.float32),
                    depth=np.where(refined_valid, refined, 0.0).astype(np.float32),
                    valid=refined_valid,
                )
        now = time.monotonic()
        if self._last_time is not None and now > self._last_time:
            inst = 1.0 / (now - self._last_time)
            self._fps = inst if self._fps <= 0 else self._fps * 0.85 + inst * 0.15
        self._last_time = now
        self._index += 1
        return ProcessedFrame(
            index=self._index, left=left, right=right, depth=depth,
            timestamp=float(frame.timestamp), sync_ms=float(getattr(frame, "sync_ms", 0.0)),
            fps=float(self._fps),
        )

    # ------------------------------------------------------------------ #
    # 读取最新结果
    # ------------------------------------------------------------------ #
    def latest(self) -> ProcessedFrame | None:
        with self._lock:
            return self._frame

    def wait_next(self, last_index: int | None = None, timeout: float = 1.0) -> ProcessedFrame | None:
        """等待一帧索引大于 ``last_index`` 的新结果；超时返回 ``None``。"""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while True:
                frame = self._frame
                if frame is not None and (last_index is None or frame.index > last_index):
                    return frame
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)

    # ------------------------------------------------------------------ #
    # 视图渲染
    # ------------------------------------------------------------------ #
    def depth_visual(self, frame: ProcessedFrame) -> np.ndarray | None:
        if frame.depth is None:
            return None
        return colorize_depth(frame.depth.depth, frame.depth.valid, self.max_depth_m, self.colormap)

    def view_image(self, frame: ProcessedFrame, view: str, placeholder: np.ndarray | None = None) -> np.ndarray | None:
        """返回指定视图的 BGR 图像：``left`` / ``right`` / ``depth`` / ``all``。"""
        if view == "left":
            return frame.left
        if view == "right":
            return frame.right
        if view == "depth":
            dv = self.depth_visual(frame)
            return dv if dv is not None else placeholder
        if view == "all":
            panels = [frame.left]
            if frame.right is not None:
                panels.append(frame.right)
            dv = self.depth_visual(frame)
            if dv is not None:
                panels.append(dv)
            return np.hstack(_match_height(panels))
        raise ValueError(f"未知视图：{view!r}")

    def snapshot(self, view: str = "all") -> np.ndarray | None:
        with self._lock:
            frame = self._frame
            if frame is None:
                return None
            return self.view_image(frame, view)

    # ------------------------------------------------------------------ #
    # 测距
    # ------------------------------------------------------------------ #
    def measure(self, u: float, v: float, *, patch_radius: int = 2) -> Measurement | None:
        """在最新一帧的左目校正图上测量像素 ``(u, v)`` 的距离；尚无画面时返回 ``None``。"""
        with self._lock:
            frame = self._frame
            max_depth = self.max_depth_m
            calibration = self.calibration
        if frame is None:
            return None
        if self.native_depth or self.refined_depth:
            return measure_depth_pixel(frame.depth, calibration, u, v, max_depth_m=max_depth, patch_radius=patch_radius)
        return measure_pixel(frame.depth, calibration, u, v, max_depth_m=max_depth, patch_radius=patch_radius)

    # ------------------------------------------------------------------ #
    # 设置
    # ------------------------------------------------------------------ #
    def set_settings(self, *, colormap: str | None = None, max_depth_m: float | None = None) -> None:
        if colormap is not None:
            key = str(colormap).strip().lower()
            if key not in COLORMAPS:
                raise TwoEyesError(f"不支持的 colormap：{colormap!r}（可选：{', '.join(COLORMAPS)}）")
            colormap = key
        if max_depth_m is not None:
            try:
                max_depth_m = float(max_depth_m)
            except (TypeError, ValueError) as exc:
                raise TwoEyesError("max_depth_m 必须是数字") from exc
            if not (0.2 <= max_depth_m <= 50.0):
                raise TwoEyesError("max_depth_m 需在 0.2 ~ 50 米之间")
        with self._lock:
            if colormap is not None:
                self.colormap = colormap
            if max_depth_m is not None:
                self.max_depth_m = float(max_depth_m)

    # ------------------------------------------------------------------ #
    # 录制
    # ------------------------------------------------------------------ #
    @property
    def recording(self) -> bool:
        with self._lock:
            return self._writer is not None

    @property
    def record_path(self) -> str | None:
        with self._lock:
            return str(self._record_path) if self._record_path is not None else None

    @property
    def record_elapsed(self) -> float:
        with self._lock:
            if self._record_started is None:
                return 0.0
            return max(0.0, time.monotonic() - self._record_started)

    def start_recording(self, path: str | Path) -> Path:
        path = Path(path)
        with self._lock:
            if self._writer is not None:
                raise TwoEyesError("已经在录制中")
            frame = self._frame
            if frame is None:
                raise TwoEyesError("还没有画面，无法开始录制")
            comp = self.view_image(frame, "all")
            if comp is None:
                raise TwoEyesError("无法生成录制画面")
            h, w = comp.shape[:2]
            suffix = path.suffix.lower()
            fourcc = cv2.VideoWriter_fourcc(*("XVID" if suffix == ".avi" else "mp4v"))
            fps = self._fps if self._fps > 1.0 else float(getattr(self.source, "fps", 24.0) or 24.0)
            fps = float(max(1.0, min(fps, 60.0)))
            if path.parent and not path.parent.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
            if not writer.isOpened():
                writer.release()
                raise TwoEyesError(f"无法创建录像文件：{path}（请检查目录权限与 OpenCV 的视频编码支持）")
            self._writer = writer
            self._record_path = path
            self._record_started = time.monotonic()
            self._record_size = (w, h)
            return path

    def stop_recording(self) -> Path | None:
        with self._lock:
            writer = self._writer
            if writer is None:
                return None
            path = self._record_path
            self._writer = None
            self._record_path = None
            self._record_started = None
            self._record_size = None
        writer.release()
        return path

    def _write_record_locked(self, frame: ProcessedFrame) -> None:
        if self._writer is None:
            return
        comp = self.view_image(frame, "all")
        if comp is None:
            return
        if self._record_size is not None and (comp.shape[1], comp.shape[0]) != self._record_size:
            comp = cv2.resize(comp, self._record_size)
        try:
            self._writer.write(comp)
        except cv2.error:
            pass

    # ------------------------------------------------------------------ #
    # 点云
    # ------------------------------------------------------------------ #
    def pointcloud(self, *, stride: int = 2, voxel_size_m: float | None = None, max_points: int | None = None):
        """把最新一帧的深度图导出为点云（需要已标定）。"""
        with self._lock:
            frame = self._frame
            calibration = self.calibration
            max_depth = self.max_depth_m
        if frame is None or frame.depth is None or calibration is None:
            raise TwoEyesError("尚无可用的深度图，无法生成点云（请先完成标定）")
        cloud = depth_to_pointcloud(
            frame.depth, frame.left, calibration,
            max_depth_m=max_depth, min_depth_m=self.depth_config.min_depth_m,
            stride=max(1, int(stride)), voxel_size_m=voxel_size_m,
        )
        if max_points is not None and len(cloud) > max_points:
            keep = np.linspace(0, len(cloud) - 1, int(max_points)).astype(np.int64)
            cloud.points = cloud.points[keep]
            cloud.colors = cloud.colors[keep]
        return cloud

    # ------------------------------------------------------------------ #
    # 状态
    # ------------------------------------------------------------------ #
    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    @property
    def fps(self) -> float:
        with self._lock:
            return self._fps

    @property
    def frame_count(self) -> int:
        with self._lock:
            return self._frame.index if self._frame is not None else 0

    @property
    def uptime_s(self) -> float:
        return max(0.0, time.monotonic() - self._started_at)

    @property
    def mode(self) -> str:
        if self.native_depth:
            return "astra" if self.source_kind == "astra" else self.source_kind
        if self.source_kind == "demo":
            return "demo"
        if self.calibration is not None:
            return "calibrated"
        return "uncalibrated"

    def status(self) -> dict[str, Any]:
        """返回 Web API / 调试用的运行状态字典。"""
        with self._lock:
            frame = self._frame
            calib = self.calibration
            return {
                "ok": True,
                "source": self.source_kind,
                "mode": self.mode,
                "native_depth": bool(self.native_depth),
                "model": getattr(self.source, "model_label", None),
                "refiner": getattr(self.refiner, "name", None) if self.refiner is not None else None,
                "refiner_model": getattr(self.refiner, "model_label", None) if self.refiner is not None else None,
                "refine_async": bool(self.refine_async),
                "refine_error": self._refine_error,
                "refined_frames": int(self._refine_count),
                "calibrated": calib is not None,
                "depth_enabled": bool(self.depth_enabled),
                "width": int(calib.image_size[0]) if calib is not None else (int(frame.left.shape[1]) if frame is not None else 0),
                "height": int(calib.image_size[1]) if calib is not None else (int(frame.left.shape[0]) if frame is not None else 0),
                "fps": round(float(self._fps), 2),
                "baseline_m": round(float(calib.baseline_m), 6) if (calib is not None and not self.native_depth) else None,
                "focal_px": round(float(calib.focal_px), 3) if calib is not None else None,
                "max_depth_m": round(float(self.max_depth_m), 3),
                "colormap": self.colormap,
                "sync_ms": round(float(frame.sync_ms), 2) if frame is not None else 0.0,
                "recording": self._writer is not None,
                "record_path": str(self._record_path) if self._record_path is not None else None,
                "frames": int(frame.index) if frame is not None else 0,
                "uptime_s": round(float(self.uptime_s), 1),
                "error": self._error,
            }
