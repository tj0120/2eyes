"""OpenCV 实时窗口：显示校正后的左右目与深度图，支持鼠标点击测距、截图与录像。

快捷键::

    q / Esc   退出
    c         切换深度伪彩色映射
    d         显示 / 隐藏深度面板
    s         保存当前画面截图（PNG）
    r         开始 / 停止录像（MP4）
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .depth import COLORMAPS
from .errors import TwoEyesError
from .measure import Measurement
from .pipeline import ProcessedFrame, LivePipeline

WINDOW_TITLE = "2eyes | stereo vision"


def _put_text(
    image: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float = 0.55,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 1,
) -> None:
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_measurement(image: np.ndarray, measurement: Measurement, bounds: tuple[int, int]) -> None:
    h, w = bounds
    u, v = int(np.clip(measurement.u, 0, w - 1)), int(np.clip(measurement.v, 0, h - 1))
    color = (80, 255, 140) if measurement.valid else (0, 170, 255)
    cv2.circle(image, (u, v), 12, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.circle(image, (u, v), 12, color, 2, cv2.LINE_AA)
    cv2.line(image, (u - 20, v), (u - 6, v), color, 2, cv2.LINE_AA)
    cv2.line(image, (u + 6, v), (u + 20, v), color, 2, cv2.LINE_AA)
    cv2.line(image, (u, v - 20), (u, v - 6), color, 2, cv2.LINE_AA)
    cv2.line(image, (u, v + 6), (u, v + 20), color, 2, cv2.LINE_AA)
    if measurement.valid and measurement.distance_m is not None:
        text = f"{measurement.distance_m:.2f} m"
    else:
        text = {
            "no_disparity": "no disparity here",
            "too_far": "beyond max depth",
            "no_depth": "no depth map",
            "out_of_range": "out of range",
        }.get(measurement.reason or "", "invalid")
    tx = int(np.clip(u + 16, 4, max(4, w - 190)))
    ty = int(np.clip(v - 16, 20, max(20, h - 8)))
    _put_text(image, text, (tx, ty), 0.62, color, 2)


def _render(
    pipeline: LivePipeline,
    frame: ProcessedFrame,
    state: dict[str, Any],
    measurement: Measurement | None,
) -> np.ndarray:
    left = frame.left.copy()
    if measurement is not None:
        _draw_measurement(left, measurement, (left.shape[0], left.shape[1]))

    native = pipeline.native_depth
    panels: list[np.ndarray] = [left]
    labels: list[str] = ["COLOR · registered" if native else "LEFT · rectified"]
    if frame.right is not None:
        panels.append(frame.right)
        labels.append("RIGHT")
    dv = pipeline.depth_visual(frame)
    if dv is not None and state["show_depth"]:
        panels.append(dv)
        labels.append(f"DEPTH · {pipeline.colormap} · max {pipeline.max_depth_m:g} m")
    h = panels[0].shape[0]
    for i, panel in enumerate(panels):
        if panel.shape[0] != h:
            panels[i] = cv2.resize(panel, (int(round(panel.shape[1] * h / panel.shape[0])), h))
    comp = np.hstack(panels)

    lw, wh = left.shape[1], left.shape[0]
    x = 0
    for panel, label in zip(panels, labels):
        _put_text(comp, label, (x + 10, 24), 0.6, (235, 235, 235), 1)
        x += panel.shape[1]
    if not pipeline.depth_enabled:
        hint = "NO DEPTH · native depth camera" if native else "NO DEPTH"
        _put_text(comp, hint, (lw + 10, wh - 16), 0.55, (60, 180, 255), 1)

    _put_text(comp, f"{frame.fps:5.1f} fps", (10, wh - 16), 0.55, (180, 255, 200), 1)
    _put_text(
        comp,
        "q quit | c colormap | d depth | s snapshot | r record",
        (10, wh - 38), 0.5, (215, 215, 215), 1,
    )
    if pipeline.recording:
        elapsed = pipeline.record_elapsed
        txt = f"REC {int(elapsed) // 60:02d}:{int(elapsed) % 60:02d}"
        _put_text(comp, txt, (lw - 108, 24), 0.6, (80, 80, 255), 2)
        cv2.circle(comp, (lw - 124, 18), 6, (80, 80, 255), -1, cv2.LINE_AA)
    if not pipeline.depth_enabled and not native:
        _put_text(comp, "UNCALIBRATED", (lw - 140, wh - 16), 0.55, (60, 180, 255), 1)
    return comp


def run_viewer(
    pipeline: LivePipeline,
    *,
    window_name: str = WINDOW_TITLE,
    record_path: str | Path | None = None,
    snapshot_dir: str | Path = "snapshots",
    record_dir: str | Path = "recordings",
) -> None:
    """启动实时窗口，阻塞直到用户退出或数据源报错。

    Args:
        pipeline: 已创建（可未 start）的 :class:`~twoeyes.pipeline.LivePipeline`
        record_path: 若提供，窗口打开后自动开始录制到该文件
        snapshot_dir / record_dir: 截图与录像的默认保存目录
    """
    snapshot_dir = Path(snapshot_dir)
    record_dir = Path(record_dir)
    auto_record = Path(record_path) if record_path else None
    state: dict[str, Any] = {"click": None, "measured_click": None, "measurement": None, "show_depth": True}
    last_frame: ProcessedFrame | None = None

    def on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or last_frame is None:
            return
        h, w = last_frame.left.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            state["click"] = (int(x), int(y))

    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, on_mouse)
        pipeline.start()
        print("实时窗口已启动：q/Esc 退出，c 切换配色，d 深度面板，s 截图，r 录像，鼠标左键点击左目画面测距")
        last: ProcessedFrame | None = None
        while True:
            frame = pipeline.wait_next(last.index if last is not None else None, timeout=0.2)
            if frame is None:
                err = pipeline.error
                if err:
                    raise TwoEyesError(f"处理管线出错：{err}")
                key = cv2.waitKey(15) & 0xFF
                if key in (27, ord("q")):
                    break
                continue
            last = frame
            last_frame = frame

            if auto_record is not None:
                try:
                    pipeline.start_recording(auto_record)
                    print(f"开始录制：{auto_record}")
                except TwoEyesError as exc:
                    print(f"无法开始录制：{exc}")
                auto_record = None

            click = state["click"]
            if click is not None and click != state["measured_click"]:
                state["measurement"] = pipeline.measure(click[0], click[1])
                state["measured_click"] = click
            comp = _render(pipeline, frame, state, state["measurement"])
            cv2.imshow(window_name, comp)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("c"):
                idx = COLORMAPS.index(pipeline.colormap) if pipeline.colormap in COLORMAPS else -1
                new_colormap = COLORMAPS[(idx + 1) % len(COLORMAPS)]
                pipeline.set_settings(colormap=new_colormap)
                print(f"colormap → {new_colormap}")
            elif key == ord("d"):
                state["show_depth"] = not state["show_depth"]
            elif key == ord("s"):
                snapshot_dir.mkdir(parents=True, exist_ok=True)
                path = snapshot_dir / time.strftime("2eyes-%Y%m%d-%H%M%S.png")
                cv2.imwrite(str(path), comp)
                print(f"已保存截图：{path}")
            elif key == ord("r"):
                if pipeline.recording:
                    saved = pipeline.stop_recording()
                    print(f"已停止录制：{saved}")
                else:
                    record_dir.mkdir(parents=True, exist_ok=True)
                    path = record_dir / time.strftime("2eyes-%Y%m%d-%H%M%S.mp4")
                    try:
                        pipeline.start_recording(path)
                        print(f"开始录制：{path}（再按 r 停止）")
                    except TwoEyesError as exc:
                        print(f"无法开始录制：{exc}")
    except cv2.error as exc:
        raise TwoEyesError(
            f"OpenCV 窗口不可用：{exc}。当前环境可能没有图形界面，可改用 `2eyes serve` 的 Web 预览。"
        ) from exc
    finally:
        try:
            pipeline.close()
        finally:
            try:
                cv2.destroyWindow(window_name)
                cv2.waitKey(1)
            except cv2.error:
                pass
