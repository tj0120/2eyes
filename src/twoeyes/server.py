"""Web 实时预览服务（仅依赖 Python 标准库 + OpenCV）。

路由一览::

    GET  /                       单页前端（static/index.html）
    GET  /static/<file>          前端静态资源
    GET  /stream/left|right|depth  MJPEG 实时视频流
    GET  /api/status             运行状态 JSON
    GET  /api/measure?u=&v=      左目校正图像素测距
    POST /api/settings           修改 colormap / max_depth_m
    POST /api/record             开始 / 停止录像
    GET  /api/snapshot?view=     下载快照 left|right|depth|all
    GET  /healthz                健康检查
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from . import __version__
from .errors import TwoEyesError
from .pipeline import LivePipeline, ProcessedFrame

STATIC_DIR = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".ico": "image/x-icon",
    ".json": "application/json; charset=utf-8",
}
MAX_BODY_BYTES = 1_000_000
MJPEG_BOUNDARY = "frame"


def _placeholder_image(width: int, height: int, title: str, subtitle: str) -> np.ndarray:
    """当深度不可用时返回深色占位图（仅英文，避免 OpenCV 字体缺字）。"""
    img = np.full((height, width, 3), (18, 13, 10), np.uint8)
    for x in range(0, width, 40):
        cv2.line(img, (x, 0), (x, height), (34, 26, 22), 1)
    for y in range(0, height, 40):
        cv2.line(img, (0, y), (width, y), (34, 26, 22), 1)
    f1 = max(0.6, min(1.1, height / 480.0))
    f2 = max(0.45, f1 * 0.62)
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, f1, 2)
    cv2.putText(img, title, ((width - tw) // 2, height // 2 - 6), cv2.FONT_HERSHEY_DUPLEX, f1, (200, 200, 200), 2, cv2.LINE_AA)
    (sw, _sh), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, f2, 1)
    cv2.putText(img, subtitle, ((width - sw) // 2, height // 2 + int(30 * f1)), cv2.FONT_HERSHEY_SIMPLEX, f2, (130, 140, 150), 1, cv2.LINE_AA)
    return img


class WebApp:
    """与 HTTP 传输解耦的应用逻辑，便于单元测试。"""

    def __init__(
        self,
        pipeline: LivePipeline,
        *,
        record_dir: str | Path = "recordings",
        jpeg_quality: int = 80,
        stream_max_fps: float = 30.0,
        static_dir: str | Path | None = None,
    ) -> None:
        self.pipeline = pipeline
        #: 若服务由 ``2eyes lab`` 启动，这里会挂载 :class:`twoeyes.lab.RouteLab` 管理器
        self.lab: Any = None
        self.record_dir = Path(record_dir)
        self.jpeg_quality = int(max(30, min(95, int(jpeg_quality))))
        self.stream_max_fps = float(max(1.0, stream_max_fps))
        self.static_dir = Path(static_dir) if static_dir is not None else STATIC_DIR
        self._cache_lock = threading.Lock()
        self._jpeg_cache: dict[str, tuple[int, bytes]] = {}
        self._placeholder_cache: dict[tuple[int, int, bool], np.ndarray] = {}

    # ------------------------------------------------------------------ #
    # 编码辅助
    # ------------------------------------------------------------------ #
    def _encode_jpeg(self, image: np.ndarray) -> bytes:
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            raise TwoEyesError("JPEG 编码失败")
        return bytes(buf.tobytes())

    def placeholder(self, frame: ProcessedFrame | None = None, view: str | None = None) -> np.ndarray:
        if frame is not None:
            width, height = int(frame.left.shape[1]), int(frame.left.shape[0])
        elif self.pipeline.calibration is not None:
            width, height = int(self.pipeline.calibration.image_size[0]), int(self.pipeline.calibration.image_size[1])
        else:
            width, height = 640, 480
        ready = self.pipeline.depth_enabled
        if view == "right" and getattr(self.pipeline, "native_depth", False):
            key: tuple = (width, height, "no-second-view")
            title, subtitle = "NO SECOND VIEW", "Astra native depth mode: color + depth only"
        else:
            key = (width, height, ready)
            if ready:
                title, subtitle = "WAITING FOR DEPTH", "depth has not produced a frame yet"
            else:
                title, subtitle = "NO DEPTH MAP", "calibrate the cameras first: 2eyes calibrate"
        with self._cache_lock:
            cached = self._placeholder_cache.get(key)
        if cached is not None:
            return cached
        img = _placeholder_image(width, height, title, subtitle)
        with self._cache_lock:
            self._placeholder_cache[key] = img
        return img

    def _frame_jpeg(self, view: str, frame: ProcessedFrame) -> bytes | None:
        with self._cache_lock:
            cached = self._jpeg_cache.get(view)
            if cached is not None and cached[0] == frame.index:
                return cached[1]
        image = self.pipeline.view_image(frame, view)
        if image is None and getattr(self.pipeline, "stream_stays_open", False):
            # 路线切换瞬间的旧帧：不缓存占位图，避免新路线首帧被误判为已编码
            return None  # type: ignore[return-value]
        if image is None:
            image = self.placeholder(frame, view=view)
        data = self._encode_jpeg(image)
        with self._cache_lock:
            self._jpeg_cache[view] = (frame.index, data)
        return data

    # ------------------------------------------------------------------ #
    # API
    # ------------------------------------------------------------------ #
    def status(self) -> dict[str, Any]:
        st = self.pipeline.status()
        st["version"] = __version__
        return st

    def measure(self, u: float, v: float) -> tuple[int, dict[str, Any]]:
        try:
            u, v = float(u), float(v)
        except (TypeError, ValueError):
            return 400, {"ok": False, "error": "参数 u、v 必须是数字"}
        if not (np.isfinite(u) and np.isfinite(v)):
            return 400, {"ok": False, "error": "参数 u、v 必须是有限数值"}
        frame = self.pipeline.latest()
        if frame is None:
            return 503, {"ok": False, "error": "尚无画面，请稍候再试"}
        if frame.depth is None:
            return 409, {"ok": False, "error": "当前没有深度图：尚未标定或深度计算已关闭"}
        measurement = self.pipeline.measure(u, v)
        if measurement is None:
            return 503, {"ok": False, "error": "尚无画面，请稍候再试"}
        payload = {"ok": True}
        payload.update(measurement.to_dict())
        return 200, payload

    def settings(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if not isinstance(payload, dict):
            return 400, {"ok": False, "error": "请求体必须是 JSON 对象"}
        kwargs: dict[str, Any] = {}
        if "colormap" in payload:
            kwargs["colormap"] = payload["colormap"]
        if "max_depth_m" in payload:
            value = payload["max_depth_m"]
            if isinstance(value, bool):
                return 400, {"ok": False, "error": "max_depth_m 必须是数字"}
            kwargs["max_depth_m"] = value
        if not kwargs:
            return 400, {"ok": False, "error": "没有可更新的设置项（支持 colormap、max_depth_m）"}
        try:
            self.pipeline.set_settings(**kwargs)
        except TwoEyesError as exc:
            return 400, {"ok": False, "error": str(exc)}
        st = self.status()
        st["ok"] = True
        return 200, st

    def record(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if not isinstance(payload, dict):
            return 400, {"ok": False, "error": "请求体必须是 JSON 对象"}
        action = str(payload.get("action", "")).strip().lower()
        if action == "start":
            if self.pipeline.recording:
                return 200, {
                    "ok": True, "recording": True,
                    "path": self.pipeline.record_path, "elapsed_s": round(self.pipeline.record_elapsed, 1),
                }
            try:
                self.record_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                path = self.record_dir / f"2eyes-{stamp}.mp4"
                suffix = 1
                while path.exists():
                    suffix += 1
                    path = self.record_dir / f"2eyes-{stamp}-{suffix}.mp4"
                self.pipeline.start_recording(path)
            except TwoEyesError as exc:
                return 409, {"ok": False, "error": str(exc)}
            except OSError as exc:
                return 500, {"ok": False, "error": f"无法创建录像目录：{exc}"}
            return 200, {"ok": True, "recording": True, "path": str(path), "elapsed_s": 0.0}
        if action == "stop":
            elapsed = self.pipeline.record_elapsed
            path = self.pipeline.stop_recording()
            return 200, {
                "ok": True, "recording": False,
                "path": str(path) if path is not None else None, "elapsed_s": round(elapsed, 1),
            }
        return 400, {"ok": False, "error": "action 必须是 start 或 stop"}

    def snapshot(self, view: str = "all") -> tuple[int, str, bytes, str]:
        """返回 ``(status, content_type, body, filename)``。"""
        if view not in ("left", "right", "depth", "all"):
            body = json.dumps({"ok": False, "error": "view 必须是 left / right / depth / all"}, ensure_ascii=False).encode("utf-8")
            return 400, "application/json; charset=utf-8", body, ""
        frame = self.pipeline.latest()
        if frame is None:
            body = json.dumps({"ok": False, "error": "尚无画面，请稍候再试"}, ensure_ascii=False).encode("utf-8")
            return 503, "application/json; charset=utf-8", body, ""
        data = self._frame_jpeg(view, frame)
        if data is None:
            body = json.dumps({"ok": False, "error": "路线正在切换，请稍后重试"}, ensure_ascii=False).encode("utf-8")
            return 503, "application/json; charset=utf-8", body, ""
        filename = f"2eyes-{view}-{time.strftime('%Y%m%d-%H%M%S')}.jpg"
        return 200, "image/jpeg", data, filename

    # ------------------------------------------------------------------ #
    # MJPEG 流
    # ------------------------------------------------------------------ #
    def stream_frames(self, view: str) -> Iterator[bytes]:
        """持续产出指定视图的 JPEG 帧（供 multipart/x-mixed-replace 使用）。"""
        if view not in ("left", "right", "depth"):
            raise ValueError(f"未知视图：{view!r}")
        last_index: int | None = None
        min_interval = 1.0 / self.stream_max_fps
        next_allowed = 0.0
        while True:
            frame = self.pipeline.wait_next(last_index, timeout=1.0)
            if frame is None:
                # 普通管线出错即结束流；路线测试台（可随时切换/重试路线）保持连接等待新帧
                stays_open = bool(getattr(self.pipeline, "stream_stays_open", False))
                if self.pipeline.error and not stays_open:
                    break
                continue
            last_index = frame.index
            now = time.monotonic()
            if now < next_allowed:
                continue
            next_allowed = now + min_interval
            jpeg = self._frame_jpeg(view, frame)
            if jpeg is None:
                continue
            yield jpeg


class TwoEyesHTTPServer(ThreadingHTTPServer):
    """带 :class:`WebApp` 引用的多线程 HTTP 服务器。"""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], app: WebApp, verbose: bool = False) -> None:
        self.app = app
        self.verbose = verbose
        super().__init__(server_address, _RequestHandler)


class _RequestHandler(BaseHTTPRequestHandler):
    server_version = f"2eyes/{__version__}"
    protocol_version = "HTTP/1.1"
    server: TwoEyesHTTPServer  # type: ignore[assignment]

    # ------------------------------------------------------------------ #
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003 - 基类命名
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def _send(
        self,
        status: int,
        content_type: str,
        body: bytes,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
        if extra_headers:
            headers.update(extra_headers)
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, "application/json; charset=utf-8", body)

    # ------------------------------------------------------------------ #
    def _serve_static(self, name: str) -> None:
        static_dir = self.server.app.static_dir.resolve()
        target = (static_dir / name).resolve()
        if not target.is_relative_to(static_dir) or not target.is_file():
            self._send_json(404, {"ok": False, "error": f"静态资源不存在：{name}"})
            return
        data = target.read_bytes()
        ctype = CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self._send(200, ctype, data, {"Cache-Control": "no-cache"})

    def _serve_stream(self, view: str) -> None:
        app = self.server.app
        self.send_response(200)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if self.command == "HEAD":
            return
        try:
            for jpeg in app.stream_frames(view):
                chunk = (
                    f"--{MJPEG_BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg)}\r\n\r\n"
                ).encode("ascii") + jpeg + b"\r\n"
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    # ------------------------------------------------------------------ #
    def do_GET(self) -> None:  # noqa: N802 - 基类命名
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        app = self.server.app
        try:
            if path in ("/", "/index.html"):
                self._serve_static("index.html")
            elif path in ("/lab", "/lab/"):
                self._serve_static("lab.html")
            elif path.startswith("/static/"):
                self._serve_static(path[len("/static/"):])
            elif path == "/favicon.ico":
                self._send(204, "image/x-icon", b"")
            elif path == "/healthz":
                self._send_json(200, {"ok": True, "version": __version__})
            elif path == "/api/status":
                self._send_json(200, app.status())
            elif path == "/api/lab/routes":
                lab = getattr(app, "lab", None)
                if lab is None:
                    self._send_json(404, {"ok": False, "error": "当前服务未启用路线测试台（请用 `2eyes lab` 启动）"})
                else:
                    self._send_json(200, {"ok": True, "routes": lab.routes(), "config": lab.public_config()})
            elif path == "/api/lab/status":
                lab = getattr(app, "lab", None)
                if lab is None:
                    self._send_json(404, {"ok": False, "error": "当前服务未启用路线测试台（请用 `2eyes lab` 启动）"})
                else:
                    st = dict(lab.status())
                    st["version"] = __version__
                    st["ok"] = True
                    self._send_json(200, st)
            elif path == "/api/measure":
                raw_u = query.get("u", [None])[0]
                raw_v = query.get("v", [None])[0]
                try:
                    u, v = float(raw_u), float(raw_v)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    self._send_json(400, {"ok": False, "error": "缺少参数或参数不是数字：需要 u=<数字>&v=<数字>"})
                    return
                status, payload = app.measure(u, v)
                self._send_json(status, payload)
            elif path == "/api/snapshot":
                view = (query.get("view") or ["all"])[0].strip().lower()
                status, ctype, body, filename = app.snapshot(view)
                if ctype == "image/jpeg":
                    self._send(status, ctype, body, {"Content-Disposition": f'attachment; filename="{filename}"'})
                else:
                    self._send(status, ctype, body)
            elif path.startswith("/stream/"):
                view = path[len("/stream/"):]
                if view not in ("left", "right", "depth"):
                    self._send_json(404, {"ok": False, "error": "未知的视频流（可选 left / right / depth）"})
                    return
                self._serve_stream(view)
            else:
                self._send_json(404, {"ok": False, "error": f"未找到：{path}"})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # pragma: no cover - 最后防线
            try:
                self._send_json(500, {"ok": False, "error": f"服务器内部错误：{exc}"})
            except Exception:
                pass

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        app = self.server.app
        try:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length < 0 or length > MAX_BODY_BYTES:
                self._send_json(413, {"ok": False, "error": "请求体过大"})
                return
            raw = self.rfile.read(length) if length else b""
            try:
                payload = json.loads(raw.decode("utf-8")) if raw else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"ok": False, "error": "请求体不是合法的 JSON"})
                return
            if path == "/api/record":
                status, response = app.record(payload)
                self._send_json(status, response)
            elif path == "/api/settings":
                status, response = app.settings(payload)
                self._send_json(status, response)
            elif path == "/api/lab/select":
                lab = getattr(app, "lab", None)
                if lab is None:
                    self._send_json(404, {"ok": False, "error": "当前服务未启用路线测试台（请用 `2eyes lab` 启动）"})
                    return
                if not isinstance(payload, dict) or not payload.get("route"):
                    self._send_json(400, {"ok": False, "error": "请求体需要 {\"route\": \"<路线id>\"}"})
                    return
                try:
                    st = lab.select(str(payload["route"]))
                except TwoEyesError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                st = dict(st)
                st["ok"] = True
                st["version"] = __version__
                self._send_json(200, st)
            else:
                self._send_json(404, {"ok": False, "error": f"未找到：{path}"})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # pragma: no cover
            try:
                self._send_json(500, {"ok": False, "error": f"服务器内部错误：{exc}"})
            except Exception:
                pass


def attach_pipeline_server(
    pipeline: LivePipeline,
    host: str = "127.0.0.1",
    port: int = 8737,
    *,
    record_dir: str | Path = "recordings",
    jpeg_quality: int = 80,
    stream_max_fps: float = 30.0,
    verbose: bool = False,
) -> tuple[TwoEyesHTTPServer, WebApp]:
    """创建（尚未启动的）HTTP 服务器，``port=0`` 时由系统分配端口。"""
    app = WebApp(pipeline, record_dir=record_dir, jpeg_quality=jpeg_quality, stream_max_fps=stream_max_fps)
    server = TwoEyesHTTPServer((host, int(port)), app, verbose=verbose)
    return server, app
