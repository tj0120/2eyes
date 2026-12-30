"""路线测试台（Route Lab）：在同一个 Web 界面中逐项测试各深度技术路线与技术组合。

每条“路线”都是一套可独立运行的 :class:`~twoeyes.pipeline.LivePipeline` 配置：

基础路线
    - ``demo``              合成双目场景 + SGBM（无需硬件基线）
    - ``stereo``            双 USB 摄像头 + 棋盘格标定 + SGBM
    - ``astra``             Orbbec Astra 原生深度（OpenNI2）
    - ``depthpro2-s``       Apple Depth Pro 2-S 单目度量深度（任意单 RGB 输入）
    - ``depthpro2-b``       Apple Depth Pro 2-B 单目度量深度
    - ``lotus+depthpro2-s`` EnVision Lotus 仿射深度 + Depth Pro 2-S 尺度锚点

技术组合
    - ``astra+lingbot``           Astra 原生深度 + LingBot-Depth 深度补全/增强
    - ``stereo+lingbot``          双 USB SGBM + LingBot-Depth
    - ``depthpro2-s+lingbot``     Depth Pro 2-S + LingBot-Depth
    - ``depthpro2-b+lingbot``     Depth Pro 2-B + LingBot-Depth

同一时刻只运行一条路线（相机/显存互斥）；切换路线时后台线程加载新路线，旧的管线先关闭。
增强路线默认异步增强（预览保持采集帧率，深度图按模型速率刷新）。
"""

from __future__ import annotations

import importlib.util
import os
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .astra import AstraSource, resolve_openni_dist
from .calibration import Calibration
from .capture import CameraConfig, CameraSource, DemoSource, StereoCameraSource
from .demo import DemoScene
from .depth import DepthConfig
from .errors import CaptureError, TwoEyesError
from .foundation import (
    DEFAULT_ALIGN_MODEL,
    DepthPro2Estimator,
    LingBotRefiner,
    LotusEstimator,
    MonocularSource,
)
from .pipeline import LivePipeline

DEFAULT_LOTUS_REPO = Path.home() / ".local/share/2eyes/ai/Lotus"
DEFAULT_MAX_DEPTH_M = 8.0
LINGBOT_LEVEL_DEFAULT = 9


# --------------------------------------------------------------------------- #
# 配置与路线描述
# --------------------------------------------------------------------------- #
@dataclass
class LabConfig:
    """测试台公共配置（从 CLI ``2eyes lab`` 传入）。"""

    left: int = 0
    right: int = 1
    width: int = 640
    height: int = 480
    fps: float = 30.0
    fourcc: str | None = None
    calib: str | None = None            # 立体路线的标定文件；None → ./calibration.json
    openni_dist: str | None = None
    lingbot_model: str | None = None
    lingbot_level: int = LINGBOT_LEVEL_DEFAULT
    lotus_repo: str | None = None
    lotus_model: str | None = None
    mono_input: str = "auto"            # auto | camera | astra-color | demo
    mono_camera: int = 0
    max_depth_m: float = DEFAULT_MAX_DEPTH_M
    record_dir: str = "recordings"
    jpeg_quality: int = 80


@dataclass
class RouteSpec:
    id: str
    name: str
    group: str                          # "single" | "combo"
    description: str
    requires: tuple[str, ...] = ()
    check: Callable[[], tuple[bool, str | None]] = field(default=lambda: (True, None))
    build: Callable[[], LivePipeline] = field(default=None)  # type: ignore[assignment]
    badge: str | None = None

    def to_dict(self, available: bool, reason: str | None) -> dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "group": self.group,
            "description": self.description, "requires": list(self.requires),
            "available": bool(available), "reason": reason, "badge": self.badge,
        }


# --------------------------------------------------------------------------- #
# 单 RGB 输入源（用于 Depth Pro 2 / Lotus 这类单目路线）
# --------------------------------------------------------------------------- #
class DemoColorCamera:
    """把合成演示场景的左目彩色画面当作“单摄像头”输入（无需 UVC 权限）。"""

    def __init__(self, width: int = 640, height: int = 480, fps: float = 12.0, seed: int = 7) -> None:
        self.actual_size = (int(width), int(height))
        self.actual_fps = float(fps)
        self._scene = DemoScene(width=int(width), height=int(height), seed=seed)
        self._fps = max(1.0, float(fps))
        self._t0 = time.monotonic()
        self._next = self._t0
        self._seq = 0
        self._closed = False

    def start(self) -> "DemoColorCamera":
        self._t0 = time.monotonic()
        self._next = self._t0
        self._closed = False
        return self

    def read(self, timeout: float = 1.0):
        if self._closed:
            return None
        wait = self._next - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._next = max(self._next + 1.0 / self._fps, time.monotonic())
        left, _right = self._scene.render(time.monotonic() - self._t0)
        self._seq += 1
        return left, time.monotonic(), self._seq

    def close(self) -> None:
        self._closed = True


def _resolve_mono_input(config: LabConfig) -> str:
    mode = str(config.mono_input or "auto").strip().lower()
    if mode in ("camera", "astra-color", "demo"):
        return mode
    if mode != "auto":
        raise TwoEyesError(f"未知的 --mono-input：{config.mono_input!r}（可选 auto/camera/astra-color/demo）")
    # auto：优先 Astra 彩色（OpenNI 不受 macOS TCC 相机权限影响），否则普通摄像头
    if _astra_problem(config)[0] is None:
        return "astra-color"
    return "camera"


def _make_mono_camera(config: LabConfig, mono_input: str) -> Any:
    width, height = int(config.width), int(config.height)
    if mono_input == "astra-color":
        return AstraSource(width=width, height=height, fps=int(config.fps), openni_dist=config.openni_dist)
    if mono_input == "demo":
        return DemoColorCamera(width=width, height=height, fps=min(12.0, float(config.fps) or 12.0))
    return CameraSource(
        int(config.mono_camera),
        CameraConfig(width=width, height=height, fps=float(config.fps), fourcc=config.fourcc),
        "mono",
    )


# --------------------------------------------------------------------------- #
# 可用性检查
# --------------------------------------------------------------------------- #
def _astra_problem(config: LabConfig) -> tuple[str | None, str | None]:
    """返回 (可用时 None / 不可用时的短原因, 不可用时的详细修复提示)。"""
    if importlib.util.find_spec("openni") is None:
        return "未安装 openni", '需要 Astra 支持：pip install -e ".[astra]"，并准备 OpenNI2 运行时（见 README）'
    try:
        resolve_openni_dist(config.openni_dist)
    except TwoEyesError as exc:
        return "未找到 OpenNI2 运行时", str(exc)
    return None, None


def _depthpro_problem() -> tuple[str | None, str | None]:
    if importlib.util.find_spec("depth_pro_2") is None:
        return "未安装 depth_pro_2", '需要 Apple Depth Pro 2：pip install -e ".[depthpro2]"（首次使用自动下载权重）'
    return None, None


def _lingbot_problem() -> tuple[str | None, str | None]:
    if importlib.util.find_spec("mdm") is None:
        return "未安装 LingBot-Depth (mdm)", "请克隆 https://github.com/Robbyant/lingbot-depth 并 pip install --no-deps -e ./lingbot-depth"
    if importlib.util.find_spec("torch") is None:
        return "未安装 torch", "pip install torch torchvision"
    return None, None


def _lotus_problem(config: LabConfig) -> tuple[str | None, str | None]:
    missing = [m for m in ("diffusers", "transformers", "accelerate", "torch") if importlib.util.find_spec(m) is None]
    if missing:
        return (
            "缺少 " + ", ".join(missing),
            "Lotus 需要：" + " ".join(missing) + "（建议独立环境：torch 2.5.1 + diffusers 0.35.2 + transformers 4.57.3 + accelerate 1.10.1）",
        )
    if importlib.util.find_spec("depth_pro_2") is None:
        return "缺少 depth_pro_2（尺度锚点）", 'Lotus 需要 Depth Pro 2 做度量锚点：pip install -e ".[depthpro2]"'
    repo = Path(config.lotus_repo or os.environ.get("LOTUS_REPO") or DEFAULT_LOTUS_REPO).expanduser()
    if not (repo / "pipeline.py").is_file():
        return "未找到 Lotus 官方仓库", f"请 git clone https://github.com/EnVision-Research/Lotus 后用 --lotus-repo 指定（当前查找：{repo}）"
    return None, None


def _stereo_problem(config: LabConfig) -> tuple[str | None, str | None]:
    path = Path(config.calib) if config.calib else Path("calibration.json")
    if not path.is_file():
        return "需要棋盘格标定", f"未找到标定文件 {path}；请先运行 `2eyes calibrate`（或 2eyes lab --calib PATH）"
    return None, None


def _first_problem(*problems: tuple[str | None, str | None]) -> tuple[bool, str | None]:
    for short, _detail in problems:
        if short:
            return False, short
    return True, None


# --------------------------------------------------------------------------- #
# 默认路线表
# --------------------------------------------------------------------------- #
def default_routes(config: LabConfig) -> list[RouteSpec]:
    """构建十条默认路线的规格（检查/构造器闭包）。"""
    width, height, fps = int(config.width), int(config.height), float(config.fps)
    depth_cfg = DepthConfig(max_depth_m=float(config.max_depth_m), min_depth_m=0.05)
    mono_input = _resolve_mono_input(config)

    def make_mono(preset: str) -> MonocularSource:
        cam = _make_mono_camera(config, mono_input)
        return MonocularSource(
            camera=cam, model=preset, align_model=None, max_depth_m=float(config.max_depth_m),
        )

    def make_lotus() -> MonocularSource:
        cam = _make_mono_camera(config, mono_input)
        return MonocularSource(
            camera=cam, model="lotus",
            model_kwargs={
                "lotus_repo": str(config.lotus_repo) if config.lotus_repo else None,
                "model_id": config.lotus_model,
            },
            align_model=DEFAULT_ALIGN_MODEL, max_depth_m=float(config.max_depth_m),
        )

    def make_lingbot() -> LingBotRefiner:
        return LingBotRefiner(
            model_id=config.lingbot_model,
            resolution_level=int(config.lingbot_level),
            max_depth_m=float(config.max_depth_m),
        )

    def stereo_source_and_calib() -> tuple[StereoCameraSource, Calibration]:
        path = Path(config.calib) if config.calib else Path("calibration.json")
        calib = Calibration.load(path)
        cam_cfg = CameraConfig(width=width, height=height, fps=fps, fourcc=config.fourcc)
        return StereoCameraSource(int(config.left), int(config.right), cam_cfg), calib

    def pipeline(source: Any, calib: Calibration | None, refiner: Any = None) -> LivePipeline:
        return LivePipeline(
            source, calib, depth_cfg,
            colormap="turbo", max_depth_m=float(config.max_depth_m),
            refiner=refiner, refine_async=refiner is not None,
        )

    def build_demo() -> LivePipeline:
        source = DemoSource(fps=min(24.0, fps or 24.0))
        return pipeline(source, source.scene.calibration)

    def build_stereo() -> LivePipeline:
        source, calib = stereo_source_and_calib()
        return pipeline(source, calib)

    def build_astra() -> LivePipeline:
        source = AstraSource(width=width, height=height, fps=int(fps), openni_dist=config.openni_dist)
        return pipeline(source, None)

    def build_mono(preset: str) -> LivePipeline:
        source = make_mono(preset)
        return pipeline(source, None)

    def build_lotus() -> LivePipeline:
        source = make_lotus()
        return pipeline(source, None)

    def build_stereo_lingbot() -> LivePipeline:
        source, calib = stereo_source_and_calib()
        return pipeline(source, calib, make_lingbot())

    def build_astra_lingbot() -> LivePipeline:
        source = AstraSource(width=width, height=height, fps=int(fps), openni_dist=config.openni_dist)
        return pipeline(source, None, make_lingbot())

    def build_mono_lingbot(preset: str) -> LivePipeline:
        source = make_mono(preset)
        return pipeline(source, None, make_lingbot())

    mono_label = {"astra-color": "Astra 彩色画面", "camera": f"UVC 摄像头 #{int(config.mono_camera)}", "demo": "合成演示画面"}[mono_input]
    probs: dict[str, tuple[bool, str | None]] = {
        "demo": (True, None),
        "stereo": _first_problem(_stereo_problem(config)),
        "astra": _first_problem(_astra_problem(config)),
        "depthpro2": _first_problem(_depthpro_problem()),
        "lotus": _first_problem(_lotus_problem(config)),
        "lingbot": _first_problem(_lingbot_problem()),
    }
    routes: list[RouteSpec] = [
        RouteSpec(
            "demo", "演示双目 SGBM", "single",
            "内置合成双目场景（1.6 m 墙 + 0.6 m 球），棋盘格标定可免，作为几何双目基线。",
            requires=("无需硬件",), badge="基线",
            check=lambda: probs["demo"], build=build_demo,
        ),
        RouteSpec(
            "stereo", "双 USB 双目 SGBM", "single",
            "两个 UVC 摄像头 + 棋盘格标定 + SGBM 立体匹配（2eyes 经典路线）。",
            requires=("2 个 UVC 摄像头", "calibration.json"),
            check=lambda: probs["stereo"], build=build_stereo,
        ),
        RouteSpec(
            "astra", "Astra 原生深度", "single",
            "Orbbec Astra 初代结构光深度（OpenNI2，640×480@30fps），深度由相机内部计算，无需标定。",
            requires=("Orbbec Astra", "openni + OpenNI2"), badge="硬件深度",
            check=lambda: probs["astra"], build=build_astra,
        ),
        RouteSpec(
            "depthpro2-s", "Depth Pro 2-S 单目", "single",
            f"Apple Depth Pro 2-S（24M）单 RGB 输入 → 米制深度 + 自动焦距估计；RGB 输入：{mono_label}。",
            requires=("depth_pro_2", "权重 ~190 MB（首次自动下载）"), badge="AI 单目",
            check=lambda: probs["depthpro2"], build=lambda: build_mono("depthpro2-s"),
        ),
        RouteSpec(
            "depthpro2-b", "Depth Pro 2-B 单目", "single",
            f"Apple Depth Pro 2-B（97M），更慢但更准；RGB 输入：{mono_label}。",
            requires=("depth_pro_2", "权重 ~480 MB（首次自动下载）"), badge="AI 单目",
            check=lambda: probs["depthpro2"], build=lambda: build_mono("depthpro2-b"),
        ),
        RouteSpec(
            "lotus+depthpro2-s", "Lotus + Depth Pro 2-S 对齐", "single",
            f"EnVision Lotus 扩散式仿射深度，逐帧用 Depth Pro 2-S（RANSAC 最小二乘）对齐到米制；RGB 输入：{mono_label}。",
            requires=("diffusers/transformers/accelerate", "Lotus 官方仓库", "Lotus 权重 ~5.2 GB", "Depth Pro 2-S 锚点"), badge="AI 组合",
            check=lambda: probs["lotus"], build=build_lotus,
        ),
        RouteSpec(
            "astra+lingbot", "Astra + LingBot-Depth 补全", "combo",
            "Astra 原始深度（含空洞）+ LingBot-Depth v0.5 深度补全/增强；后台异步增强，预览保持采集帧率。",
            requires=("Orbbec Astra", "mdm + LingBot 权重 ~1.28 GB"), badge="组合",
            check=lambda: _first_problem(_astra_problem(config), _lingbot_problem()), build=build_astra_lingbot,
        ),
        RouteSpec(
            "stereo+lingbot", "双 USB SGBM + LingBot-Depth", "combo",
            "SGBM 原始深度 + LingBot-Depth 补全/增强；需已标定的双 UVC 摄像头。",
            requires=("2 个 UVC 摄像头", "calibration.json", "mdm + LingBot 权重"), badge="组合",
            check=lambda: _first_problem(_stereo_problem(config), _lingbot_problem()), build=build_stereo_lingbot,
        ),
        RouteSpec(
            "depthpro2-s+lingbot", "Depth Pro 2-S + LingBot-Depth", "combo",
            f"Depth Pro 2-S 单目深度作为初值，再由 LingBot-Depth 补全/细化（异步增强）；RGB 输入：{mono_label}。",
            requires=("depth_pro_2", "mdm + LingBot 权重"), badge="组合",
            check=lambda: _first_problem(_depthpro_problem(), _lingbot_problem()), build=lambda: build_mono_lingbot("depthpro2-s"),
        ),
        RouteSpec(
            "depthpro2-b+lingbot", "Depth Pro 2-B + LingBot-Depth", "combo",
            f"Depth Pro 2-B 单目深度 + LingBot-Depth 补全/细化（异步增强）；RGB 输入：{mono_label}。",
            requires=("depth_pro_2", "mdm + LingBot 权重"), badge="组合",
            check=lambda: _first_problem(_depthpro_problem(), _lingbot_problem()), build=lambda: build_mono_lingbot("depthpro2-b"),
        ),
    ]
    return routes


# --------------------------------------------------------------------------- #
# 测试台管理器
# --------------------------------------------------------------------------- #
class RouteLab:
    """管理当前激活路线；对外暴露与 ``LivePipeline`` 兼容的代理接口供 WebApp 复用。"""

    #: WebApp 用它判断“路线错误不应终止 MJPEG 流”（测试台会随时切换路线）
    is_lab = True

    def __init__(self, config: LabConfig | None = None, routes: list[RouteSpec] | None = None) -> None:
        self.config = config or LabConfig()
        self._mono_input = _resolve_mono_input(self.config)
        self._routes: list[RouteSpec] = list(routes) if routes is not None else default_routes(self.config)
        self._route_map = {r.id: r for r in self._routes}
        self._lock = threading.RLock()
        self._pipeline: LivePipeline | None = None
        self._route_id: str | None = None
        self._state = "idle"                    # idle | loading | running | error
        self._error: str | None = None
        self._loading_since: float | None = None
        self._token = 0
        self._loader_thread: threading.Thread | None = None
        self._gen = 0
        self._base_index = 0
        self._closed = False

    # ---------------- 元信息 ----------------
    def routes(self) -> list[dict[str, Any]]:
        out = []
        for spec in self._routes:
            try:
                ok, reason = spec.check()
            except Exception as exc:  # 检查器异常不影响列表
                ok, reason = False, f"检查失败：{exc}"
            out.append(spec.to_dict(ok, reason))
        return out

    def public_config(self) -> dict[str, Any]:
        return {
            "width": int(self.config.width), "height": int(self.config.height),
            "fps": float(self.config.fps),
            "max_depth_m": float(self.config.max_depth_m),
            "mono_input": self._mono_input,
            "calib": str(self.config.calib or "calibration.json"),
            "lingbot_level": int(self.config.lingbot_level),
            "lingbot_model": self.config.lingbot_model or "robbyant/lingbot-depth-pretrain-vitl-14-v0.5",
        }

    # ---------------- 切换路线 ----------------
    def select(self, route_id: str) -> dict[str, Any]:
        spec = self._route_map.get(str(route_id))
        if spec is None:
            raise TwoEyesError(f"未知的测试路线：{route_id!r}")
        ok, reason = spec.check()
        if not ok:
            raise TwoEyesError(f"路线「{spec.name}」当前不可用：{reason}")
        with self._lock:
            if self._closed:
                raise TwoEyesError("测试台已关闭")
            self._token += 1
            token = self._token
            old = self._pipeline
            self._pipeline = None
            self._route_id = spec.id
            self._state = "loading"
            self._error = None
            self._loading_since = time.monotonic()
            self._base_index = self._gen * 1_000_000 if self._gen else 0  # 保持跨路线帧序号单调
            thread = threading.Thread(target=self._load_route, args=(spec, token, old), name="2eyes-lab-loader", daemon=True)
            self._loader_thread = thread
        thread.start()
        return self.status()

    def _load_route(self, spec: RouteSpec, token: int, old: LivePipeline | None) -> None:
        try:
            if old is not None:
                try:
                    old.close()
                except Exception:
                    pass
            pipeline = spec.build()
            if token != self._token:
                try:
                    pipeline.close()
                except Exception:
                    pass
                return
            pipeline.start()
            with self._lock:
                if token != self._token or self._closed:
                    try:
                        pipeline.close()
                    except Exception:
                        pass
                    return
                self._gen += 1
                self._base_index = self._gen * 1_000_000
                self._pipeline = pipeline
                self._state = "running"
                self._error = None
                self._loading_since = None
        except Exception as exc:
            with self._lock:
                if token == self._token:
                    self._state = "error"
                    self._error = str(exc) or type(exc).__name__
                    self._loading_since = None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._token += 1
            pipeline = self._pipeline
            self._pipeline = None
            thread = self._loader_thread
            self._loader_thread = None
        if pipeline is not None:
            try:
                pipeline.close()
            except Exception:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)

    # ---------------- 状态 ----------------
    def status(self) -> dict[str, Any]:
        with self._lock:
            pipeline = self._pipeline
            state = self._state
            route_id = self._route_id
            error = self._error
            loading_since = self._loading_since
        spec = self._route_map.get(route_id) if route_id else None
        base: dict[str, Any] = {
            "ok": True,
            "lab": True,
            "state": state,
            "route_id": route_id,
            "route_name": spec.name if spec else None,
            "route_group": spec.group if spec else None,
            "route_description": spec.description if spec else None,
            "error": error,
            "loading_ms": int((time.monotonic() - loading_since) * 1000) if loading_since else None,
            "mono_input": self._mono_input,
        }
        if pipeline is not None:
            try:
                st = pipeline.status()
            except Exception as exc:  # 防御
                st = {"ok": False, "error": str(exc)}
            base.update(st)
            base.update({"lab": True, "state": state, "route_id": route_id, "error": error})
        else:
            base.update({
                "source": None, "mode": "idle", "native_depth": False, "calibrated": False,
                "depth_enabled": False, "width": 0, "height": 0, "fps": 0.0,
                "baseline_m": None, "focal_px": None, "max_depth_m": float(self.config.max_depth_m),
                "colormap": "turbo", "recording": False, "record_path": None,
                "refiner": None, "refiner_model": None, "model": None,
                "error": error,
            })
        return base

    # ---------------- 代理接口（与 LivePipeline 兼容，供 WebApp 复用） ----------------
    def _wrap(self, frame: Any) -> Any:
        if frame is None:
            return None
        with self._lock:
            base = self._base_index
        return replace(frame, index=int(frame.index) + int(base))

    @property
    def stream_stays_open(self) -> bool:
        """测试台的 MJPEG 流在路线报错/切换后应保持连接，等待下一条路线出帧。"""
        return True

    def latest(self) -> Any:
        with self._lock:
            pipeline = self._pipeline
        if pipeline is None:
            return None
        return self._wrap(pipeline.latest())

    def wait_next(self, last_index: int | None = None, timeout: float = 1.0) -> Any:
        with self._lock:
            pipeline = self._pipeline
            base = self._base_index
        if pipeline is None:
            time.sleep(min(max(0.0, float(timeout)), 0.05))
            return None
        local_last: int | None
        if last_index is None or int(last_index) < int(base):
            local_last = None
        else:
            local_last = int(last_index) - int(base)
        frame = pipeline.wait_next(local_last, timeout=timeout)
        return self._wrap(frame)

    def measure(self, u: float, v: float, **kwargs: Any):
        with self._lock:
            pipeline = self._pipeline
        if pipeline is None:
            return None
        return pipeline.measure(u, v, **kwargs)

    def view_image(self, frame: Any, view: str, placeholder: np.ndarray | None = None) -> np.ndarray | None:
        with self._lock:
            pipeline = self._pipeline
        if pipeline is None:
            return None
        return pipeline.view_image(frame, view, placeholder)

    def depth_visual(self, frame: Any) -> np.ndarray | None:
        with self._lock:
            pipeline = self._pipeline
        if pipeline is None:
            return None
        return pipeline.depth_visual(frame)

    def snapshot(self, view: str = "all") -> np.ndarray | None:
        with self._lock:
            pipeline = self._pipeline
        if pipeline is None:
            return None
        return pipeline.snapshot(view)

    def set_settings(self, **kwargs: Any) -> None:
        with self._lock:
            pipeline = self._pipeline
        if pipeline is not None:
            pipeline.set_settings(**kwargs)
        else:
            raise TwoEyesError("当前没有运行中的路线")

    def start_recording(self, path: str | Path) -> Path:
        with self._lock:
            pipeline = self._pipeline
        if pipeline is None:
            raise TwoEyesError("当前没有运行中的路线")
        return pipeline.start_recording(path)

    def stop_recording(self) -> Path | None:
        with self._lock:
            pipeline = self._pipeline
        if pipeline is None:
            return None
        return pipeline.stop_recording()

    # ---- 只读属性代理 ----
    @property
    def recording(self) -> bool:
        with self._lock:
            pipeline = self._pipeline
        return bool(pipeline.recording) if pipeline is not None else False

    @property
    def record_path(self) -> str | None:
        with self._lock:
            pipeline = self._pipeline
        return pipeline.record_path if pipeline is not None else None

    @property
    def record_elapsed(self) -> float:
        with self._lock:
            pipeline = self._pipeline
        return pipeline.record_elapsed if pipeline is not None else 0.0

    @property
    def depth_enabled(self) -> bool:
        with self._lock:
            pipeline = self._pipeline
        return bool(pipeline.depth_enabled) if pipeline is not None else False

    @property
    def native_depth(self) -> bool:
        with self._lock:
            pipeline = self._pipeline
        return bool(pipeline.native_depth) if pipeline is not None else False

    @property
    def calibration(self) -> Calibration | None:
        with self._lock:
            pipeline = self._pipeline
        return pipeline.calibration if pipeline is not None else None

    @property
    def colormap(self) -> str:
        with self._lock:
            pipeline = self._pipeline
        return pipeline.colormap if pipeline is not None else "turbo"

    @property
    def max_depth_m(self) -> float:
        with self._lock:
            pipeline = self._pipeline
        return float(pipeline.max_depth_m) if pipeline is not None else float(self.config.max_depth_m)

    @property
    def error(self) -> str | None:
        with self._lock:
            if self._error:
                return self._error
            pipeline = self._pipeline
        return pipeline.error if pipeline is not None else None
