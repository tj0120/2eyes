"""2eyes 命令行入口。

::

    2eyes devices                       列出可用摄像头
    2eyes calibrate --live ...          实时采集棋盘格并标定
    2eyes calibrate --left-dir ...      用已有左右目图像对离线标定
    2eyes run ...                       OpenCV 实时窗口（+ 测距 / 录像）
    2eyes serve ...                     Web 实时预览界面
    2eyes depth --left ... --right ...  离线处理一对图像：深度图 + PLY 点云
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from . import __version__
from .astra import DEFAULT_ASTRA_FOCAL_PX, AstraSource
from .foundation import DEFAULT_ALIGN_MODEL, MonocularSource, create_foundation_model
from .calibration import (
    Calibration,
    calibrate_from_corners,
    calibrate_from_images,
    detect_corners,
    find_image_pairs,
)
from .capture import (
    CameraConfig,
    DemoSource,
    StereoCameraSource,
    list_cameras,
)
from .cloud import depth_to_pointcloud
from .demo import DEMO_BASELINE_M, DEMO_FOCAL_PX, DemoScene
from .depth import COLORMAPS, DepthConfig, StereoDepth, colorize_depth
from .errors import CalibrationError, CaptureError, TwoEyesError
from .measure import measure_pixel
from .pipeline import LivePipeline
from .rectify import StereoRectifier
from .server import attach_pipeline_server
from .viewer import run_viewer


# --------------------------------------------------------------------------- #
# 参数解析
# --------------------------------------------------------------------------- #
def parse_pattern(text: str) -> tuple[int, int]:
    """解析 ``"9x6"`` 形式的棋盘格内角点尺寸。"""
    raw = str(text).strip().lower().replace("×", "x").replace("*", "x")
    parts = raw.split("x")
    if len(parts) != 2:
        raise CalibrationError(f"棋盘格尺寸格式应为 列x行（例如 9x6），当前为 {text!r}")
    try:
        cols, rows = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise CalibrationError(f"棋盘格尺寸格式应为 列x行（例如 9x6），当前为 {text!r}") from exc
    if cols < 2 or rows < 2:
        raise CalibrationError(f"棋盘格内角点行列都必须 >= 2，当前为 {cols}x{rows}")
    return cols, rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="2eyes",
        description="2eyes — 开源双目摄像头立体视觉工具包（标定 / 校正 / 深度 / 点云 / 测距 / Web 预览）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "快速开始：\n"
            "  无硬件演示:  2eyes serve --source demo            # 浏览器打开 http://127.0.0.1:8737\n"
            "  真实双摄:    2eyes devices\n"
            "               2eyes calibrate --live --left 0 --right 1 --pattern 9x6 --square 0.025\n"
            "               2eyes run --left 0 --right 1 --calib calibration.json\n"
            "               2eyes serve --left 0 --right 1 --calib calibration.json\n"
            "  Astra 原生深度: 2eyes serve --source astra      # Orbbec Astra（OpenNI2，无需棋盘格标定）\n"
            "  单目 AI 深度:  2eyes serve --source mono --mono-model depthpro2-s   # 任意单摄像头 + Depth Pro 2\n"
            "  LingBot 增强:  2eyes serve --source astra --refine lingbot          # 深度补全（需 mdm + 权重）\n"
            "  路线测试台:    2eyes lab                        # Web 测试台：逐一切换测试全部路线与技术组合\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"2eyes {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<命令>")

    # ---- devices -------------------------------------------------------- #
    p_dev = sub.add_parser("devices", help="列出本机可用摄像头")
    p_dev.add_argument("--max-index", type=int, default=8, help="探测的索引上限 0..N-1（默认 8）")
    p_dev.add_argument("--backend", default=None, help="采集后端：auto/avfoundation/v4l2/dshow/any")
    p_dev.add_argument("--json", action="store_true", help="以 JSON 输出")
    p_dev.set_defaults(func=_cmd_devices)

    # ---- calibrate ------------------------------------------------------ #
    p_cal = sub.add_parser(
        "calibrate",
        help="棋盘格标定（实时采集或离线图像目录）",
        description="用棋盘格标定双目相机内参、外参与立体校正参数。未提供 --left-dir/--right-dir 时默认进入实时采集模式。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  实时:  2eyes calibrate --live --left 0 --right 1 --pattern 9x6 --square 0.025 --samples 20\n"
            "  离线:  2eyes calibrate --left-dir captures/left --right-dir captures/right --pattern 9x6 --square 0.025\n"
            "  实时模式下按 空格 采集一对图像，按 Enter 提前完成，按 Esc/q 取消。\n"
        ),
    )
    p_cal.add_argument("--pattern", default="9x6", help="棋盘格内角点 列x行（默认 9x6）")
    p_cal.add_argument("--square", type=float, default=0.025, help="棋盘格方格边长，单位米（默认 0.025，即 25 mm）")
    p_cal.add_argument("--left-dir", default=None, help="离线标定：左目图像目录")
    p_cal.add_argument("--right-dir", default=None, help="离线标定：右目图像目录（与左目目录按文件名排序一一对应）")
    p_cal.add_argument("--live", action="store_true", help="实时采集棋盘格（默认在未提供目录时启用）")
    p_cal.add_argument("--left", type=int, default=0, help="实时标定：左目摄像头索引（默认 0）")
    p_cal.add_argument("--right", type=int, default=1, help="实时标定：右目摄像头索引（默认 1）")
    p_cal.add_argument("--samples", type=int, default=20, help="实时标定：需要采集的图像对数量（默认 20，最少 3）")
    p_cal.add_argument("-o", "--output", default="calibration.json", help="输出标定文件（默认 calibration.json）")
    p_cal.add_argument("--width", type=int, default=640, help="实时标定：采集宽度（默认 640）")
    p_cal.add_argument("--height", type=int, default=480, help="实时标定：采集高度（默认 480）")
    p_cal.add_argument("--fps", type=float, default=30.0, help="实时标定：采集帧率（默认 30）")
    p_cal.add_argument("--fourcc", default=None, help="实时标定：像素格式（如 MJPG）")
    p_cal.add_argument("--backend", default=None, help="实时标定：采集后端")
    p_cal.set_defaults(func=_cmd_calibrate)

    # ---- run ------------------------------------------------------------ #
    p_run = sub.add_parser(
        "run", help="OpenCV 实时窗口（双目 + 深度 + 点击测距 + 录像）",
        description="打开 OpenCV 实时窗口。先运行 `2eyes calibrate` 生成 calibration.json 才能看到深度并测距。",
    )
    _add_source_args(p_run)
    _add_depth_args(p_run)
    p_run.add_argument("--record", default=None, help="启动后自动录制到指定文件（如 out.mp4）")
    p_run.add_argument("--snapshot-dir", default="snapshots", help="按 s 截图保存目录（默认 snapshots）")
    p_run.add_argument("--record-dir", default="recordings", help="按 r 录像保存目录（默认 recordings）")
    p_run.set_defaults(func=_cmd_run)

    # ---- serve ---------------------------------------------------------- #
    p_srv = sub.add_parser("serve", help="Web 实时预览界面（MJPEG + 点击测距 + 录像/快照 API）")
    _add_source_args(p_srv)
    _add_depth_args(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1，仅本机访问）")
    p_srv.add_argument("--port", type=int, default=8737, help="监听端口（默认 8737）")
    p_srv.add_argument("--record-dir", default="recordings", help="Web 录像保存目录（默认 recordings）")
    p_srv.add_argument("--jpeg-quality", type=int, default=80, help="MJPEG / 快照的 JPEG 质量 30~95（默认 80）")
    p_srv.add_argument("--verbose", action="store_true", help="打印 HTTP 访问日志")
    p_srv.set_defaults(func=_cmd_serve)

    # ---- depth ---------------------------------------------------------- #
    p_depth = sub.add_parser("depth", help="离线处理一对已标定图像：输出深度伪彩图与 PLY 点云")
    p_depth.add_argument("--left", required=True, help="左目图像路径")
    p_depth.add_argument("--right", required=True, help="右目图像路径")
    p_depth.add_argument("--calib", default="calibration.json", help="标定文件（默认 calibration.json）")
    p_depth.add_argument("--out-dir", default="out", help="输出目录（默认 out）")
    p_depth.add_argument("--ply", default=None, help="点云输出路径（默认 <out-dir>/pointcloud.ply）")
    p_depth.add_argument("--colormap", choices=list(COLORMAPS), default="turbo", help="深度图伪彩色映射（默认 turbo）")
    p_depth.add_argument("--matcher", choices=["sgbm", "bm"], default="sgbm", help="立体匹配算法（默认 sgbm）")
    p_depth.add_argument("--num-disparities", type=int, default=64, help="视差搜索范围（默认 64）")
    p_depth.add_argument("--block-size", type=int, default=9, help="匹配块大小（默认 9）")
    p_depth.add_argument("--max-depth", type=float, default=5.0, help="最大深度，单位米（默认 5.0）")
    p_depth.add_argument("--min-depth", type=float, default=0.05, help="最小深度，单位米（默认 0.05）")
    p_depth.add_argument("--wls", action="store_true", help="启用 WLS 滤波（需要 opencv-contrib-python）")
    p_depth.add_argument("--stride", type=int, default=1, help="点云像素下采样步长（默认 1）")
    p_depth.add_argument("--voxel", type=float, default=0.0, help="点云体素下采样边长（米，默认 0 表示关闭）")
    p_depth.add_argument("--binary-ply", action="store_true", help="写出二进制 PLY（更小）")
    p_depth.add_argument("--measure", default=None, metavar="U,V", help="额外测量左目校正图某个像素的距离，如 320,240")
    p_depth.set_defaults(func=_cmd_depth)

    # ---- bench（AI 深度模型评测） --------------------------------------- #
    p_bench = sub.add_parser(
        "bench",
        help="AI 深度模型评测：精度 / 覆盖率 / 延迟（以已有度量深度为参考）",
        description="用已有度量深度（如 Astra 原始深度）作参考，在相同帧上比较 Depth Pro 2 / LingBot-Depth / Lotus 的精度、覆盖率与推理延迟。",
    )
    p_bench.add_argument("--data", default=None, help="评测数据目录（*_color.png + *_depth.npy）；与 --capture 联用时为输出目录")
    p_bench.add_argument("--capture", type=int, default=0, help="先从 Astra 采集 N 帧到 --data 目录（需要 Astra 相机，参考数据含彩色画面请勿公开）")
    p_bench.add_argument("--models", default="raw,depthpro2-s,lingbot,lingbot+depthpro2-s",
                         help="逗号分隔的评测后端：raw、depthpro2-s/b/l/h、lingbot、lingbot+depthpro2-s、lotus、lotus+depthpro2-s")
    p_bench.add_argument("--anchor", default=DEFAULT_ALIGN_MODEL, help="仿射模型（Lotus）的度量锚点模型（默认 depthpro2-s）")
    p_bench.add_argument("--lingbot-model", default=None, help="LingBot-Depth 权重（HF ID / 本地 model.pt / 目录）")
    p_bench.add_argument("--lotus-repo", default=None, help="EnVision-Research/Lotus 仓库目录")
    p_bench.add_argument("--lotus-model", default=None, help="Lotus 权重（HF ID / 本地目录）")
    p_bench.add_argument("--max-frames", type=int, default=None, help="最多评测的帧数")
    p_bench.add_argument("--focal", type=float, default=520.0, help="构造内参用的焦距（像素，默认 520；只影响点云/斜向误差，不影响 Z）")
    p_bench.add_argument("--min-depth", type=float, default=0.3, help="评测有效深度下限（米，默认 0.3）")
    p_bench.add_argument("--max-depth", type=float, default=8.0, help="评测有效深度上限（米，默认 8.0）")
    p_bench.add_argument("--no-warmup", action="store_true", help="不做首次预热（首帧计时包含算子编译）")
    p_bench.add_argument("--json", dest="json_out", default=None, help="把逐帧与汇总结果写入 JSON 文件")
    p_bench.set_defaults(func=_cmd_bench)

    # ---- lab（路线测试台） ---------------------------------------------- #
    p_lab = sub.add_parser(
        "lab",
        help="路线测试台（Web）：在同一界面逐一切换测试各深度路线与技术组合",
        description="启动带路线选择器的 Web 测试台：Depth Pro 2 / LingBot-Depth / Lotus / Astra 原生深度 / 双 USB SGBM 及其组合，每条路线都可实时预览、点击测距与录像。",
    )
    p_lab.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    p_lab.add_argument("--port", type=int, default=8740, help="监听端口（默认 8740）")
    p_lab.add_argument("--left", type=int, default=0, help="双 USB 路线的左目索引（默认 0）")
    p_lab.add_argument("--right", type=int, default=1, help="双 USB 路线的右目索引（默认 1）")
    p_lab.add_argument("--calib", default=None, help="双 USB 路线标定文件（默认 ./calibration.json）")
    p_lab.add_argument("--width", type=int, default=640, help="分辨率宽（默认 640）")
    p_lab.add_argument("--height", type=int, default=480, help="分辨率高（默认 480）")
    p_lab.add_argument("--fps", type=float, default=30.0, help="采集帧率（默认 30）")
    p_lab.add_argument("--fourcc", default=None, help="UVC 像素格式（如 MJPG）")
    p_lab.add_argument("--openni-dist", default=None, help="Astra 的 OpenNI2 运行时目录")
    p_lab.add_argument("--lingbot-model", default=None, help="LingBot-Depth 权重（HF ID / 本地 model.pt / 目录）")
    p_lab.add_argument("--lingbot-level", type=int, default=9, help="LingBot-Depth 分辨率等级 3~9（默认 9）")
    p_lab.add_argument("--lotus-repo", default=None, help="EnVision-Research/Lotus 仓库目录（默认 ~/.local/share/2eyes/ai/Lotus 或 $LOTUS_REPO）")
    p_lab.add_argument("--lotus-model", default=None, help="Lotus 权重（HF ID / 本地目录）")
    p_lab.add_argument("--mono-input", choices=["auto", "camera", "astra-color", "demo"], default="auto",
                       help="单目 AI 路线的 RGB 输入：auto（优先 Astra 彩色，否则 UVC 摄像头）/ camera（UVC 摄像头）/ astra-color（Astra 彩色画面）/ demo（演示合成画面）")
    p_lab.add_argument("--mono-camera", type=int, default=0, help="单目 AI 路线使用的 UVC 摄像头索引（默认 0）")
    p_lab.add_argument("--max-depth", type=float, default=8.0, help="最大深度量程，米（默认 8.0）")
    p_lab.add_argument("--record-dir", default="recordings", help="录像保存目录（默认 recordings）")
    p_lab.add_argument("--jpeg-quality", type=int, default=80, help="JPEG 质量 30~95（默认 80）")
    p_lab.add_argument("--verbose", action="store_true", help="打印 HTTP 访问日志")
    p_lab.set_defaults(func=_cmd_lab)

    return parser


def _add_source_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("数据源")
    g.add_argument("--source", choices=["camera", "demo", "astra", "mono"], default="camera",
                   help="输入源：camera 双 USB 摄像头（默认）/ demo 合成演示场景 / astra Orbbec Astra 原生深度（OpenNI2）/ mono 单摄像头 + AI 单目深度模型")
    g.add_argument("--left", type=int, default=0, help="左目摄像头索引（默认 0）")
    g.add_argument("--right", type=int, default=1, help="右目摄像头索引（默认 1）")
    g.add_argument("--calib", default=None,
                   help="标定文件；camera 未指定时自动查找 ./calibration.json，demo 未指定时使用内置合成标定")
    g.add_argument("--width", type=int, default=640, help="采集 / 演示宽度（默认 640）")
    g.add_argument("--height", type=int, default=480, help="采集 / 演示高度（默认 480）")
    g.add_argument("--fps", type=float, default=30.0, help="摄像头采集帧率（默认 30）")
    g.add_argument("--fourcc", default=None, help="摄像头像素格式，如 MJPG（高分辨率双摄常用）")
    g.add_argument("--backend", default=None, help="采集后端：auto/avfoundation/v4l2/dshow/any")
    g.add_argument("--demo-fps", type=float, default=24.0, help="演示场景帧率（默认 24）")
    g.add_argument("--demo-focal", type=float, default=DEMO_FOCAL_PX, help="演示场景焦距，像素（默认 520）")
    g.add_argument("--demo-baseline", type=float, default=DEMO_BASELINE_M, help="演示场景基线，米（默认 0.06）")
    g.add_argument("--openni-dist", default=None,
                   help="Astra 使用的 OpenNI2 运行时目录（默认读 $ASTRA_OPENNI2_DIST，否则 ~/.local/share/2eyes/astra/openni2）")
    g.add_argument("--astra-focal", type=float, default=DEFAULT_ASTRA_FOCAL_PX,
                   help="Astra 配准后相机的焦距，像素（默认 520；用于点云与斜向距离，需精确可自行覆盖）")
    # ---- AI 深度模型 ----
    g.add_argument("--mono-model", default="depthpro2-s",
                   help="--source mono 使用的单目模型：depthpro2-s/b/l/h（Apple Depth Pro 2）或 lotus（EnVision Lotus，需 --align-model）")
    g.add_argument("--align-model", default=DEFAULT_ALIGN_MODEL,
                   help="仿射模型（lotus）的度量锚点模型，默认 depthpro2-s；none 表示禁用（Lotus 将无法给出米制深度）")
    g.add_argument("--lotus-repo", default=None,
                   help="EnVision-Research/Lotus 官方仓库目录（git clone 后的路径；也可设环境变量 LOTUS_REPO）")
    g.add_argument("--lotus-model", default=None,
                   help="Lotus 权重（HF 仓库 ID 或本地目录），默认 jingheya/lotus-depth-d-v1-0")
    g.add_argument("--refine", choices=["none", "lingbot"], default="none",
                   help="深度增强模型：lingbot = LingBot-Depth 深度补全/细化（作用于 Astra / 双摄 / demo / mono 的米制深度）")
    g.add_argument("--lingbot-model", default=None,
                   help="LingBot-Depth 权重：HF 仓库 ID、本地 model.pt 或目录；默认 v0.5（2.0 权重公开后可指向其检查点）")
    g.add_argument("--lingbot-level", type=int, default=9,
                   help="LingBot-Depth 分辨率等级 3~9（越高越精细也越慢；默认 9；MPS 上建议 5 左右折中）")
    g.add_argument("--lotus-res", type=int, default=0,
                   help="Lotus 处理分辨率（像素；0=自动约 768；如 384 更快，细节略降）")


def _add_depth_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("深度参数")
    g.add_argument("--matcher", choices=["sgbm", "bm"], default="sgbm", help="立体匹配算法（默认 sgbm）")
    g.add_argument("--num-disparities", type=int, default=64, help="视差搜索范围，16 的倍数（默认 64）")
    g.add_argument("--block-size", type=int, default=9, help="匹配块大小，奇数（默认 9）")
    g.add_argument("--max-depth", type=float, default=5.0, help="最大测距距离，米（默认 5.0）")
    g.add_argument("--min-depth", type=float, default=0.05, help="点云最小深度，米（默认 0.05）")
    g.add_argument("--colormap", choices=list(COLORMAPS), default="turbo", help="深度伪彩色映射（默认 turbo）")
    g.add_argument("--wls", action="store_true", help="启用 WLS 滤波（需要 opencv-contrib-python）")
    g.add_argument("--no-depth", action="store_true", help="关闭深度计算，仅显示双目视频")


# --------------------------------------------------------------------------- #
# 公共辅助
# --------------------------------------------------------------------------- #
def _depth_config_from_args(args: argparse.Namespace) -> DepthConfig:
    cfg = DepthConfig(
        mode=args.matcher,
        num_disparities=int(args.num_disparities),
        block_size=int(args.block_size),
        max_depth_m=float(args.max_depth),
        min_depth_m=float(args.min_depth),
        use_wls=bool(args.wls),
    )
    cfg.validate()
    return cfg


def _build_source_and_calibration(args: argparse.Namespace) -> tuple[Any, Calibration | None]:
    if args.width <= 0 or args.height <= 0:
        raise TwoEyesError("width / height 必须为正数")
    if args.source == "mono":
        camera_cfg = CameraConfig(
            width=int(args.width), height=int(args.height), fps=float(args.fps),
            fourcc=args.fourcc, backend=args.backend,
        )
        model_name = str(args.mono_model).strip().lower()
        model_kwargs: dict[str, Any] = {}
        if model_name in ("lotus", "lotus-depth"):
            lotus_res = int(getattr(args, "lotus_res", 0) or 0)
            model_kwargs = {
                "lotus_repo": getattr(args, "lotus_repo", None),
                "model_id": getattr(args, "lotus_model", None),
                "processing_res": lotus_res if lotus_res > 0 else None,
            }
        source = MonocularSource(
            camera_index=int(args.left), camera_config=camera_cfg,
            model=model_name, model_kwargs=model_kwargs,
            align_model=getattr(args, "align_model", DEFAULT_ALIGN_MODEL),
            max_depth_m=float(args.max_depth),
        )
        return source, source.calibration
    if args.source == "astra":
        source = AstraSource(
            width=int(args.width), height=int(args.height), fps=float(args.fps),
            openni_dist=getattr(args, "openni_dist", None),
            focal_px=float(getattr(args, "astra_focal", DEFAULT_ASTRA_FOCAL_PX)),
        )
        if args.calib:
            return source, Calibration.load(args.calib)
        return source, source.calibration
    if args.source == "demo":
        try:
            scene = DemoScene(
                width=int(args.width), height=int(args.height),
                focal_px=float(args.demo_focal), baseline_m=float(args.demo_baseline),
            )
        except ValueError as exc:
            raise TwoEyesError(str(exc)) from exc
        source: Any = DemoSource(fps=float(args.demo_fps), scene=scene)
        if args.calib:
            return source, Calibration.load(args.calib)
        return source, scene.calibration

    camera_cfg = CameraConfig(
        width=int(args.width), height=int(args.height), fps=float(args.fps),
        fourcc=args.fourcc, backend=args.backend,
    )
    source = StereoCameraSource(int(args.left), int(args.right), camera_cfg)
    path = Path(args.calib) if args.calib else Path("calibration.json")
    if path.is_file():
        calib = Calibration.load(path)
        print(f"已加载标定文件：{path}")
        return source, calib
    if args.calib:
        raise CalibrationError(f"找不到标定文件：{args.calib}")
    if not args.no_depth:
        print(
            "提示：未找到 calibration.json，将以未标定模式运行（只显示双目画面，无法生成深度与测距）。\n"
            "      请先运行 `2eyes calibrate --live --left 0 --right 1` 完成标定。",
            file=sys.stderr,
        )
    return source, None


# --------------------------------------------------------------------------- #
# devices
# --------------------------------------------------------------------------- #
def _cmd_devices(args: argparse.Namespace) -> int:
    cameras = list_cameras(max_index=int(args.max_index), backend=args.backend)
    if args.json:
        print(json.dumps(cameras, ensure_ascii=False, indent=2))
        return 0
    if not cameras:
        print("未发现可用摄像头。请检查设备连接、系统相机权限，或试试 `2eyes serve --source demo`。")
        return 0
    print(f"{'索引':<6}{'分辨率':<14}{'帧率':<8}后端")
    for cam in cameras:
        print(f"{cam['index']:<8}{cam['width']}×{cam['height']:<10}{cam['fps']:<8.1f}{cam['backend']}")
    print("\n使用 `2eyes calibrate --live --left <索引A> --right <索引B>` 开始标定。")
    return 0


# --------------------------------------------------------------------------- #
# calibrate
# --------------------------------------------------------------------------- #
def _print_calibration_summary(calib: Calibration, stats: dict[str, Any], output: str | Path) -> None:
    total = stats.get("total", calib.views)
    used = stats.get("used", calib.views)
    w, h = calib.image_size
    print(f"\n标定完成，已保存：{output}")
    print(f"  使用图像对：{used}/{total}")
    print(f"  图像尺寸：  {w}×{h}")
    print(f"  左目 RMS：  {calib.rms_left:.3f} px      右目 RMS：{calib.rms_right:.3f} px")
    print(f"  双目 RMS：  {calib.rms_stereo:.3f} px      估计基线：{calib.baseline_m * 1000.0:.2f} mm")
    print(f"  校正焦距：  {calib.focal_px:.2f} px")
    if float(calib.T[0, 0]) > 0:
        print("  警告：基线方向 T[0] > 0，右目相机似乎位于左目左侧——请交换左右目后重新标定。")
    if calib.rms_stereo > 1.0:
        print("  提示：双目重投影误差偏大（>1.0 px），建议检查棋盘格是否平整、图像是否模糊后重新采集 15~25 对。")
    failed = stats.get("failed") or []
    if failed:
        print(f"  未检测到完整棋盘格的图像对序号（从 0 开始）：{failed[:20]}{' …' if len(failed) > 20 else ''}")


def _calibrate_live(args: argparse.Namespace, pattern: tuple[int, int]) -> tuple[Calibration | None, dict[str, Any]]:
    if int(args.samples) < 3:
        raise CalibrationError("--samples 至少为 3（建议 15~25）")
    camera_cfg = CameraConfig(
        width=int(args.width), height=int(args.height), fps=float(args.fps),
        fourcc=args.fourcc, backend=args.backend,
    )
    source = StereoCameraSource(int(args.left), int(args.right), camera_cfg)
    source.start()
    window = "2eyes calibrate | SPACE capture  ENTER finish  ESC cancel"
    corners_left: list[np.ndarray] = []
    corners_right: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        print(
            "实时标定已启动：把棋盘格完整地举在左右目共同视野内，按 空格 采集；\n"
            "多换几个角度/距离/倾斜方向（建议 15~25 对），按 Enter 完成并计算标定，Esc 取消。"
        )
        while True:
            frame = source.read(timeout=0.5)
            if frame is None:
                if source.error:
                    raise CaptureError(source.error)
                continue
            lc = detect_corners(frame.left, pattern)
            rc = detect_corners(frame.right, pattern)
            ok = lc is not None and rc is not None
            lvis, rvis = frame.left.copy(), frame.right.copy()
            if lc is not None:
                cv2.drawChessboardCorners(lvis, pattern, lc.reshape(-1, 1, 2), True)
            if rc is not None:
                cv2.drawChessboardCorners(rvis, pattern, rc.reshape(-1, 1, 2), True)
            comp = np.hstack([lvis, rvis])
            status = (
                f"captured {len(corners_left)}/{args.samples}  |  "
                + ("board OK - press SPACE to capture" if ok else "board NOT found in both views")
                + "  |  ENTER finish  ESC cancel"
            )
            color = (80, 255, 120) if ok else (0, 170, 255)
            cv2.putText(comp, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(comp, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
            cv2.imshow(window, comp)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                raise CalibrationError("已取消标定")
            if key in (13, 10):
                break
            if key == 32:
                if not ok or lc is None or rc is None:
                    print("当前帧没有在左右目同时检测到完整棋盘格，未采集。")
                    continue
                corners_left.append(lc)
                corners_right.append(rc)
                image_size = (int(frame.left.shape[1]), int(frame.left.shape[0]))
                print(f"已采集 {len(corners_left)}/{args.samples} 对")
                if len(corners_left) >= int(args.samples):
                    break
    except cv2.error as exc:
        raise CalibrationError(
            f"OpenCV 窗口不可用：{exc}。当前环境可能没有图形界面，请改用离线方式："
            "`2eyes calibrate --left-dir ... --right-dir ...`。"
        ) from exc
    finally:
        source.close()
        try:
            cv2.destroyWindow(window)
            cv2.waitKey(1)
        except cv2.error:
            pass

    if len(corners_left) < 3 or image_size is None:
        raise CalibrationError(f"只采集到 {len(corners_left)} 对有效图像，至少需要 3 对才能标定（建议 15~25 对）")
    calib = calibrate_from_corners(corners_left, corners_right, image_size, pattern, float(args.square))
    stats = {"total": len(corners_left), "used": len(corners_left), "failed": [], "mode": "live"}
    return calib, stats


def _cmd_calibrate(args: argparse.Namespace) -> int:
    pattern = parse_pattern(args.pattern)
    if float(args.square) <= 0:
        raise CalibrationError("--square 棋盘格方格边长（米）必须为正数")
    has_left, has_right = bool(args.left_dir), bool(args.right_dir)
    if has_left != has_right:
        raise CalibrationError("离线标定需要同时提供 --left-dir 与 --right-dir")
    if has_left and args.live:
        raise CalibrationError("--live 与 --left-dir/--right-dir 不能同时使用")

    if has_left:
        left_files, right_files = find_image_pairs(args.left_dir, args.right_dir)
        print(f"离线标定：{len(left_files)} 对图像，棋盘格 {pattern[0]}×{pattern[1]} 内角点，方格 {float(args.square) * 1000:g} mm")

        def progress(i: int, total: int, ok: bool) -> None:
            end = "\n" if i == total else "\r"
            print(f"  检测角点 {i}/{total}  {'✓' if ok else '✗'}", end=end, flush=True)

        calib, stats = calibrate_from_images(
            left_files, right_files, pattern_size=pattern, square_size_m=float(args.square), progress=progress,
        )
    else:
        calib, stats = _calibrate_live(args, pattern)

    if calib is None:
        return 1
    output = Path(args.output)
    calib.save(output)
    _print_calibration_summary(calib, stats, output)
    return 0


# --------------------------------------------------------------------------- #
# run / serve
# --------------------------------------------------------------------------- #
def _build_pipeline(args: argparse.Namespace) -> LivePipeline:
    source, calib = _build_source_and_calibration(args)
    depth_cfg = _depth_config_from_args(args)
    refiner = None
    if getattr(args, "refine", "none") == "lingbot":
        refiner = create_foundation_model(
            "lingbot",
            model_id=getattr(args, "lingbot_model", None),
            max_depth_m=float(args.max_depth),
            resolution_level=int(getattr(args, "lingbot_level", 9)),
        )
    return LivePipeline(
        source, calib, depth_cfg,
        depth_enabled=not bool(args.no_depth),
        colormap=str(args.colormap),
        max_depth_m=float(args.max_depth),
        refiner=refiner,
        # 预览/测距按采集帧率运行，增强在后台线程处理最新一帧（慢模型不再拖累画面帧率）
        refine_async=refiner is not None,
    )


def _cmd_run(args: argparse.Namespace) -> int:
    pipeline = _build_pipeline(args)
    try:
        run_viewer(
            pipeline,
            record_path=args.record,
            snapshot_dir=args.snapshot_dir,
            record_dir=args.record_dir,
        )
    finally:
        pipeline.close()
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    pipeline = _build_pipeline(args)
    server = None
    try:
        pipeline.start()
        try:
            server, _app = attach_pipeline_server(
                pipeline,
                host=str(args.host), port=int(args.port),
                record_dir=args.record_dir,
                jpeg_quality=int(args.jpeg_quality),
                verbose=bool(args.verbose),
            )
        except OSError as exc:
            raise TwoEyesError(f"无法监听 {args.host}:{args.port}：{exc}（可换一个 --port）") from exc
        host, port = server.server_address[0], server.server_address[1]
        print(f"2eyes Web 预览已启动：http://{host}:{port}/")
        print(f"  输入源：{getattr(pipeline.source, 'describe', lambda: pipeline.source_kind)()}")
        if pipeline.native_depth:
            label = "Astra 原生深度 · OpenNI2" if pipeline.source_kind == "astra" else f"单目 AI 深度 · {getattr(pipeline.source, 'model_label', 'model')}"
            state = f"已启用（{label}）" if pipeline.depth_enabled else "未启用（--no-depth）"
            print(f"  深度：{state}  内参焦距 {pipeline.calibration.focal_px:.1f} px")
            if pipeline.refiner is not None:
                print(f"  增强：LingBot-Depth（{getattr(pipeline.refiner, 'model_label', '')}）")
        elif pipeline.depth_engine is not None:
            print(f"  深度：已启用（{pipeline.depth_config.mode.upper()}，最大 {pipeline.max_depth_m:g} m）  基线 {pipeline.calibration.baseline_m * 1000:.1f} mm")
        else:
            print("  深度：未启用（未标定或使用了 --no-depth），Web 界面仅显示双目画面")
        print("  按 Ctrl+C 停止服务")
        try:
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            print("\n正在停止…")
        return 0
    finally:
        if server is not None:
            server.server_close()
        pipeline.close()


# --------------------------------------------------------------------------- #
# depth（离线）
# --------------------------------------------------------------------------- #
def _cmd_depth(args: argparse.Namespace) -> int:
    calib = Calibration.load(args.calib)
    left = cv2.imread(str(args.left))
    right = cv2.imread(str(args.right))
    if left is None:
        raise TwoEyesError(f"无法读取左目图像：{args.left}")
    if right is None:
        raise TwoEyesError(f"无法读取右目图像：{args.right}")
    rectifier = StereoRectifier(calib)
    left_r, right_r = rectifier.rectify(left, right)
    depth_cfg = DepthConfig(
        mode=args.matcher, num_disparities=int(args.num_disparities), block_size=int(args.block_size),
        max_depth_m=float(args.max_depth), min_depth_m=float(args.min_depth), use_wls=bool(args.wls),
    )
    engine = StereoDepth(calib, depth_cfg)
    result = engine.compute(left_r, right_r)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    depth_png = out_dir / "depth.png"
    vis = colorize_depth(result.depth, result.valid, float(args.max_depth), str(args.colormap))
    cv2.imwrite(str(depth_png), vis)
    ply_path = Path(args.ply) if args.ply else out_dir / "pointcloud.ply"
    cloud = depth_to_pointcloud(
        result, left_r, calib,
        max_depth_m=float(args.max_depth), min_depth_m=float(args.min_depth),
        stride=max(1, int(args.stride)), voxel_size_m=float(args.voxel) if float(args.voxel) > 0 else None,
    )
    cloud.write_ply(ply_path, binary=bool(args.binary_ply))

    stats = result.stats()
    median = stats["depth_median_m"]
    print(f"深度图：{depth_png}  （有效像素 {stats['valid_ratio'] * 100:.1f}%"
          + (f"，中值深度 {median:.3f} m" if median is not None else "") + f"，耗时 {result.elapsed_ms:.1f} ms）")
    print(f"点云：  {ply_path}  （{len(cloud)} 个点，RGB）")
    if args.measure:
        try:
            u_s, v_s = str(args.measure).split(",")
            u, v = float(u_s), float(v_s)
        except ValueError as exc:
            raise TwoEyesError("--measure 格式应为 U,V，例如 320,240") from exc
        measurement = measure_pixel(result, calib, u, v, max_depth_m=float(args.max_depth))
        print("测距：  " + json.dumps(measurement.to_dict(), ensure_ascii=False))
    return 0


# --------------------------------------------------------------------------- #
# bench（AI 深度模型评测）
# --------------------------------------------------------------------------- #
def _cmd_bench(args: argparse.Namespace) -> int:
    from .benchmark import capture_eval_dataset, format_benchmark_table, load_eval_dataset, run_benchmark

    data_dir = Path(args.data) if args.data else None
    if int(args.capture) > 0:
        if data_dir is None:
            raise TwoEyesError("--capture 需要同时用 --data 指定参考数据目录")
        print(f"从 Astra 采集 {args.capture} 帧参考数据（RGB + 原始深度）→ {data_dir}")
        saved, elapsed = capture_eval_dataset(data_dir, frames=int(args.capture))
        print(f"已保存 {saved} 帧（{elapsed:.1f}s）。注意：参考数据含彩色画面，请勿提交到公开仓库。")
    if data_dir is None:
        raise TwoEyesError("请用 --data 指定评测目录（*_color.png + *_depth.npy），或用 --capture N --data DIR 现场采集")
    frames = load_eval_dataset(data_dir, max_frames=args.max_frames)
    models = [m.strip() for m in str(args.models).split(",") if m.strip()]
    print(f"评测 {len(frames)} 帧 · 后端：{', '.join(models)} · 有效深度范围 {args.min_depth}–{args.max_depth} m（参考=传感器原始深度）")
    results = run_benchmark(
        frames, models,
        anchor=args.anchor,
        lingbot_model=args.lingbot_model,
        lotus_repo=args.lotus_repo,
        lotus_model=args.lotus_model,
        min_depth_m=float(args.min_depth),
        max_depth_m=float(args.max_depth),
        focal_px=float(args.focal),
        warmup=not bool(args.no_warmup),
    )
    print(format_benchmark_table(results))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"frames": [f.name for f in frames], "models": models, "results": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"JSON 结果已写入：{out}")
    return 0


# --------------------------------------------------------------------------- #
# lab（路线测试台）
# --------------------------------------------------------------------------- #
def _cmd_lab(args: argparse.Namespace) -> int:
    from .lab import LabConfig, RouteLab
    from .server import TwoEyesHTTPServer, WebApp

    cfg = LabConfig(
        left=int(args.left), right=int(args.right), width=int(args.width), height=int(args.height),
        fps=float(args.fps), fourcc=args.fourcc, calib=args.calib, openni_dist=args.openni_dist,
        lingbot_model=args.lingbot_model, lingbot_level=int(args.lingbot_level),
        lotus_repo=args.lotus_repo, lotus_model=args.lotus_model,
        mono_input=str(args.mono_input), mono_camera=int(args.mono_camera),
        max_depth_m=float(args.max_depth), record_dir=str(args.record_dir), jpeg_quality=int(args.jpeg_quality),
    )
    try:
        lab = RouteLab(cfg)
    except TwoEyesError as exc:
        raise TwoEyesError(f"初始化测试台失败：{exc}") from exc
    app = WebApp(lab, record_dir=args.record_dir, jpeg_quality=int(args.jpeg_quality))
    app.lab = lab
    server = None
    try:
        try:
            server = TwoEyesHTTPServer((str(args.host), int(args.port)), app, verbose=bool(args.verbose))
        except OSError as exc:
            raise TwoEyesError(f"无法监听 {args.host}:{args.port}：{exc}（可换一个 --port）") from exc
        host, port = server.server_address[0], server.server_address[1]
        print(f"2eyes 路线测试台已启动：http://{host}:{port}/lab")
        print(f"  单目 RGB 输入：{lab.public_config()['mono_input']}    量程：{cfg.max_depth_m:g} m")
        for r in lab.routes():
            mark = "✓" if r["available"] else "✗"
            extra = "" if r["available"] else f"  — {r['reason']}"
            print(f"  {mark} {r['id']:<22} {r['name']}{extra}")
        print("  在页面左侧选择路线开始测试（同一时刻只运行一条路线）；按 Ctrl+C 停止")
        try:
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            print("\n正在停止…")
        return 0
    finally:
        if server is not None:
            server.server_close()
        lab.close()


# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except TwoEyesError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断")
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
