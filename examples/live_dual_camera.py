"""真实双 USB 摄像头实时预览示例（OpenCV 窗口，点击左目画面测距）。

先完成标定生成 calibration.json，再运行::

    python examples/live_dual_camera.py --left 0 --right 1 --calib calibration.json
    python examples/live_dual_camera.py --left 0 --right 1 --fourcc MJPG --width 640 --height 480

快捷键：q/Esc 退出，c 切换深度配色，d 显示/隐藏深度面板，s 截图，r 开始/停止录像，鼠标左键测距。
"""

from __future__ import annotations

import argparse

from twoeyes.calibration import Calibration
from twoeyes.capture import CameraConfig, StereoCameraSource
from twoeyes.depth import DepthConfig
from twoeyes.pipeline import LivePipeline
from twoeyes.viewer import run_viewer


def main() -> None:
    parser = argparse.ArgumentParser(description="2eyes 双摄实时预览示例")
    parser.add_argument("--left", type=int, default=0, help="左目摄像头索引")
    parser.add_argument("--right", type=int, default=1, help="右目摄像头索引")
    parser.add_argument("--calib", default="calibration.json", help="标定文件路径")
    parser.add_argument("--width", type=int, default=640, help="采集宽度")
    parser.add_argument("--height", type=int, default=480, help="采集高度")
    parser.add_argument("--fps", type=float, default=30.0, help="采集帧率")
    parser.add_argument("--fourcc", default=None, help="像素格式，USB 带宽不足时可用 MJPG")
    parser.add_argument("--max-depth", type=float, default=5.0, help="最大测距距离（米）")
    args = parser.parse_args()

    calib = Calibration.load(args.calib)
    camera_cfg = CameraConfig(
        width=args.width, height=args.height, fps=args.fps, fourcc=args.fourcc,
    )
    source = StereoCameraSource(args.left, args.right, camera_cfg)
    depth_cfg = DepthConfig(max_depth_m=args.max_depth)
    pipeline = LivePipeline(source, calib, depth_cfg, colormap="turbo", max_depth_m=args.max_depth)
    try:
        run_viewer(pipeline)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
