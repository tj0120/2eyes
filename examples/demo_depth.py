"""无需硬件的完整 Python API 示例。

流程：合成双目图像 → 校正 → SGBM 深度 → 像素测距 → 点云 → 写出 PNG 与 PLY。

运行::

    python examples/demo_depth.py            # 输出到 out/
    python examples/demo_depth.py my_dir     # 输出到 my_dir/
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

from twoeyes.cloud import depth_to_pointcloud
from twoeyes.demo import DemoScene
from twoeyes.depth import DepthConfig, StereoDepth, colorize_depth
from twoeyes.measure import measure_pixel
from twoeyes.rectify import StereoRectifier


def main(out_dir: str = "out") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. 合成一对已经行对齐的双目图像（真实相机时用 StereoCameraSource 采集）
    scene = DemoScene()
    calib = scene.calibration
    t = 0.4
    left, right = scene.render(t)

    # 2. 立体校正（对合成数据是恒等变换；真实相机由标定参数决定）
    rectifier = StereoRectifier(calib)
    left_rect, right_rect = rectifier.rectify(left, right)

    # 3. 立体匹配 → 视差 → 深度（米）
    depth_cfg = DepthConfig(num_disparities=64, block_size=9, max_depth_m=5.0)
    engine = StereoDepth(calib, depth_cfg)
    result = engine.compute(left_rect, right_rect)

    depth_vis = colorize_depth(result.depth, result.valid, depth_cfg.max_depth_m, "turbo")
    depth_png = out / "demo_depth.png"
    cv2.imwrite(str(depth_png), depth_vis)

    # 4. 像素测距：球体中心（真实深度 0.60 m）
    cx, cy = scene.ball_center(t)
    measurement = measure_pixel(result, calib, cx, cy, max_depth_m=depth_cfg.max_depth_m)
    print(f"有效像素比例：{result.valid_ratio:.1%}，耗时 {result.elapsed_ms:.1f} ms")
    print(
        f"球心像素 ({cx}, {cy})：距离 {measurement.distance_m:.3f} m，"
        f"深度 {measurement.depth_m:.3f} m，视差 {measurement.disparity_px:.2f} px"
        f"（真值：{scene.ground_truth_depth()['ball_m']:.2f} m）"
    )

    # 5. 点云导出（PLY，可在 MeshLab / CloudCompare / Open3D 中打开）
    cloud = depth_to_pointcloud(
        result, left_rect, calib,
        max_depth_m=depth_cfg.max_depth_m, min_depth_m=depth_cfg.min_depth_m,
        stride=2,
    )
    ply_path = cloud.write_ply(out / "demo_pointcloud.ply")
    print(f"点云：{len(cloud)} 个点 → {ply_path}")
    print(f"深度图：{depth_png}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out")
