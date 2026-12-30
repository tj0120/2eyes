"""2eyes — 开源双目摄像头立体视觉工具包。

模块一览::

    twoeyes.calibration  棋盘格标定、立体校正、标定参数持久化
    twoeyes.capture      双 USB 摄像头同步采集（或合成演示源）
    twoeyes.rectify      立体校正（重映射）
    twoeyes.depth        视差 / 深度估计（SGBM、BM，可选 WLS）
    twoeyes.cloud        点云重建与 PLY 导出
    twoeyes.measure      像素级测距
    twoeyes.pipeline     采集 → 校正 → 深度 → 测距 的后台处理管线
    twoeyes.demo         合成双目场景（无硬件演示 / 测试）
    twoeyes.astra        Orbbec Astra 原生深度源（可选，OpenNI2，结构光深度相机）
    twoeyes.foundation   AI 深度模型：Depth Pro 2 单目度量深度、LingBot-Depth 深度增强、Lotus 仿射深度
    twoeyes.benchmark    AI 深度模型评测（精度 / 覆盖率 / 延迟）与参考数据采集
    twoeyes.lab          路线测试台：同一 Web 界面逐一切换测试各深度路线与技术组合
    twoeyes.viewer       OpenCV 实时窗口
    twoeyes.server       Web 实时预览服务（MJPEG + JSON API）
    twoeyes.cli          命令行入口 ``2eyes``
"""

__version__ = "0.5.0"

__all__ = ["__version__"]
