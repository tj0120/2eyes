"""2eyes 异常类型。"""

from __future__ import annotations


class TwoEyesError(Exception):
    """2eyes 所有可预期错误的基类。"""


class CaptureError(TwoEyesError):
    """摄像头打开失败或采集过程中断。"""


class CalibrationError(TwoEyesError):
    """标定流程或标定参数文件无效。"""


class DepthError(TwoEyesError):
    """深度计算相关错误（例如请求了不可用的 WLS 滤波）。"""
