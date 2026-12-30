"""立体校正：用标定参数对左右目图像做去畸变与行对齐（重映射）。"""

from __future__ import annotations

import cv2
import numpy as np

from .calibration import Calibration
from .errors import CalibrationError


class StereoRectifier:
    """把左右目原始图像重映射到同一校正平面，使同名点位于同一行。

    校正后的图像尺寸等于标定时的 ``image_size``；若输入尺寸不同会自动缩放到标定尺寸。
    """

    def __init__(self, calibration: Calibration) -> None:
        calibration.validate()
        self.calibration = calibration
        self._map1x, self._map1y, self._map2x, self._map2y = calibration.rectify_maps()

    @property
    def size(self) -> tuple[int, int]:
        """校正后图像的 ``(width, height)``。"""
        return int(self.calibration.image_size[0]), int(self.calibration.image_size[1])

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise CalibrationError("输入图像为空，无法校正")
        w, h = self.size
        if image.shape[1] != w or image.shape[0] != h:
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        return image

    def rectify_left(self, left: np.ndarray) -> np.ndarray:
        left = self._prepare(left)
        return cv2.remap(
            left, self._map1x, self._map1y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

    def rectify_right(self, right: np.ndarray) -> np.ndarray:
        right = self._prepare(right)
        return cv2.remap(
            right, self._map2x, self._map2y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

    def rectify(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """同时校正左右目图像。"""
        return self.rectify_left(left), self.rectify_right(right)
