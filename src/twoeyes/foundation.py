"""AI 深度基础模型后端（可选依赖，全部惰性导入）。

三个模型族：

- **Apple Depth Pro 2**（``depthpro2``）：单目**度量**深度，输入一帧 RGB 即输出米制深度与焦距；
  支持 S/B/L/H 四个尺寸（S ≈ 97 MB 权重 + 94 MB 焦距估计器），Apple Silicon MPS 可用。
  权重许可：Apple ML Research Model License（**仅科研/非商业用途**）。
- **LingBot-Depth**（``lingbot``）：Robbyant（蚂蚁灵波）的 **深度补全 / 增强**模型，输入 RGB +
  原始深度（含空洞）与相机内参，输出完整、边缘更干净的度量深度；公共可用的最新权重是 v0.5
  （Apache-2.0）。LingBot-Depth 2.0 的权重截至本版本尚未公开发布，可用 ``model_id`` 指向
  未来的检查点（HF 仓库 ID 或本地 ``model.pt``）。
- **Lotus**（``lotus``）：EnVision-Research 的扩散式单目深度模型（**非 Apple 项目**），输出
  仿射不变的相对深度，需要度量锚点（如 Depth Pro 2）做尺度对齐后才能得到米制深度。

本模块顶层只依赖 numpy / OpenCV；``torch``、``depth_pro_2``、``mdm``、``diffusers`` 等都在
:meth:`load` 时惰性导入，缺失时给出可操作的中文报错。
"""

from __future__ import annotations

import importlib.machinery
import os
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Apple Silicon 上个别算子（如双线性抗锯齿上采样）MPS 尚未实现，允许 PyTorch 自动回退 CPU
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from .calibration import Calibration
from .capture import CameraConfig, CameraSource, NativeDepthFrame
from .errors import CaptureError, TwoEyesError

#: LingBot-Depth 当前公开的最新通用权重（v0.5）；2.0 权重发布后可改为对应 HF 仓库或本地 model.pt
LINGBOT_DEFAULT_MODEL = "robbyant/lingbot-depth-pretrain-vitl-14-v0.5"
#: LingBot-Depth 针对稀疏深度补全微调的版本（可选）
LINGBOT_DC_MODEL = "robbyant/lingbot-depth-postrain-dc-vitl14"
#: Apple Depth Pro 2 的四个尺寸预设
DEPTHPRO2_PRESETS = ("depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h")
#: Lotus 回归模式（单步）权重
LOTUS_DEFAULT_MODEL = "jingheya/lotus-depth-d-v1-0"
#: Lotus 输出在官方示例中的语义：数值越大越近（视差型）；若更换权重请核对后再改
LOTUS_OUTPUT_IS_DISPARITY = True
#: 仿射模型（Lotus）的默认度量锚点
DEFAULT_ALIGN_MODEL = "depthpro2-s"


@dataclass
class FoundationPrediction:
    """单个基础模型的输出：深度数组 + 可选焦距估计。"""

    depth: np.ndarray              # float32 (H, W)；metric/refine 为米，affine 为相对值
    focal_px: float | None = None  # 模型估计/使用的焦距（像素）
    is_disparity: bool = False     # 仅仿射模型：True 表示相对数值越大越近


# --------------------------------------------------------------------------- #
# 设备与依赖
# --------------------------------------------------------------------------- #
def resolve_device(device: str | None = None) -> str:
    """解析计算设备：``None``/``auto`` → CUDA > MPS > CPU。"""
    import torch  # noqa: F401 - 缺少 torch 时抛出 ImportError，由调用方包装

    if device in (None, "", "auto"):
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    return str(device)


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - 取决于可选依赖
        raise TwoEyesError(
            "AI 深度模型需要 PyTorch：pip install torch torchvision（Apple Silicon 自动使用 MPS）。"
        ) from exc
    return torch


def _resize_to(depth: np.ndarray, width: int, height: int) -> np.ndarray:
    if depth.shape[1] != width or depth.shape[0] != height:
        depth = cv2.resize(depth, (int(width), int(height)), interpolation=cv2.INTER_LINEAR)
    return depth


# --------------------------------------------------------------------------- #
# 仿射深度 → 度量深度对齐
# --------------------------------------------------------------------------- #
def align_affine_to_metric(
    pred: np.ndarray,
    ref_depth_m: np.ndarray,
    *,
    is_disparity: bool = True,
    mask: np.ndarray | None = None,
    max_samples: int = 30000,
    min_samples: int = 200,
    robust: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """把仿射不变的相对深度对齐到已有度量深度（最小二乘拟合 ``a·s + b ≈ 1/Z_ref``）。

    Args:
        pred: 仿射模型输出。仿射不变的深度模型给出的数值与视差（1/Z）成线性关系，
            但平移与正负尺度未知：在最小二乘中会自动求出 ``a``（可为负）与 ``b``。
        ref_depth_m: 度量参考深度（米，>0 有效）
        is_disparity: ``True`` 表示直接以 pred 作为线性信号拟合 ``1/Z ≈ a·pred + b``
            （Lotus 属于这一类，拟合出的 a 可能为负）；``False`` 表示先取 ``1/pred`` 再拟合
            （适合数值与深度 Z 本身成仿射关系的情形）。
        mask: 可选的有效区域掩码（在参考深度有效的基础上再取交集）
        robust: 为 True 时用 RANSAC（深度相对残差 10% 内点为内点）+ 内点最小二乘精修，
            抑制离群像素（强反光、玻璃、天空、运动边缘等），对中位/平均误差通常更稳。

    Returns:
        ``(metric_depth_m, info)``；无法拟合抛 :class:`TwoEyesError`。
    """
    pred = np.asarray(pred, dtype=np.float32)
    ref = np.asarray(ref_depth_m, dtype=np.float32)
    if pred.shape != ref.shape:
        raise TwoEyesError("深度对齐失败：相对深度与参考深度的尺寸不一致")
    if is_disparity:
        signal = pred.astype(np.float64)
        valid = np.isfinite(signal) & np.isfinite(ref) & (ref > 1e-3)
    else:
        signal = np.zeros_like(pred, dtype=np.float64)
        good = np.isfinite(pred) & (pred > 1e-6)
        signal[good] = 1.0 / pred[good].astype(np.float64)
        valid = good & np.isfinite(ref) & (ref > 1e-3)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)

    flat_idx = np.flatnonzero(valid.ravel())
    if flat_idx.size < int(min_samples):
        raise TwoEyesError(f"深度对齐失败：有效参考像素不足（{flat_idx.size} < {min_samples}）")
    if flat_idx.size > int(max_samples):
        step = max(1, flat_idx.size // int(max_samples))
        flat_idx = flat_idx[::step]
    x = signal.ravel()[flat_idx]
    y = (1.0 / ref.ravel()[flat_idx]).astype(np.float64)
    if float(np.std(x)) < 1e-9:
        raise TwoEyesError("深度对齐失败：相对深度缺乏变化，无法拟合尺度")
    design = np.stack([x, np.ones_like(x)], axis=1)
    try:
        (a, b), *_ = np.linalg.lstsq(design, y, rcond=None)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - 极端数值
        raise TwoEyesError(f"深度对齐失败：{exc}") from exc
    a, b = float(a), float(b)
    iterations = 0
    inlier_count = int(x.size)
    if robust and x.size > 8:
        # RANSAC：两两采样拟合直线，按“深度相对残差”阈值 10% 统计内点，再在内点上最小二乘精修。
        # 能同时抵抗目标值离群（参考深度错误）与高杠杆离群（预测值异常）两类污染。
        rng = np.random.default_rng(0)
        rel_target = np.maximum(np.abs(y), 1e-9)
        best_inliers: np.ndarray | None = None
        best_count = -1
        for iterations in range(1, 257):
            i, j = int(rng.integers(0, x.size)), int(rng.integers(0, x.size))
            if i == j:
                continue
            dx = x[i] - x[j]
            if abs(dx) < 1e-12:
                continue
            a_try = (y[i] - y[j]) / dx
            b_try = y[i] - a_try * x[i]
            if not (np.isfinite(a_try) and np.isfinite(b_try)):
                continue
            resid = np.abs(a_try * x + b_try - y) / rel_target
            inliers = resid < 0.1
            count = int(inliers.sum())
            if count > best_count:
                best_count = count
                best_inliers = inliers
        if best_inliers is not None and best_count >= max(4, int(0.2 * x.size)):
            try:
                coef, *_ = np.linalg.lstsq(design[best_inliers], y[best_inliers], rcond=None)
                a_new, b_new = float(coef[0]), float(coef[1])
                if np.isfinite(a_new) and np.isfinite(b_new):
                    a, b = a_new, b_new
                    # 二次精修：用精修后的模型重新选内点并再拟合一次
                    resid2 = np.abs(a * x + b - y) / rel_target
                    inliers2 = resid2 < 0.1
                    if int(inliers2.sum()) >= max(4, best_count // 2):
                        coef2, *_ = np.linalg.lstsq(design[inliers2], y[inliers2], rcond=None)
                        a, b = float(coef2[0]), float(coef2[1])
                        inlier_count = int(inliers2.sum())
                    else:
                        inlier_count = best_count
            except np.linalg.LinAlgError:  # pragma: no cover - 极端数值
                iterations = 0
                inlier_count = int(x.size)
    if not (np.isfinite(a) and np.isfinite(b)) or abs(a) < 1e-12:
        raise TwoEyesError("深度对齐失败：无法拟合有效的尺度参数")
    disp = a * signal + b
    depth = np.zeros_like(pred, dtype=np.float32)
    ok = np.isfinite(disp) & (disp > 1e-6)
    depth[ok] = (1.0 / disp[ok]).astype(np.float32)
    return depth, {
        "a": a, "b": b, "samples": int(flat_idx.size),
        "inliers": int(inlier_count), "iterations": int(iterations), "robust": bool(robust),
    }


# --------------------------------------------------------------------------- #
# LingBot-Depth：深度补全 / 增强
# --------------------------------------------------------------------------- #
class LingBotRefiner:
    """LingBot-Depth 深度补全 / 增强（Apache-2.0）。

    依赖：克隆 https://github.com/Robbyant/lingbot-depth 后
    ``pip install --no-deps -e /path/to/lingbot-depth``，并已安装 torch、huggingface_hub。
    """

    name = "lingbot"
    kind = "refine"

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        resolution_level: int = 9,
        max_depth_m: float = 8.0,
        use_fp16: bool = True,
    ) -> None:
        self.model_id = str(model_id or LINGBOT_DEFAULT_MODEL)
        self.model_label = Path(self.model_id).name or self.model_id
        self.device_arg = device
        self.resolution_level = int(resolution_level)
        self.max_depth_m = float(max_depth_m)
        self.use_fp16 = bool(use_fp16)
        self._model: Any = None
        self._device: str | None = None
        self._loaded = False

    def load(self) -> "LingBotRefiner":
        if self._loaded:
            return self
        try:
            from mdm.model.v2 import MDMModel  # type: ignore
        except ImportError as exc:
            raise TwoEyesError(
                "LingBot-Depth 需要 mdm 包：请克隆 https://github.com/Robbyant/lingbot-depth 后执行 "
                "`pip install --no-deps -e /path/to/lingbot-depth`，并确保已安装 torch 与 huggingface_hub。"
            ) from exc
        torch = _require_torch()
        path = self.model_id
        if Path(path).expanduser().is_dir():
            path = str(Path(path).expanduser() / "model.pt")
        try:
            model = MDMModel.from_pretrained(path)
        except Exception as exc:
            raise TwoEyesError(
                f"加载 LingBot-Depth 权重失败（{self.model_id}）：{exc}。"
                "可用 --lingbot-model 指向本地 model.pt / 目录或 HuggingFace 仓库；"
                "若环境设置了 HF_HUB_OFFLINE 请先取消（unset HF_HUB_OFFLINE）后重试。"
            ) from exc
        device = resolve_device(self.device_arg)
        self._model = model.eval().to(device)
        self._device = device
        try:
            self._model.enable_pytorch_native_sdpa()
        except Exception:  # pragma: no cover - 取决于 mdm 版本
            pass
        self._loaded = True
        return self

    def refine(self, color_bgr: np.ndarray, depth_m: np.ndarray, calibration: Calibration) -> np.ndarray:
        """输入 RGB 彩色图 + 原始米制深度（0=空洞）与内参，返回补全后的米制深度。"""
        if not self._loaded:
            self.load()
        torch = _require_torch()
        depth_m = np.asarray(depth_m, dtype=np.float32)
        h, w = depth_m.shape[:2]
        color_bgr = np.asarray(color_bgr)
        if color_bgr.ndim == 2:
            color_bgr = cv2.cvtColor(color_bgr, cv2.COLOR_GRAY2BGR)
        if color_bgr.shape[0] != h or color_bgr.shape[1] != w:
            color_bgr = cv2.resize(color_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        depth_in = np.where(np.isfinite(depth_m) & (depth_m > 0.0), depth_m, 0.0).astype(np.float32)
        image_t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).to(self._device)
        depth_t = torch.from_numpy(depth_in).unsqueeze(0).to(self._device)
        fx = float(calibration.P1[0, 0])
        fy = float(calibration.P1[1, 1]) or fx
        cx = float(calibration.P1[0, 2])
        cy = float(calibration.P1[1, 2])
        intrinsics = np.array([[fx / w, 0.0, cx / w], [0.0, fy / h, cy / h], [0.0, 0.0, 1.0]], np.float32)
        intrinsics_t = torch.from_numpy(intrinsics).unsqueeze(0).to(self._device)
        try:
            with torch.no_grad():
                out = self._model.infer(
                    image_t,
                    depth_in=depth_t,
                    intrinsics=intrinsics_t,
                    resolution_level=self.resolution_level,
                    use_fp16=self.use_fp16,
                    # 关闭 “嵌套张量 + xFormers” 注意力路径：等价数学，且在 MPS/CPU 上可用（xFormers 仅 CUDA）
                    enable_depth_mask=False,
                )
        except Exception as exc:
            raise TwoEyesError(f"LingBot-Depth 推理失败：{exc}") from exc
        if self._device == "mps":
            try:
                torch.mps.synchronize()
            except Exception:  # pragma: no cover
                pass
        result = out.get("depth") if isinstance(out, dict) else out
        if result is None:
            raise TwoEyesError("LingBot-Depth 未返回深度")
        if hasattr(result, "detach"):
            result = result.detach().float().cpu().numpy()
        refined = np.asarray(result, dtype=np.float32)
        while refined.ndim > 2:
            refined = refined[0]
        refined = _resize_to(refined, w, h)
        valid = np.isfinite(refined) & (refined > 0.02) & (refined < self.max_depth_m)
        return np.where(valid, refined, 0.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# Apple Depth Pro 2：单目度量深度
# --------------------------------------------------------------------------- #
_DEPTHPRO2_ALIASES = {
    "s": "depthpro2-s", "b": "depthpro2-b", "l": "depthpro2-l", "h": "depthpro2-h",
    "depthpro2": "depthpro2-s", "depth-pro2": "depthpro2-s", "depth-pro-2": "depthpro2-s",
    "depthpro": "depthpro2-s", "depth-pro": "depthpro2-s",
    "depthpro2-h+": "depthpro2-h",
}


class DepthPro2Estimator:
    """Apple Depth Pro 2 单目度量深度（``apple-aiml-research/ml-depth-pro-2``）。

    依赖：``pip install "git+https://github.com/apple-aiml-research/ml-depth-pro-2"``。
    首次加载按预设自动下载权重（S 约 97 MB + 焦距估计器 94 MB；H 约 3.5 GB）。
    权重许可为 Apple ML Research Model License（仅科研/非商业用途）。
    """

    name = "depthpro2"
    kind = "metric"

    def __init__(
        self,
        preset: str = "depthpro2-s",
        device: str | None = None,
        precision: str | None = None,
        max_depth_m: float = 100.0,
    ) -> None:
        key = str(preset).strip().lower()
        self.preset = _DEPTHPRO2_ALIASES.get(key, key)
        if self.preset not in DEPTHPRO2_PRESETS:
            raise TwoEyesError(f"未知的 Depth Pro 2 预设：{preset!r}（可选：{', '.join(DEPTHPRO2_PRESETS)}）")
        self.model_label = self.preset
        self.device_arg = device
        self.precision_name = precision
        self.max_depth_m = float(max_depth_m)
        self._model: Any = None
        self._transform: Any = None
        self._loaded = False

    def load(self) -> "DepthPro2Estimator":
        if self._loaded:
            return self
        try:
            from depth_pro_2 import create_model_and_transforms  # type: ignore
        except ImportError as exc:
            raise TwoEyesError(
                "Apple Depth Pro 2 需要 depth_pro_2 包："
                'pip install "git+https://github.com/apple-aiml-research/ml-depth-pro-2"'
            ) from exc
        torch = _require_torch()
        precision = None
        if self.precision_name:
            precision = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
                         "fp16": torch.float16, "float16": torch.float16,
                         "fp32": torch.float32, "float32": torch.float32}.get(str(self.precision_name).lower())
            if precision is None:
                raise TwoEyesError(f"未知的 precision：{self.precision_name!r}（可选 bf16 / fp16 / fp32）")
        try:
            kwargs: dict[str, Any] = {"precision": precision}
            if self.device_arg not in (None, "", "auto"):
                kwargs["device"] = resolve_device(self.device_arg)
            model, transform = create_model_and_transforms(self.preset, **kwargs)
        except Exception as exc:
            raise TwoEyesError(
                f"加载 Depth Pro 2（{self.preset}）失败：{exc}。首次运行会下载权重（S ≈ 190 MB 含焦距估计器），"
                "请检查网络连接；若环境设置了 HF_HUB_OFFLINE 请先取消。"
            ) from exc
        self._model, self._transform = model, transform
        self._loaded = True
        return self

    def predict(self, color_bgr: np.ndarray, focal_px: float | None = None) -> FoundationPrediction:
        if not self._loaded:
            self.load()
        torch = _require_torch()
        rgb = cv2.cvtColor(np.asarray(color_bgr), cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        x = self._transform(rgb)
        try:
            with torch.no_grad():
                out = self._model.infer(x, f_px=focal_px)
        except Exception as exc:
            raise TwoEyesError(f"Depth Pro 2 推理失败：{exc}") from exc
        depth_t = out.get("depth") if isinstance(out, dict) else None
        if depth_t is None:
            raise TwoEyesError("Depth Pro 2 未输出深度（焦距未知且焦距估计器未启用）")
        focal = out.get("focallength_px")
        focal_val = None
        if focal is not None:
            if hasattr(focal, "detach"):
                focal_val = float(focal.detach().float().cpu())
            else:
                focal_val = float(focal)
        depth = depth_t.detach().float().cpu().numpy() if hasattr(depth_t, "detach") else np.asarray(depth_t, np.float32)
        depth = np.asarray(depth, dtype=np.float32)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        valid = np.isfinite(depth) & (depth > 0.0) & (depth < self.max_depth_m)
        depth = np.where(valid, depth, 0.0).astype(np.float32)
        if self.device_arg == "mps" or (self.device_arg in (None, "", "auto") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            try:
                torch.mps.synchronize()
            except Exception:  # pragma: no cover
                pass
        return FoundationPrediction(depth=depth, focal_px=focal_val)


# --------------------------------------------------------------------------- #
# Lotus：扩散式仿射深度（非 Apple 项目）
# --------------------------------------------------------------------------- #
class LotusEstimator:
    """EnVision-Research Lotus 单目深度（扩散模型，回归模式单步推理）。

    Lotus 官方仓库没有打包成 pip 包：需先
    ``git clone https://github.com/EnVision-Research/Lotus.git``，再通过 ``lotus_repo`` 参数
    （或环境变量 ``LOTUS_REPO`` / CLI ``--lotus-repo``）指向该目录。
    依赖：torch、torchvision、diffusers、transformers、accelerate、safetensors。
    权重 ``jingheya/lotus-depth-d-v1-0`` 约 5 GB。输出为**仿射不变**深度（与视差 1/Z 成线性关系，
    尺度与平移未知；实测在室内场景数值随距离增大，但拟合出的斜率可为负），需要度量锚点
    （默认 Depth Pro 2-S）按 ``1/Z ≈ a·pred + b`` 对齐后才能用于测距。
    """

    name = "lotus"
    kind = "affine"

    def __init__(
        self,
        model_id: str | None = None,
        lotus_repo: str | os.PathLike[str] | None = None,
        device: str | None = None,
        timestep: int = 999,
        processing_res: int | None = None,
        is_disparity: bool = LOTUS_OUTPUT_IS_DISPARITY,
    ) -> None:
        self.model_id = str(model_id or LOTUS_DEFAULT_MODEL)
        self.lotus_repo = lotus_repo or os.environ.get("LOTUS_REPO")
        self.model_label = "lotus"
        self.device_arg = device
        self.timestep = int(timestep)
        self.processing_res = int(processing_res) if processing_res else None
        self.is_disparity = bool(is_disparity)
        self._pipe: Any = None
        self._torch: Any = None
        self._device: str | None = None
        self._loaded = False

    def load(self) -> "LotusEstimator":
        if self._loaded:
            return self
        try:
            import torch  # noqa: F401
            import diffusers  # noqa: F401
            import transformers  # noqa: F401
            import accelerate  # noqa: F401
        except ImportError as exc:
            raise TwoEyesError(
                "Lotus 需要 torch、torchvision、diffusers、transformers、accelerate："
                "pip install torch torchvision diffusers transformers accelerate safetensors"
            ) from exc
        repo_arg = self.lotus_repo or os.environ.get("LOTUS_REPO")
        if not repo_arg:
            default_repo = Path.home() / ".local/share/2eyes/ai/Lotus"
            if (default_repo / "pipeline.py").is_file():
                repo_arg = str(default_repo)
        if not repo_arg:
            raise TwoEyesError(
                "Lotus 需要官方仓库目录：git clone https://github.com/EnVision-Research/Lotus.git ，"
                "然后用 --lotus-repo /path/to/Lotus（或设置环境变量 LOTUS_REPO）指定。"
            )
        repo = Path(repo_arg).expanduser().resolve()
        if not (repo / "pipeline.py").is_file():
            raise TwoEyesError(f"Lotus 仓库目录无效（缺少 pipeline.py）：{repo}")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        try:
            import tensorboard  # noqa: F401
        except Exception:
            if "tensorboard" not in sys.modules:
                stub = types.ModuleType("tensorboard")
                stub.__spec__ = importlib.machinery.ModuleSpec("tensorboard", loader=None)
                sys.modules["tensorboard"] = stub
        try:
            from pipeline import LotusDPipeline  # type: ignore
        except Exception as exc:
            raise TwoEyesError(
                f"导入 Lotus pipeline 失败：{exc}。Lotus 官方代码对 diffusers/transformers 版本较敏感，"
                "建议使用独立环境（torch 2.5 + diffusers 0.35 + transformers 4.57 已验证可行）。"
            ) from exc
        device = resolve_device(self.device_arg)
        try:
            pipe = LotusDPipeline.from_pretrained(self.model_id, torch_dtype=torch.float32)
            pipe = pipe.to(device)
            pipe.set_progress_bar_config(disable=True)
        except Exception as exc:
            raise TwoEyesError(
                f"加载 Lotus 权重失败（{self.model_id}）：{exc}。首次运行需下载约 5 GB；"
                "若环境离线请先取消 HF_HUB_OFFLINE 或准备本地缓存。"
            ) from exc
        self._pipe = pipe
        self._torch = torch
        self._device = device
        self._loaded = True
        return self

    def predict(self, color_bgr: np.ndarray, focal_px: float | None = None) -> FoundationPrediction:
        if not self._loaded:
            self.load()
        torch = self._torch
        rgb = cv2.cvtColor(np.asarray(color_bgr), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        x = torch.from_numpy(rgb.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self._device)
        base = torch.tensor([1, 0]).float().unsqueeze(0)
        task_emb = torch.cat([torch.sin(base), torch.cos(base)], dim=-1).to(self._device)
        def _run_once():
            with torch.no_grad():
                images = self._pipe(
                    rgb_in=x, prompt="", num_inference_steps=1, generator=None, output_type="np",
                    timesteps=[self.timestep], task_emb=task_emb,
                    processing_res=self.processing_res, match_input_res=True, resample_method="bilinear",
                ).images
            if self._device == "mps":
                torch.mps.synchronize()
            return images[0]

        try:
            pred = _run_once()
        except Exception as exc:
            if self._device == "mps":
                # 某些 torch 版本在 MPS 上缺少个别算子：回退 CPU 重试一次（较慢但可用）
                try:
                    self._pipe = self._pipe.to("cpu")
                    self._device = "cpu"
                    x = x.to("cpu")
                    task_emb = task_emb.to("cpu")
                    pred = _run_once()
                except Exception as exc2:
                    raise TwoEyesError(f"Lotus 推理失败（MPS 回退 CPU 后仍失败）：{exc2}") from exc2
            else:
                raise TwoEyesError(f"Lotus 推理失败：{exc}") from exc
        rel = np.asarray(pred, dtype=np.float32)
        if rel.ndim == 3:
            rel = rel.mean(axis=-1)
        rel = _resize_to(rel, w, h)
        return FoundationPrediction(depth=rel.astype(np.float32), focal_px=None, is_disparity=self.is_disparity)


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
def create_foundation_model(name: str, **kwargs: Any) -> Any:
    """按名称创建基础模型对象（尚未加载权重）。

    ``name``：``lingbot`` / ``lingbot-depth``、``depthpro2-s|b|l|h``（或 ``depthpro`` / ``s|b|l|h``）、
    ``lotus`` / ``lotus-depth``。
    """
    key = str(name or "").strip().lower()
    if key in ("lingbot", "lingbot-depth", "lingbot-refine", "lingbot-v2", "lingbot-depth-2"):
        return LingBotRefiner(**kwargs)
    if key in _DEPTHPRO2_ALIASES or key in DEPTHPRO2_PRESETS:
        if kwargs.get("model_id") is None:
            kwargs.pop("model_id", None)
        return DepthPro2Estimator(preset=key, **kwargs)
    if key in ("lotus", "lotus-depth"):
        return LotusEstimator(**kwargs)
    raise TwoEyesError(f"未知的深度模型：{name!r}（可选：lingbot、depthpro2-s/b/l/h、lotus）")


# --------------------------------------------------------------------------- #
# 单目 RGB 数据源（Depth Pro 2 / Lotus + 锚点）
# --------------------------------------------------------------------------- #
class MonocularSource:
    """单摄像头 + 单目深度模型 → 原生深度帧数据源（``kind='mono'``, ``native_depth=True``）。

    - 度量模型（Depth Pro 2）：输出米制深度，并自动用模型估计的焦距更新内参（用于点云/斜向距离）。
    - 仿射模型（Lotus）：必须同时运行度量锚点（默认 Depth Pro 2-S），每帧用最小二乘
      ``a·s + b ≈ 1/Z_anchor`` 对齐尺度，得到米制深度。
    """

    kind = "mono"
    label = "mono"
    native_depth = True

    def __init__(
        self,
        camera_index: int = 0,
        camera_config: CameraConfig | None = None,
        model: str = "depthpro2-s",
        *,
        model_kwargs: dict[str, Any] | None = None,
        align_model: str | None = DEFAULT_ALIGN_MODEL,
        align_kwargs: dict[str, Any] | None = None,
        max_depth_m: float = 8.0,
        min_depth_m: float = 0.05,
        focal_px: float = 520.0,
        camera: Any = None,
        estimator: Any = None,
        align_estimator: Any = None,
    ) -> None:
        self.camera = camera if camera is not None else CameraSource(int(camera_index), camera_config or CameraConfig(), "mono")
        self.width = int((camera_config or CameraConfig()).width)
        self.height = int((camera_config or CameraConfig()).height)
        self.max_depth_m = float(max_depth_m)
        self.min_depth_m = float(min_depth_m)
        self._focal = float(focal_px)
        self.calibration = Calibration.for_native_depth(self.width, self.height, focal_px=self._focal)
        self._model_spec = model if isinstance(model, str) else None
        self.model_name = model if isinstance(model, str) else str(getattr(model, "model_label", getattr(model, "name", model)))
        self._model_kwargs = dict(model_kwargs or {})
        self._estimator = estimator if estimator is not None else (model if not isinstance(model, str) else None)
        self.align_model_name = align_model if isinstance(align_model, str) else (None if align_model is None else str(getattr(align_model, "model_label", align_model)))
        self._align_model_spec = align_model if isinstance(align_model, str) else None
        self._align_kwargs = dict(align_kwargs or {})
        self._align_estimator = align_estimator if align_estimator is not None else (align_model if not isinstance(align_model, (str, type(None))) else None)
        self.max_depth_m_default = self.max_depth_m
        self.actual_size: tuple[int, int] | None = None
        self.actual_fps: float = float((camera_config or CameraConfig()).fps)
        self.error: str | None = None
        self._started = False
        self.align_info: dict[str, float] | None = None
        self._frames = 0

    # ------------------------------------------------------------------ #
    @property
    def model_label(self) -> str:
        est = self._estimator
        if est is not None:
            base = str(getattr(est, "model_label", getattr(est, "name", "mono")))
            if getattr(est, "kind", "metric") == "affine":
                anc = self._align_estimator
                anchor_name = str(getattr(anc, "model_label", self._align_model_spec or "anchor")) if anc is not None else str(self._align_model_spec or "anchor")
                return f"{base} + {anchor_name}"
            return base
        if self._model_spec:
            return self._model_spec
        return self.model_name

    def start(self) -> "MonocularSource":
        if self._started:
            return self
        self.camera.start()
        try:
            if self._estimator is None:
                if not self._model_spec:
                    raise TwoEyesError("未指定单目深度模型")
                self._estimator = create_foundation_model(self._model_spec, **self._model_kwargs)
            self._estimator.load()
            if getattr(self._estimator, "kind", "metric") == "affine":
                if self._align_estimator is None:
                    if not self._align_model_spec or self._align_model_spec.lower() == "none":
                        raise TwoEyesError(
                            "该模型输出为仿射不变深度，需要度量锚点模型做尺度对齐；"
                            "请保留 --align-model depthpro2-s（默认）或指定其它度量模型。"
                        )
                    self._align_estimator = create_foundation_model(self._align_model_spec, **self._align_kwargs)
                self._align_estimator.load()
            elif self._align_estimator is not None:
                self._align_estimator.load()
            actual = getattr(self.camera, "actual_size", None)
            if actual:
                self.width, self.height = int(actual[0]), int(actual[1])
            self.actual_size = (self.width, self.height)
            fps = getattr(self.camera, "actual_fps", 0.0)
            if fps:
                self.actual_fps = float(fps)
            # 原地更新内参对象（LivePipeline 持有同一引用），不要替换成新对象
            self.calibration.image_size = (self.width, self.height)
            self._update_focal(self._focal)
            self._started = True
        except Exception:
            try:
                self.camera.close()
            except Exception:
                pass
            raise
        return self

    def _update_focal(self, focal_px: float) -> None:
        if not np.isfinite(focal_px) or focal_px <= 0:
            return
        self._focal = float(focal_px)
        calib = self.calibration
        calib.K1[0, 0] = calib.K1[1, 1] = self._focal
        calib.K2[0, 0] = calib.K2[1, 1] = self._focal
        calib.K1[0, 2] = calib.K2[0, 2] = self.width / 2.0
        calib.K1[1, 2] = calib.K2[1, 2] = self.height / 2.0
        calib.P1[0, 0] = calib.P1[1, 1] = self._focal
        calib.P2[0, 0] = calib.P2[1, 1] = self._focal
        calib.P1[0, 2] = calib.P2[0, 2] = self.width / 2.0
        calib.P1[1, 2] = calib.P2[1, 2] = self.height / 2.0

    # ------------------------------------------------------------------ #
    def read(self, timeout: float = 1.0) -> NativeDepthFrame | None:
        if not self._started:
            return None
        raw = self.camera.read(timeout=timeout)
        if raw is None:
            return None
        if hasattr(raw, "color"):
            frame = raw.color          # AstraSource 等原生深度源：只取其彩色画面作为单目 RGB 输入
        elif isinstance(raw, tuple):
            frame = raw[0]
        else:
            frame = raw
        color_bgr = np.asarray(frame)
        if color_bgr.ndim == 2:
            color_bgr = cv2.cvtColor(color_bgr, cv2.COLOR_GRAY2BGR)
        try:
            pred = self._estimator.predict(color_bgr)
        except TwoEyesError:
            raise
        except Exception as exc:
            raise CaptureError(f"单目深度推理失败：{exc}") from exc
        depth = np.asarray(pred.depth, dtype=np.float32)
        focal = getattr(pred, "focal_px", None)
        if getattr(self._estimator, "kind", "metric") == "affine":
            if self._align_estimator is None:
                raise CaptureError("仿射深度模型缺少度量锚点")
            try:
                anchor = self._align_estimator.predict(color_bgr)
            except TwoEyesError:
                raise
            except Exception as exc:
                raise CaptureError(f"单目锚点模型推理失败：{exc}") from exc
            ref = np.asarray(anchor.depth, dtype=np.float32)
            if ref.shape != depth.shape:
                ref = _resize_to(ref, depth.shape[1], depth.shape[0])
            ref_valid = np.isfinite(ref) & (ref > 0.05) & (ref < 100.0)
            try:
                depth, self.align_info = align_affine_to_metric(
                    depth, ref, is_disparity=bool(getattr(pred, "is_disparity", True)), mask=ref_valid
                )
            except TwoEyesError as exc:
                raise CaptureError(f"Lotus 深度尺度对齐失败：{exc}") from exc
            focal = getattr(anchor, "focal_px", None) or focal
        if focal:
            self._update_focal(float(focal))
        h, w = self.height, self.width
        if depth.shape[0] != h or depth.shape[1] != w:
            depth = _resize_to(depth, w, h)
        valid = np.isfinite(depth) & (depth >= self.min_depth_m) & (depth <= self.max_depth_m)
        depth = np.where(valid, depth, 0.0).astype(np.float32)
        self._frames += 1
        return NativeDepthFrame(color=color_bgr, depth=depth, valid=valid, timestamp=time.monotonic(), aux=None)

    def close(self) -> None:
        try:
            self.camera.close()
        finally:
            self._estimator = None
            self._align_estimator = None
            self._started = False

    def describe(self) -> str:
        return f"单目深度 AI（{self.model_label}）· {self.width}×{self.height} @ {self.actual_fps:.0f} fps"
