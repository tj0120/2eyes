"""AI 深度模型评测工具（科研用）。

以已有的**度量深度**（例如 Orbbec Astra 原始深度）作为参考，在相同 RGB（+ 参考深度）帧上
比较 Depth Pro 2 / LingBot-Depth / Lotus 等后端：

- **精度**：在参考深度有效且预测有效的像素上计算 AbsRel、RMSE、δ1、中位相对误差、MAE；
- **覆盖率 / 补全**：预测有效像素比例，以及参考深度无效（空洞/玻璃）处被预测出深度的比例；
- **延迟**：每帧推理墙钟时间（均值 / 中位数 / P90），含 MPS 同步。

参考深度本身是传感器测量（有噪声与空洞、对玻璃无效），因此指标是“与传感器的一致性”，
不是绝对真值；对“补全”区域没有真值，只能看预测是否给出合理连续表面。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .calibration import Calibration
from .errors import TwoEyesError
from .foundation import (
    DEFAULT_ALIGN_MODEL,
    DepthPro2Estimator,
    LingBotRefiner,
    LotusEstimator,
    align_affine_to_metric,
    create_foundation_model,
)


# --------------------------------------------------------------------------- #
# 数据集读写
# --------------------------------------------------------------------------- #
def save_eval_frame(directory: str | Path, index: int, color_bgr: np.ndarray, depth_m: np.ndarray) -> None:
    """保存一帧参考数据：``frame_XXX_color.png``（BGR）与 ``frame_XXX_depth.npy``（float32 米）。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(directory / f"frame_{index:03d}_color.png"), np.asarray(color_bgr))
    np.save(directory / f"frame_{index:03d}_depth.npy", np.asarray(depth_m, dtype=np.float32))


@dataclass
class EvalFrame:
    name: str
    color_bgr: np.ndarray
    depth_m: np.ndarray


def load_eval_dataset(directory: str | Path, max_frames: int | None = None) -> list[EvalFrame]:
    """读取评测目录：每帧一个 ``*_color.png|jpg`` 与同名 ``*_depth.npy``（米）。"""
    directory = Path(directory)
    if not directory.is_dir():
        raise TwoEyesError(f"评测数据目录不存在：{directory}")
    frames: list[EvalFrame] = []
    for color_path in sorted(directory.glob("*_color.*")):
        if color_path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
            continue
        stem = color_path.name[: -len("_color" + color_path.suffix)]
        depth_path = directory / f"{stem}_depth.npy"
        if not depth_path.is_file():
            raise TwoEyesError(f"缺少与 {color_path.name} 配对的深度文件：{depth_path.name}")
        color = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
        if color is None:
            raise TwoEyesError(f"无法读取图像：{color_path}")
        depth = np.load(depth_path).astype(np.float32)
        if depth.shape[:2] != color.shape[:2]:
            raise TwoEyesError(f"{stem} 的颜色与深度尺寸不一致：{color.shape[:2]} vs {depth.shape[:2]}")
        frames.append(EvalFrame(name=stem, color_bgr=color, depth_m=depth))
        if max_frames is not None and len(frames) >= int(max_frames):
            break
    if not frames:
        raise TwoEyesError(f"目录中没有评测帧（需要 *_color.png + *_depth.npy）：{directory}")
    return frames


def capture_eval_dataset(
    directory: str | Path,
    frames: int = 8,
    *,
    source: Any | None = None,
    every_n: int = 3,
    timeout_s: float = 60.0,
) -> tuple[int, float]:
    """从原生深度源（默认 AstraSource）采集 ``frames`` 帧参考数据并保存，返回 (帧数, 耗时秒)。

    注意：参考数据包含彩色画面，请勿把含隐私的图像提交到公开仓库。
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    own_source = source is None
    if own_source:
        from .astra import AstraSource

        source = AstraSource()
    source.start()
    saved = 0
    index = 0
    t0 = time.monotonic()
    start_index = time.monotonic()
    try:
        while saved < int(frames) and time.monotonic() - t0 < timeout_s:
            frame = source.read()
            index += 1
            if frame is None or index % max(1, int(every_n)) != 0:
                continue
            valid = getattr(frame, "valid", None)
            if valid is None or float(np.mean(valid)) < 0.05:
                continue
            save_eval_frame(directory, saved, frame.color, frame.depth)
            saved += 1
    finally:
        try:
            source.close()
        except Exception:
            pass
    elapsed = time.monotonic() - start_index
    if saved == 0:
        raise TwoEyesError("没有采集到有效帧（相机未连接或没有有效深度）")
    return saved, elapsed


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def compute_depth_metrics(
    pred_m: np.ndarray,
    ref_m: np.ndarray,
    *,
    min_depth_m: float = 0.3,
    max_depth_m: float = 8.0,
) -> dict[str, Any]:
    """在参考有效的像素上评测预测深度（米）。"""
    pred = np.asarray(pred_m, dtype=np.float64)
    ref = np.asarray(ref_m, dtype=np.float64)
    if pred.shape != ref.shape:
        raise TwoEyesError(f"预测与参考深度尺寸不一致：{pred.shape} vs {ref.shape}")
    ref_valid = np.isfinite(ref) & (ref >= min_depth_m) & (ref <= max_depth_m)
    pred_valid = np.isfinite(pred) & (pred >= min_depth_m) & (pred <= max_depth_m)
    both = ref_valid & pred_valid
    n_eval = int(both.sum())
    n_total = int(ref.size)
    out: dict[str, Any] = {
        "pixels_total": n_total,
        "pixels_evaluated": n_eval,
        "ref_coverage": float(ref_valid.sum() / n_total) if n_total else 0.0,
        "pred_coverage": float(pred_valid.sum() / n_total) if n_total else 0.0,
        "filled_ref_invalid": float((pred_valid & ~ref_valid).sum() / max(1, int((~ref_valid).sum()))),
        "abs_rel": None,
        "rmse_m": None,
        "mae_m": None,
        "delta1": None,
        "median_rel_err": None,
        "p90_rel_err": None,
    }
    if n_eval > 0:
        p = pred[both]
        r = ref[both]
        rel = np.abs(p - r) / r
        out["abs_rel"] = float(rel.mean())
        out["rmse_m"] = float(np.sqrt(np.mean((p - r) ** 2)))
        out["mae_m"] = float(np.mean(np.abs(p - r)))
        out["delta1"] = float(np.mean(np.maximum(p / r, r / p) < 1.25))
        out["median_rel_err"] = float(np.median(rel))
        out["p90_rel_err"] = float(np.percentile(rel, 90))
    return out


def _aggregate_metrics(per_frame: list[dict[str, Any]]) -> dict[str, Any]:
    """按平均汇总（各帧权重相同；对科研报告足够，另给出逐帧结果）。"""
    keys_numeric = ("abs_rel", "rmse_m", "mae_m", "delta1", "median_rel_err", "p90_rel_err",
                    "ref_coverage", "pred_coverage", "filled_ref_invalid")
    agg: dict[str, Any] = {}
    for key in keys_numeric:
        vals = [m[key] for m in per_frame if m.get(key) is not None]
        agg[key] = float(np.mean(vals)) if vals else None
    agg["frames"] = len(per_frame)
    agg["pixels_evaluated"] = int(sum(int(m.get("pixels_evaluated", 0)) for m in per_frame))
    return agg


def _sync_device() -> None:
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p90_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {"mean_ms": float(arr.mean()), "p50_ms": float(np.median(arr)), "p90_ms": float(np.percentile(arr, 90))}


# --------------------------------------------------------------------------- #
# 评测
# --------------------------------------------------------------------------- #
def _predict_backend(
    backend: str,
    frame: EvalFrame,
    *,
    focal_px: float,
    anchor: str,
    lingbot_model: str | None,
    lotus_repo: str | None,
    lotus_model: str | None,
    lingbot_level: int,
    cache: dict[str, Any],
) -> tuple[np.ndarray, float]:
    """返回 (米制预测深度, 推理秒数)。同一个 benchmark 运行内复用已加载模型（cache）。"""
    h, w = frame.color_bgr.shape[:2]
    name = backend.strip().lower()

    def get_depthpro(preset: str) -> DepthPro2Estimator:
        key = f"depthpro:{preset}"
        if key not in cache:
            est = create_foundation_model(preset)
            est.load()
            cache[key] = est
        return cache[key]

    def get_lingbot() -> LingBotRefiner:
        key = "lingbot"
        if key not in cache:
            ref = LingBotRefiner(model_id=lingbot_model, resolution_level=int(lingbot_level))
            ref.load()
            cache[key] = ref
        return cache[key]

    def get_lotus() -> LotusEstimator:
        key = "lotus"
        if key not in cache:
            est = LotusEstimator(model_id=lotus_model, lotus_repo=lotus_repo)
            est.load()
            cache[key] = est
        return cache[key]

    calib = Calibration.for_native_depth(w, h, focal_px=float(focal_px))
    t0 = time.perf_counter()

    if name in ("raw", "reference", "astra"):
        pred = frame.depth_m.copy()
    elif name.startswith("depthpro2") or name in ("depthpro", "depth-pro"):
        est = get_depthpro(name)
        out = est.predict(frame.color_bgr)
        pred = out.depth
        if out.focal_px:
            calib = Calibration.for_native_depth(w, h, focal_px=float(out.focal_px))
    elif name == "lingbot":
        ref = get_lingbot()
        pred = ref.refine(frame.color_bgr, frame.depth_m, calib)
    elif name.startswith("lingbot+") or name.startswith("lingbot-refine+"):
        seed = name.split("+", 1)[1].strip()
        if seed in ("", "astra", "raw", "reference"):
            seed_depth = frame.depth_m
        else:
            seed_est = get_depthpro(seed)
            seed_out = seed_est.predict(frame.color_bgr)
            seed_depth = seed_out.depth
            if seed_out.focal_px:
                calib = Calibration.for_native_depth(w, h, focal_px=float(seed_out.focal_px))
        ref = get_lingbot()
        pred = ref.refine(frame.color_bgr, seed_depth, calib)
    elif name.startswith("lotus"):
        anchor_name = name.split("+", 1)[1].strip() if "+" in name else (anchor or DEFAULT_ALIGN_MODEL)
        lotus = get_lotus()
        rel = lotus.predict(frame.color_bgr)
        anchor_est = get_depthpro(anchor_name)
        anchor_out = anchor_est.predict(frame.color_bgr)
        ref_depth = anchor_out.depth
        if anchor_out.focal_px:
            calib = Calibration.for_native_depth(w, h, focal_px=float(anchor_out.focal_px))
        pred, _info = align_affine_to_metric(
            rel.depth, ref_depth, is_disparity=bool(rel.is_disparity),
            mask=np.isfinite(ref_depth) & (ref_depth > 0.05) & (ref_depth < 100.0),
            robust=True,
        )
    else:
        raise TwoEyesError(
            f"未知的评测后端：{backend!r}（可选：raw、depthpro2-s/b/l/h、lingbot、lingbot+depthpro2-s、lotus、lotus+depthpro2-s）"
        )
    _sync_device()
    elapsed = time.perf_counter() - t0
    return np.asarray(pred, np.float32), float(elapsed)


def run_benchmark(
    frames: Sequence[EvalFrame],
    models: Sequence[str] | None = None,
    *,
    anchor: str = DEFAULT_ALIGN_MODEL,
    lingbot_model: str | None = None,
    lotus_repo: str | None = None,
    lotus_model: str | None = None,
    lingbot_level: int = 9,
    min_depth_m: float = 0.3,
    max_depth_m: float = 8.0,
    focal_px: float = 520.0,
    warmup: bool = True,
    progress: Any = None,
) -> list[dict[str, Any]]:
    """在若干帧上评测多个后端，返回每个后端的结果字典列表。

    每个结果：``backend``、``latency``（mean/p50/p90 ms + first_ms）、``metrics``（均值）、
    ``per_frame``（每帧 metrics 与 latency_ms）。第一个后端/第一帧会触发权重加载与预热。
    """
    models = list(models or ["raw", "depthpro2-s", "lingbot", "lingbot+depthpro2-s"])
    results: list[dict[str, Any]] = []
    for backend in models:
        cache: dict[str, Any] = {}
        per_frame: list[dict[str, Any]] = []
        latencies: list[float] = []
        first_sec: float | None = None
        # 预热（结果不计入指标；用于排除首次算子编译/加载时间）
        if warmup and frames:
            try:
                _predict_backend(
                    backend, frames[0], focal_px=focal_px, anchor=anchor, lingbot_model=lingbot_model,
                    lotus_repo=lotus_repo, lotus_model=lotus_model, lingbot_level=lingbot_level, cache=cache,
                )
            except TwoEyesError as exc:
                # 依赖/权重缺失时把错误记录到结果里，便于表格显示
                results.append({
                    "backend": backend, "error": str(exc),
                    "latency": {"mean_ms": 0.0, "p50_ms": 0.0, "p90_ms": 0.0},
                    "metrics": {}, "per_frame": [],
                })
                continue
        for frame in frames:
            try:
                pred, sec = _predict_backend(
                    backend, frame, focal_px=focal_px, anchor=anchor, lingbot_model=lingbot_model,
                    lotus_repo=lotus_repo, lotus_model=lotus_model, lingbot_level=lingbot_level, cache=cache,
                )
            except TwoEyesError as exc:
                per_frame = []
                results.append({
                    "backend": backend, "error": str(exc),
                    "latency": {"mean_ms": 0.0, "p50_ms": 0.0, "p90_ms": 0.0},
                    "metrics": {}, "per_frame": [],
                })
                break
            if first_sec is None:
                first_sec = sec
            latencies.append(sec * 1000.0)
            metrics = compute_depth_metrics(pred, frame.depth_m, min_depth_m=min_depth_m, max_depth_m=max_depth_m)
            metrics["frame"] = frame.name
            metrics["latency_ms"] = round(sec * 1000.0, 2)
            per_frame.append(metrics)
            if progress is not None:
                progress(backend, frame.name, sec, metrics)
        else:
            results.append({
                "backend": backend,
                "error": None,
                "latency": {**_latency_stats(latencies), "first_ms": round((first_sec or 0.0) * 1000.0, 2)},
                "metrics": _aggregate_metrics(per_frame),
                "per_frame": per_frame,
            })
    return results


def format_benchmark_table(results: Sequence[dict[str, Any]]) -> str:
    """把 run_benchmark 的结果格式化为终端表格。"""
    header = f"{'后端':<22}{'延迟(ms)':>10}{'P90(ms)':>10}{'AbsRel':>9}{'RMSE(m)':>9}{'δ1':>8}{'中位误差':>9}{'预测覆盖':>9}{'空洞补全':>9}"
    lines = [header, "-" * 95]
    for item in results:
        name = str(item.get("backend", ""))
        if item.get("error"):
            lines.append(f"{name:<22}  ✗ {item['error'][:90]}")
            continue
        lat = item.get("latency", {})
        met = item.get("metrics", {})
        def fmt(key: str, digits: int = 3, pct: bool = False) -> str:
            v = met.get(key)
            if v is None:
                return "—"
            return f"{v * 100:.1f}%" if pct else f"{v:.{digits}f}"
        lines.append(
            f"{name:<22}{lat.get('mean_ms', 0):>10.1f}{lat.get('p90_ms', 0):>10.1f}"
            f"{fmt('abs_rel'):>9}{fmt('rmse_m', 2):>9}{fmt('delta1'):>8}"
            f"{fmt('median_rel_err', 3, True):>9}{fmt('pred_coverage', 1, True):>9}{fmt('filled_ref_invalid', 1, True):>9}"
        )
    lines.append("")
    lines.append("说明：精度指标为与参考深度（Astra 原始深度）在共同有效像素上的一致性；空洞补全=参考无效像素中预测给出有效深度的比例（含天空/玻璃，仅供参考）。")
    return "\n".join(lines)
