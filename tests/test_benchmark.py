"""AI 深度模型评测工具测试：指标计算、数据集读写、benchmark 运行与 CLI。"""

from __future__ import annotations

import json
import sys

import cv2
import numpy as np
import pytest

from twoeyes.capture import NativeDepthFrame
from twoeyes.errors import TwoEyesError
from twoeyes.benchmark import (
    EvalFrame,
    capture_eval_dataset,
    compute_depth_metrics,
    format_benchmark_table,
    load_eval_dataset,
    run_benchmark,
    save_eval_frame,
)


def test_compute_depth_metrics_perfect_and_known_error():
    ref = np.full((10, 10), 2.0, np.float32)
    m = compute_depth_metrics(ref.copy(), ref, min_depth_m=0.3, max_depth_m=8.0)
    assert m["abs_rel"] == pytest.approx(0.0)
    assert m["rmse_m"] == pytest.approx(0.0)
    assert m["mae_m"] == pytest.approx(0.0)
    assert m["delta1"] == pytest.approx(1.0)
    assert m["median_rel_err"] == pytest.approx(0.0)
    assert m["pixels_evaluated"] == 100 and m["pixels_total"] == 100
    assert m["ref_coverage"] == pytest.approx(1.0) and m["pred_coverage"] == pytest.approx(1.0)

    pred = ref + 0.5     # 2.5 m：相对误差 25%，δ1=0
    m2 = compute_depth_metrics(pred, ref)
    assert m2["abs_rel"] == pytest.approx(0.25)
    assert m2["rmse_m"] == pytest.approx(0.5)
    assert m2["mae_m"] == pytest.approx(0.5)
    assert m2["delta1"] == pytest.approx(0.0)
    assert m2["median_rel_err"] == pytest.approx(0.25)

    # 含无效值 / 超出范围
    pred3 = ref.copy()
    pred3[0, :5] = 0.0          # 预测无效
    pred3[1, :5] = 20.0         # 预测超出范围
    ref3 = ref.copy()
    ref3[2, :5] = 0.0           # 参考空洞
    m3 = compute_depth_metrics(pred3, ref3, min_depth_m=0.3, max_depth_m=8.0)
    assert m3["ref_coverage"] == pytest.approx(95 / 100)
    assert m3["pred_coverage"] == pytest.approx(90 / 100)
    assert m3["pixels_evaluated"] == 85
    # 参考无效像素共 5 个（均为空洞），预测在这些位置全部有效 → 补全率 1.0
    assert m3["filled_ref_invalid"] == pytest.approx(1.0)
    assert m3["abs_rel"] == pytest.approx(0.0)


def test_compute_depth_metrics_empty_and_shape_error():
    ref = np.full((4, 4), 2.0, np.float32)
    pred = np.zeros((4, 4), np.float32)
    m = compute_depth_metrics(pred, ref)
    assert m["pixels_evaluated"] == 0
    assert m["abs_rel"] is None and m["rmse_m"] is None and m["delta1"] is None
    assert m["pred_coverage"] == 0.0
    with pytest.raises(TwoEyesError, match="尺寸不一致"):
        compute_depth_metrics(np.zeros((2, 2), np.float32), ref)


def test_save_and_load_eval_dataset(tmp_path):
    rng = np.random.default_rng(0)
    color = rng.integers(0, 255, (16, 20, 3), dtype=np.uint8)
    depth = np.linspace(0.5, 5.0, 16 * 20, dtype=np.float32).reshape(16, 20)
    d2 = np.full((16, 20), 2.0, np.float32)
    save_eval_frame(tmp_path, 0, color, depth)
    save_eval_frame(tmp_path, 1, color, d2)
    frames = load_eval_dataset(tmp_path)
    assert [f.name for f in frames] == ["frame_000", "frame_001"]
    assert frames[0].color_bgr.shape == (16, 20, 3)
    assert np.allclose(frames[0].depth_m, depth)
    assert frames[0].depth_m.dtype == np.float32
    assert len(load_eval_dataset(tmp_path, max_frames=1)) == 1

    # 缺少配对深度文件
    (tmp_path / "frame_002_color.png").write_bytes(b"x")
    with pytest.raises(TwoEyesError, match="缺少与"):
        load_eval_dataset(tmp_path)
    # 空目录 / 不存在目录
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(TwoEyesError, match="没有评测帧"):
        load_eval_dataset(empty)
    with pytest.raises(TwoEyesError, match="目录不存在"):
        load_eval_dataset(tmp_path / "missing")


def test_run_benchmark_raw_and_unknown_backend():
    frames = [
        EvalFrame("f0", np.zeros((24, 32, 3), np.uint8), np.full((24, 32), 1.5, np.float32)),
        EvalFrame("f1", np.zeros((24, 32, 3), np.uint8), np.linspace(0.5, 4.0, 24 * 32, dtype=np.float32).reshape(24, 32)),
    ]
    results = run_benchmark(frames, ["raw", "bogus"], warmup=False)
    assert len(results) == 2
    raw, bad = results
    assert raw["backend"] == "raw" and raw["error"] is None
    assert raw["metrics"]["abs_rel"] == pytest.approx(0.0, abs=1e-9)
    assert raw["metrics"]["delta1"] == pytest.approx(1.0)
    assert raw["metrics"]["frames"] == 2
    assert len(raw["per_frame"]) == 2
    assert raw["latency"]["mean_ms"] > 0 and raw["latency"]["p90_ms"] >= 0
    assert [p["frame"] for p in raw["per_frame"]] == ["f0", "f1"]
    assert bad["error"] and "未知的评测后端" in bad["error"]
    assert bad["metrics"] == {} and bad["per_frame"] == []
    table = format_benchmark_table(results)
    assert "raw" in table and "✗" in table and "AbsRel" in table
    assert "bogus" in table


def test_run_benchmark_reports_missing_dependency(monkeypatch):
    frames = [EvalFrame("f0", np.zeros((24, 32, 3), np.uint8), np.full((24, 32), 1.5, np.float32))]
    monkeypatch.setitem(sys.modules, "mdm.model.v2", None)
    monkeypatch.setitem(sys.modules, "mdm", None)
    results = run_benchmark(frames, ["lingbot"], warmup=True)
    assert len(results) == 1
    res = results[0]
    assert res["error"] and "LingBot-Depth 需要 mdm" in res["error"]
    assert res["metrics"] == {}
    assert "✗" in format_benchmark_table(results)


class _FakeSource:
    def __init__(self) -> None:
        self.closed = False
        self.n = 0

    def start(self):
        return self

    def read(self, timeout: float = 1.0):
        if self.closed:
            return None
        self.n += 1
        h, w = 12, 16
        color = np.full((h, w, 3), 90, np.uint8)
        depth = np.full((h, w), 1.5 + 0.1 * self.n, np.float32)
        valid = np.ones((h, w), bool)
        valid[0, 0] = False
        depth[0, 0] = 0.0
        return NativeDepthFrame(color=color, depth=depth, valid=valid, timestamp=float(self.n))

    def close(self):
        self.closed = True


def test_capture_eval_dataset_with_fake_source(tmp_path):
    src = _FakeSource()
    saved, elapsed = capture_eval_dataset(tmp_path, frames=3, source=src, every_n=1, timeout_s=5.0)
    assert saved == 3 and elapsed >= 0
    assert src.closed is True
    frames = load_eval_dataset(tmp_path)
    assert len(frames) == 3
    assert frames[0].color_bgr.shape == (12, 16, 3)
    assert frames[0].depth_m[0, 0] == 0.0     # 无效像素保留为 0 供参考覆盖率统计


def test_bench_cli_raw_and_json(tmp_path, capsys):
    from twoeyes.cli import main

    color = np.full((12, 16, 3), 50, np.uint8)
    depth = np.full((12, 16), 2.0, np.float32)
    save_eval_frame(tmp_path, 0, color, depth)
    save_eval_frame(tmp_path, 1, color, depth * 1.1)
    out_json = tmp_path / "result.json"
    code = main(["bench", "--data", str(tmp_path), "--models", "raw", "--json", str(out_json)])
    assert code == 0
    out = capsys.readouterr().out
    assert "评测 2 帧" in out and "raw" in out and "AbsRel" in out
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["frames"] == ["frame_000", "frame_001"]
    assert data["models"] == ["raw"]
    raw = data["results"][0]
    assert raw["error"] is None and raw["metrics"]["abs_rel"] == pytest.approx(0.0, abs=1e-9)
    assert len(raw["per_frame"]) == 2
    # 缺参数 / 空目录
    assert main(["bench"]) == 1
    assert "--data" in capsys.readouterr().err
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["bench", "--data", str(empty), "--models", "raw"]) == 1
    assert "没有评测帧" in capsys.readouterr().err
