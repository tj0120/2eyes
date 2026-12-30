"""命令行入口测试：参数解析、离线深度命令、离线标定命令与错误处理。"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from conftest import COLS, ROWS, SQ, rendered_stereo_pairs

from twoeyes import __version__
from twoeyes.calibration import Calibration
from twoeyes.cli import build_parser, main, parse_pattern
from twoeyes.demo import DemoScene


# --------------------------------------------------------------------------- #
def test_parse_pattern():
    assert parse_pattern("9x6") == (9, 6)
    assert parse_pattern(" 11 X 8 ") == (11, 8)
    assert parse_pattern("7*5") == (7, 5)
    assert parse_pattern("9×6") == (9, 6)
    for bad in ("9", "ax6", "1x6", "9x1", ""):
        with pytest.raises(Exception):
            parse_pattern(bad)


def test_parser_exposes_all_commands():
    parser = build_parser()
    help_text = parser.format_help()
    for cmd in ("devices", "calibrate", "run", "serve", "depth"):
        assert cmd in help_text
    args = parser.parse_args(["run", "--source", "demo", "--no-depth"])
    assert args.command == "run" and args.source == "demo" and args.no_depth is True
    assert args.matcher == "sgbm" and args.num_disparities == 64
    args = parser.parse_args(["serve", "--port", "9000"])
    assert args.host == "127.0.0.1" and args.port == 9000


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "2eyes" in out and "calibrate" in out


def test_devices_empty_range(capsys):
    assert main(["devices", "--max-index", "0"]) == 0
    assert "未发现可用摄像头" in capsys.readouterr().out
    assert main(["devices", "--max-index", "0", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []


# --------------------------------------------------------------------------- #
def _write_demo_images(tmp_path, t: float = 0.0):
    scene = DemoScene()
    left, right = scene.render(t)
    left_path, right_path = tmp_path / "left.png", tmp_path / "right.png"
    cv2.imwrite(str(left_path), left)
    cv2.imwrite(str(right_path), right)
    calib_path = scene.calibration.save(tmp_path / "calib.json")
    return left_path, right_path, calib_path, scene


def test_depth_command_end_to_end(tmp_path, capsys):
    left_path, right_path, calib_path, _scene = _write_demo_images(tmp_path, 0.0)
    out_dir = tmp_path / "out"
    code = main([
        "depth", "--left", str(left_path), "--right", str(right_path),
        "--calib", str(calib_path), "--out-dir", str(out_dir),
        "--measure", "320,240",
    ])
    assert code == 0
    out = capsys.readouterr().out
    assert "深度图" in out and "点云" in out and "测距" in out
    depth_png = out_dir / "depth.png"
    ply = out_dir / "pointcloud.ply"
    assert depth_png.is_file() and ply.is_file()
    depth_img = cv2.imread(str(depth_png))
    assert depth_img is not None and depth_img.shape == (480, 640, 3)
    assert depth_img.max() > 0
    header = ply.read_text(encoding="ascii").splitlines()
    assert header[0] == "ply"
    n = int(next(line for line in header if line.startswith("element vertex ")).split()[-1])
    assert n > 10000
    # 解包 measure 行
    line = next(l for l in out.splitlines() if l.startswith("测距"))
    payload = json.loads(line.split("：", 1)[1])
    assert payload["valid"] is True
    assert payload["depth_m"] == pytest.approx(0.6, abs=0.08)


def test_depth_command_custom_outputs(tmp_path, capsys):
    left_path, right_path, calib_path, _scene = _write_demo_images(tmp_path)
    ply_path = tmp_path / "custom" / "cloud.ply"
    code = main([
        "depth", "--left", str(left_path), "--right", str(right_path), "--calib", str(calib_path),
        "--out-dir", str(tmp_path / "o"), "--ply", str(ply_path), "--binary-ply",
        "--colormap", "viridis", "--stride", "4", "--voxel", "0.05", "--max-depth", "2.0",
        "--num-disparities", "64", "--block-size", "9",
    ])
    assert code == 0
    raw = ply_path.read_bytes()
    assert b"format binary_little_endian 1.0" in raw[:200]
    assert "深度图" in capsys.readouterr().out


def test_depth_command_errors(tmp_path, capsys):
    left_path, right_path, calib_path, _scene = _write_demo_images(tmp_path)
    # 缺少标定文件
    assert main(["depth", "--left", str(left_path), "--right", str(right_path), "--calib", str(tmp_path / "none.json")]) == 1
    assert "错误" in capsys.readouterr().err
    # 图像不存在
    assert main(["depth", "--left", str(tmp_path / "none.png"), "--right", str(right_path), "--calib", str(calib_path)]) == 1
    assert "无法读取左目图像" in capsys.readouterr().err
    # 非法 measure 参数
    assert main(["depth", "--left", str(left_path), "--right", str(right_path), "--calib", str(calib_path),
                 "--out-dir", str(tmp_path / "o"), "--measure", "abc"]) == 1
    assert "U,V" in capsys.readouterr().err
    # 非法深度参数
    assert main(["depth", "--left", str(left_path), "--right", str(right_path), "--calib", str(calib_path),
                 "--out-dir", str(tmp_path / "o"), "--num-disparities", "7"]) == 1
    assert "num_disparities" in capsys.readouterr().err


def test_calibrate_offline_command(tmp_path, capsys):
    pairs = rendered_stereo_pairs(n=8, seed=3)
    left_dir, right_dir = tmp_path / "left", tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()
    for i, (l, r) in enumerate(pairs):
        cv2.imwrite(str(left_dir / f"{i:02d}.png"), l)
        cv2.imwrite(str(right_dir / f"{i:02d}.png"), r)
    out = tmp_path / "my_calib.json"
    code = main([
        "calibrate", "--left-dir", str(left_dir), "--right-dir", str(right_dir),
        "--pattern", f"{COLS}x{ROWS}", "--square", str(SQ), "-o", str(out),
    ])
    assert code == 0
    text = capsys.readouterr().out
    assert "标定完成" in text and "使用图像对：8/8" in text and "双目 RMS" in text
    calib = Calibration.load(out)
    assert calib.views == 8
    assert calib.baseline_m == pytest.approx(0.06, abs=0.003)
    assert calib.image_size == (640, 480)


def test_calibrate_offline_with_partial_failures(tmp_path, capsys):
    pairs = rendered_stereo_pairs(n=4, seed=5)
    left_dir, right_dir = tmp_path / "left", tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()
    for i, (l, r) in enumerate(pairs):
        cv2.imwrite(str(left_dir / f"{i:02d}.png"), l)
        cv2.imwrite(str(right_dir / f"{i:02d}.png"), r)
    cv2.imwrite(str(left_dir / "99.png"), np.zeros((480, 640), np.uint8))
    cv2.imwrite(str(right_dir / "99.png"), np.zeros((480, 640), np.uint8))
    out = tmp_path / "c.json"
    code = main([
        "calibrate", "--left-dir", str(left_dir), "--right-dir", str(right_dir),
        "--pattern", f"{COLS}x{ROWS}", "--square", str(SQ), "-o", str(out),
    ])
    assert code == 0
    text = capsys.readouterr().out
    assert "使用图像对：4/5" in text
    assert "未检测到完整棋盘格" in text
    assert Calibration.load(out).views == 4


def test_calibrate_argument_errors(tmp_path, capsys):
    assert main(["calibrate", "--left-dir", str(tmp_path)]) == 1
    assert "同时提供" in capsys.readouterr().err
    assert main(["calibrate", "--live", "--left-dir", "a", "--right-dir", "b"]) == 1
    assert "不能同时使用" in capsys.readouterr().err
    assert main(["calibrate", "--pattern", "bad"]) == 1
    assert "棋盘格尺寸格式" in capsys.readouterr().err
    assert main(["calibrate", "--square", "-1", "--left-dir", "a", "--right-dir", "b"]) == 1
    assert "必须为正数" in capsys.readouterr().err
    # 目录中图像太少（<3 对）
    l, r = tmp_path / "l", tmp_path / "r"
    l.mkdir()
    r.mkdir()
    for name in ("a.png", "b.png"):
        cv2.imwrite(str(l / name), np.zeros((480, 640), np.uint8))
        cv2.imwrite(str(r / name), np.zeros((480, 640), np.uint8))
    assert main(["calibrate", "--left-dir", str(l), "--right-dir", str(r), "-o", str(tmp_path / "x.json")]) == 1
    assert "至少需要 3 对" in capsys.readouterr().err


def test_calibrate_live_rejects_too_few_samples(capsys, tmp_path):
    code = main(["calibrate", "--live", "--samples", "1", "-o", str(tmp_path / "x.json")])
    assert code == 1
    assert "--samples 至少为 3" in capsys.readouterr().err


def test_run_and_serve_validate_before_opening_devices(capsys):
    # 传入无效的深度参数，应在尝试打开摄像头之前就报错
    assert main(["run", "--left", "0", "--right", "1", "--calib", "/nonexistent/calib.json"]) == 1
    assert "找不到标定文件" in capsys.readouterr().err
    assert main(["serve", "--source", "demo", "--width", "10", "--height", "10"]) == 1
    assert "错误" in capsys.readouterr().err
    assert main(["serve", "--source", "demo", "--num-disparities", "33"]) == 1
    assert "num_disparities" in capsys.readouterr().err
