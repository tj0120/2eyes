# 参与贡献 2eyes

感谢你对 2eyes 感兴趣！无论是修 Bug、加功能、改进文档还是分享标定经验，都欢迎。

## 开发环境

```bash
git clone https://github.com/tj0120/2eyes.git
cd 2eyes
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

- 要求 Python ≥ 3.10、OpenCV ≥ 4.8、NumPy ≥ 1.24。
- 测试只依赖合成图像与本地随机端口 HTTP 服务，**不需要真实摄像头或显示器**。在无显示环境可额外安装 `opencv-python-headless`（CI 即如此）。Astra 真实硬件烟测在缺少 `openni` 绑定、OpenNI2 运行时或相机时自动跳过；调试 Astra 功能时可 `pip install -e ".[astra]"`。AI 深度模型（`tests/test_foundation.py`）的逻辑测试用假估计器/假相机，真实模型烟测在缺少 `torch`/`depth_pro_2`/`mdm`/权重或 `LOTUS_REPO` 时自动跳过，不需要 GPU 或大权重即可跑通 CI。
- 运行示例：`python examples/demo_depth.py out`；体验 Web 界面：`2eyes serve --source demo`。

## 代码约定

- 遵循 PEP 8；公开函数、类写简短中文 docstring，说明参数与返回值。
- 新功能请附测试（放在 `tests/`），并保证 `pytest -q` 全部通过。
- 核心包尽量只依赖 `numpy` 与 `opencv-python`；`server.py` 仅使用 Python 标准库实现 HTTP/MJPEG，不要引入 Web 框架。可选依赖（如 WLS 所需的 `opencv-contrib-python`）必须做可用性检测并给出中文报错。
- 面向用户的提示、错误信息与 CLI 帮助使用中文；日志中避免输出隐私数据（原始摄像头画面、标定文件内容等）。
- 修改 CLI 参数时同步更新 `README.md` 的命令行参考。
- 提交信息建议采用 `feat:` / `fix:` / `docs:` / `test:` / `refactor:` 前缀。

## 提交 Pull Request

1. Fork 本仓库并从 `main` 创建分支：`git checkout -b feat/my-feature`。
2. 完成改动与测试，确认 `pytest -q` 通过。
3. 在 PR 描述中说明：改了什么、为什么、如何验证（命令或截图）。
4. 涉及硬件相关的改动，请注明测试过的操作系统、摄像头型号与分辨率。

## 报告问题

提 Issue 时请尽量附上：

- 操作系统、Python / OpenCV 版本、摄像头型号与索引（`2eyes devices` 输出）
- 运行的完整命令与报错信息
- 标定 RMS 指标（`calibration.json` 中的 `rms_*`，**不要**附带含个人画面的原始图像）
- Web 界面问题可附 `--verbose` 日志与浏览器控制台截图

## 欢迎的方向

见 README 的 Roadmap：离线视频处理、Web 点云预览、视差后处理、标定可视化、ROS 2 / Open3D 示例等。
