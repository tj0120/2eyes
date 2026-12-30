# 2eyes · 开源双目摄像头立体视觉工具包

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![OpenCV 4.8+](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8.svg)](https://opencv.org/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

> 两个普通 USB 摄像头，一套完整闭环：**棋盘格标定 → 立体校正 → SGBM 深度 → 点云 → 点击测距 → OpenCV 窗口 / Web 实时预览**。
> 纯 Python + OpenCV，标准库实现的 Web 服务，无硬件也能用内置合成场景一键体验。
> v0.2 起还支持 **Orbbec Astra（初代）结构光深度相机** 作为原生深度源（OpenNI2，可选）。
> v0.3 起集成 **AI 深度模型**：Apple **Depth Pro 2**（单目度量深度）、**LingBot-Depth**（深度补全/增强）与 **Lotus**（扩散式仿射深度，可自动对齐到 Depth Pro 2 的度量尺度）。
> v0.4 起提供科研用的 **`2eyes bench` 评测工具**、**异步深度增强**（慢模型不拖累预览帧率）、**RANSAC 稳健尺度对齐**与可调参数；原理、实测与优化记录见 [docs/ai-depth-models.md](docs/ai-depth-models.md)。
> v0.5 起提供 **路线测试台 `2eyes lab`**（Web 页面 `/lab`）：同一界面逐一切换测试全部单一技术路线与技术组合，每条路线都有实时预览、点击测距、录像、快照、状态/延迟/增强进度与出错提示。

![2eyes Web 实时预览界面](docs/screenshot.png)

## 目录

- [特性](#特性)
- [系统架构](#系统架构)
- [安装](#安装)
- [快速开始（无需硬件）](#快速开始无需硬件)
- [真实双摄：四步跑通](#真实双摄四步跑通)
- [命令行参考](#命令行参考)
- [Web 界面与 HTTP API](#web-界面与-http-api)
- [离线处理图像对](#离线处理图像对)
- [原理与调参](#原理与调参)
- [Python API](#python-api)
- [项目结构](#项目结构)
- [测试与开发](#测试与开发)
- [已知限制](#已知限制)
- [Roadmap](#roadmap)
- [许可证](#许可证)

## 特性

- **双 USB 摄像头同步采集**：每个摄像头独立线程持续取帧，自动配对最新帧并记录两目时间戳差 `sync_ms`；支持 `MJPG` 等高带宽格式、采集后端选择、预热帧与缓冲区设置。
- **棋盘格标定**：实时采集（空格抓拍）或离线图像目录两种方式；`findChessboardCornersSB` + 经典检测回退、自动统一角点顺序、输出内参/畸变/外参/校正参数、单目与双目重投影 RMS、估计基线；结果保存为可读 JSON。
- **立体校正**：`stereoRectify(CALIB_ZERO_DISPARITY, alpha=0)` + 重映射，左右目逐行对齐。
- **深度估计**：SGBM（默认，3WAY 模式）与 BM 两种匹配器，视差中值滤波、无效像素掩码、深度换算；安装 `opencv-contrib-python` 后可开启 WLS 滤波。
- **点云**：深度图反投影为带 RGB 颜色的点云，支持步长降采样、体素降采样、深度范围过滤，导出 ASCII / 二进制 PLY。
- **点击测距**：左目画面任意像素邻域取中值视差，换算为深度 Z、三维坐标 (X, Y, Z) 与到光心的直线距离（米）。
- **OpenCV 实时窗口**：左目 / 右目 / 深度伪彩三联显示，鼠标点击测距、切换配色、截图、录像。
- **Web 实时预览界面**：`MJPEG` 三路视频流 + JSON API，浏览器中点击画面测距、切换配色与最大深度、录制 MP4、下载快照；前端零外部依赖，可离线使用。
- **合成演示源**：内置 640×480 合成双目场景（1.6 m 纹理墙 + 0.6 m 摆动的彩色球），自带匹配的标定参数，没有相机也能完整跑通深度、测距、点云与 Web 预览。
- **Orbbec Astra 原生深度（可选）**：通过 OpenNI2 读取初代 Astra 的 640×480@30fps 深度流与已配准彩色流，**无需棋盘格标定、不做立体匹配**；`--source astra` 直接接入实时窗口、Web 预览、点击测距、点云与录像，界面自动切换为「彩色画面 + 深度图」两路视图。详见 [Astra 原生深度相机](#astra-原生深度相机可选)。
- **AI 深度模型（可选）**：
  - **Apple Depth Pro 2**（`--source mono --mono-model depthpro2-s/b/l/h`）：任意**单个** RGB 摄像头即可输出米制深度，自动估计焦距，Apple Silicon MPS 可用（M4 Pro 上 S 模型约 0.07–0.10 s/帧）；权重许可为 Apple AMLR（仅科研/非商业）。
  - **LingBot-Depth**（`--refine lingbot`）：对 Astra / 双摄 / demo / 单目 AI 的米制深度做补全与边缘增强（RGB + 原始深度 → 完整深度），面向玻璃、镜面、大面积空洞场景；默认使用当前公开的最新权重 v0.5（Apache-2.0）。
  - **Lotus**（`--source mono --mono-model lotus --align-model depthpro2-s`）：扩散式单目深度（**非 Apple 项目**），输出仿射不变深度，每帧用 Depth Pro 2 作度量锚点做最小二乘尺度对齐后得到米制深度。
- **科研评测与优化（v0.4）**：`2eyes bench` 以传感器原始深度为参考，在相同帧上对比各后端的 AbsRel / RMSE / δ1 / 中位误差 / 覆盖率 / 空洞补全 / 延迟并输出 JSON；异步增强让 `--refine lingbot` 保持约 29 fps 的预览帧率（旧版同步阻塞约 0.45 fps），增强失败不影响预览；RANSAC 对齐把 Lotus→Depth Pro 2 的尺度拟合中位误差从 7.3% 降到 5.5%（真实室内帧）；支持 `--lingbot-level`、`--lotus-res` 等速度/精度折中参数。详见 [docs/ai-depth-models.md](docs/ai-depth-models.md)。
- **路线测试台（v0.5）**：`2eyes lab` 启动一个专门的 Web 测试台（默认 `http://127.0.0.1:8740/lab`），左侧列出 10 条路线（6 条基础路线 + 4 条技术组合），后台线程加载并在同一进程内切换（旧路线自动关闭，帧号跨路线单调）；每条路线都可实时预览、点击测距、切换配色/量程、录像、快照；不可用路线给出具体原因（缺标定/缺依赖/未接相机等），加载中/运行中/启动失败有清晰状态与重试按钮。详见 [路线测试台](#路线测试台route-lab)。
- **可测试**：156 项 pytest 测试，覆盖标定求解、深度精度、点云、测距、管线、HTTP API、CLI、Astra 原生深度、AI 深度模型集成、bench 评测工具与路线测试台；GitHub Actions 在 Python 3.10 / 3.11 / 3.12 上运行。

## 系统架构

```mermaid
flowchart LR
    A[左目摄像头] --> C[StereoCameraSource<br/>双线程取帧 + 时间戳]
    B[右目摄像头] --> C
    C --> D[StereoRectifier<br/>去畸变 + 行对齐]
    D --> E[StereoDepth<br/>SGBM / BM → 视差 → 深度]
    E --> F[measure_pixel<br/>像素测距]
    E --> G[depth_to_pointcloud<br/>PLY 点云]
    E --> H[LivePipeline<br/>后台处理 + 最新帧缓存]
    H --> I[OpenCV 实时窗口<br/>viewer.py]
    H --> J[Web 预览<br/>server.py: MJPEG + JSON API]
    K[Calibration<br/>calibration.json] --> D
    K --> E
    K --> F
    N[Orbbec Astra<br/>OpenNI2 原生深度 + 彩色] --> H
    N -. 内参 focal 520 px .-> F
```

核心模块：

| 模块 | 职责 |
| --- | --- |
| `twoeyes.capture` | `CameraSource` / `StereoCameraSource`（真实双摄）、`DemoSource`（合成源） |
| `twoeyes.calibration` | 角点检测、`calibrate_from_corners` / `calibrate_from_images`、`Calibration` 数据类与 JSON 读写 |
| `twoeyes.rectify` | `StereoRectifier`：左右目重映射 |
| `twoeyes.depth` | `DepthConfig`、`StereoDepth`、`disparity_to_depth`、`colorize_depth` |
| `twoeyes.cloud` | `depth_to_pointcloud`、`PointCloud.write_ply` |
| `twoeyes.measure` | `measure_pixel` → `Measurement` |
| `twoeyes.pipeline` | `LivePipeline`：后台线程消费数据源，提供最新帧、测距、录像、点云与状态 |
| `twoeyes.viewer` | `run_viewer`：OpenCV 交互窗口 |
| `twoeyes.server` | `WebApp`、`TwoEyesHTTPServer`、`attach_pipeline_server`、`static/` 前端 |
| `twoeyes.demo` | `DemoScene`：合成双目场景 |
| `twoeyes.astra` | `AstraSource`：Orbbec Astra 原生深度源（OpenNI2，可选依赖 `openni`） |
| `twoeyes.foundation` | AI 深度模型：`DepthPro2Estimator`（Apple）、`LingBotRefiner`（Robbyant）、`LotusEstimator`（EnVision）、`MonocularSource`、`align_affine_to_metric` |
| `twoeyes.cli` | `2eyes` 命令行入口 |

## 安装

要求：Python ≥ 3.10，OpenCV ≥ 4.8，NumPy ≥ 1.24。

```bash
git clone https://github.com/tj0120/2eyes.git
cd 2eyes

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -e .                   # 仅运行
# 或安装开发/测试依赖：
pip install -e ".[dev]"
```

可选：

```bash
# WLS 视差滤波（--wls / use_wls=True）需要 contrib 模块
pip install -e ".[wls]"            # 即 opencv-contrib-python

# Orbbec Astra 初代原生深度相机（--source astra）需要 OpenNI 绑定；另需 OpenNI2 运行时，见下文
pip install -e ".[astra]"          # 即 openni==2.3.0

# AI 深度模型（均可选；LingBot 的 mdm 包需另行从 GitHub 安装，见下文「AI 深度模型」）
pip install -e ".[depthpro2]"      # Apple Depth Pro 2 代码（首次运行再下载权重 S≈190MB）
pip install -e ".[lotus]"          # Lotus 所需 diffusers / transformers / accelerate（另需克隆官方仓库）
pip install -e ".[lingbot]"        # LingBot-Depth 基础依赖（torch、huggingface_hub）
```

> 说明：`opencv-python` 自带 GUI，可弹出实时窗口；服务器环境只需 `pip install opencv-python-headless` 并可用 `2eyes serve`、`2eyes depth` 与全部库功能（实时窗口不可用，请用 Web 预览）。

## 快速开始（无需硬件）

```bash
# 方式一：Web 实时预览（无需标定文件，自动使用内置合成标定）
2eyes serve --source demo
# 浏览器打开 http://127.0.0.1:8737/ ，点击左目画面任意位置测距：
#   彩色球 ≈ 0.60 m，背景墙 ≈ 1.60 m（Z 约 1.6 m，斜向距离更大）

# 方式二：OpenCV 实时窗口
2eyes run --source demo

# 方式三：离线跑一遍 Python API 示例（输出深度图 + PLY 点云）
python examples/demo_depth.py out
```

演示场景中球在 0.6 m、墙在 1.6 m，深度图的有效像素比例约 87%，可以直接核对测距是否准确。

## 真实双摄：四步跑通

### 1. 找到两个摄像头

```bash
2eyes devices
```

输出示例：

```
索引    分辨率        帧率    后端
0       1280×720      30.0    AVFOUNDATION
1       1280×720      30.0    AVFOUNDATION
```

- 建议使用**两个同型号** UVC 摄像头（同分辨率、同视野更利于标定）。
- USB 带宽不足导致高分辨率掉帧时，加 `--fourcc MJPG`：`2eyes calibrate --live --left 0 --right 1 --fourcc MJPG`。
- macOS 首次访问摄像头需在「系统设置 → 隐私与安全性 → 相机」中授权终端；Linux 使用 `v4l2`，Windows 使用 `dshow`/`msmf`（可用 `--backend` 指定）。

### 2. 打印棋盘格

- 默认 `--pattern 9x6` 指**内角点数**：9 列 × 6 行内角点，对应 **10 × 7 个方格**的棋盘格。
- 打印后**实际测量**方格边长（例如 25 mm），换算成米传入 `--square`（默认 `0.025`）。
- 把棋盘格贴在平整硬板上，避免弯曲。

### 3. 标定

**实时标定（推荐）**：

```bash
2eyes calibrate --live --left 0 --right 1 --pattern 9x6 --square 0.025 --samples 20 -o calibration.json
```

- 把棋盘格完整举在左右目共同视野内，识别成功时画面上方的提示会变绿，按 **空格** 采集一对图像。
- 多次变换棋盘格的位置、距离与倾斜角度，尽量让棋盘格出现在画面不同区域（四角也要覆盖），建议采集 **15~25 对**。
- 采集过程中保持棋盘格静止、清晰；按 **Enter** 提前用已采集的图像完成标定，按 **Esc/q** 取消。

**离线标定**（已有左右目图像目录，文件名排序后一一对应）：

```bash
2eyes calibrate --left-dir captures/left --right-dir captures/right --pattern 9x6 --square 0.025 -o calibration.json
```

标定完成后会打印质量指标并写出 `calibration.json`：

```
标定完成，已保存：calibration.json
  使用图像对：20/20
  图像尺寸：  640×480
  左目 RMS：  0.31 px      右目 RMS：0.28 px
  双目 RMS：  0.42 px      估计基线：60.1 mm
  校正焦距：  520.3 px
```

- 真实相机单目/双目重投影误差一般应 **< 1 px**，超过时工具会提示重新采集。
- `估计基线` 应与两个镜头中心的实际间距接近，可用于核对标定是否合理。
- 如果出现「基线方向 T[0] > 0」警告，说明左右目顺序填反了，请交换 `--left/--right` 后重新标定。
- 标定时的采集分辨率必须与后续运行时一致；若运行时尺寸不同，`StereoRectifier` 会自动缩放到标定尺寸。

### 4. 实时预览与测距

```bash
# OpenCV 窗口
2eyes run --left 0 --right 1 --calib calibration.json

# 或 Web 界面（浏览器打开 http://127.0.0.1:8737/）
2eyes serve --left 0 --right 1 --calib calibration.json
```

OpenCV 窗口快捷键与鼠标操作：

| 操作 | 功能 |
| --- | --- |
| 鼠标左键点击左目画面 | 测距（显示距离，单位 m） |
| `q` / `Esc` | 退出 |
| `c` | 循环切换深度伪彩色映射 |
| `d` | 显示 / 隐藏深度面板 |
| `s` | 截图保存 PNG 到 `snapshots/` |
| `r` | 开始 / 停止录像（MP4，保存到 `recordings/`） |

`run` 还支持 `--record out.mp4`（启动即自动录制）、`--no-depth`（只显示双目画面）、`--max-depth`、`--num-disparities`、`--block-size`、`--matcher bm`、`--wls`、`--colormap` 等参数。

## Astra 原生深度相机（可选）

> 适用于 **Orbbec Astra（初代）**：USB `2bc5:0401`，结构光深度相机（标签上的型号为 "Astra"）。
> 它不是双目相机——深度由相机内部计算，所以 **不需要棋盘格标定、不计算视差**，直接使用相机给出的米制深度图。

![2eyes Astra 原生深度模式](docs/astra-screenshot.png)

| 项目 | 说明 |
| --- | --- |
| 输入源 | `--source astra`（自动使用 `640×480 @ 30 fps` 深度 + 彩色流；无第二视角） |
| 测距 | 点击彩色画面任意像素，取邻域有效深度中值 → 深度 Z、X/Y 与直线距离；返回的 `disparity_px` 为 `null` |
| 点云 / 录像 / 快照 | 与双摄模式一致；`view=all` 快照为「彩色 + 深度」两联图 |
| 界面 | Web 模式标识变为 **Astra 原生深度**，隐藏「右目」面板与「视差」行；OpenCV 窗口显示 `COLOR + DEPTH` |
| 指示灯 | 该相机**未推流时不亮灯**，开始深度推流后才会亮（实测确认，不亮并不代表故障） |

### 1. 安装 Python 依赖

```bash
pip install -e ".[astra]"     # openni==2.3.0（OpenNI2 的 Python 绑定）
```

### 2. 准备 OpenNI2 运行时（只需一次）

- **Linux x64 / Windows x64**（本项目尚未在这些平台实测）：可安装 Orbbec 官方 OpenNI2 SDK，再用 `--openni-dist` 或 `ASTRA_OPENNI2_DIST` 指向含 `libOpenNI2.so` / `OpenNI2.dll` 的运行时目录。
- **macOS（Apple Silicon，M1–M4）**：Orbbec 官方 SDK v2 已不支持初代 Astra（传统 OpenNI 协议），可参考社区项目 [2urn/orbbec-astra-apple-silicon](https://github.com/2urn/orbbec-astra-apple-silicon) 的 OpenNI2 arm64 补丁与构建脚本自行编译（本机已验证可行）：

  ```bash
  # 1) 获取社区构建仓库（包含补丁 patches/openni2-apple-silicon-astra.patch 与 build.sh）
  git clone https://github.com/2urn/orbbec-astra-apple-silicon.git
  cd orbbec-astra-apple-silicon

  # 2) 构建 patched OpenNI2 arm64（需要 Xcode Command Line Tools；build.sh 会编译 libusb 与 OpenNI2）
  ./build.sh                        # 产物位于 ./dist/

  # 3) 把运行时放到 2eyes 默认查找目录
  mkdir -p ~/.local/share/2eyes/astra/openni2
  cp -R dist/. ~/.local/share/2eyes/astra/openni2/

  # 4) 回到 2eyes 仓库安装可选依赖
  cd /path/to/2eyes && pip install -e ".[astra]"
  ```

  运行时目录也可用 `--openni-dist /path/to/openni2` 或环境变量 `ASTRA_OPENNI2_DIST` 指定（优先于默认目录）。

### 3. 启动

```bash
# Web 实时预览（推荐）
2eyes serve --source astra
# 浏览器打开 http://127.0.0.1:8737/ ，状态显示「Astra 原生深度」，点击彩色画面测距

# OpenCV 实时窗口
2eyes run --source astra
```

### 4. 内参与精度说明

OpenNI2 不暴露该相机的出厂内参。2eyes 使用 `fx = fy = 520 px`、主点位于图像中心的典型值（深度已配准到彩色视角），可通过 `--astra-focal`（如 `--astra-focal 570`）或传入自定义的原生深度内参 JSON（`--calib my_intrinsics.json`，格式参考 `Calibration.for_native_depth(...).to_dict()`）调整。**深度 Z 与距离来自相机本身**；焦距只影响 X/Y 与点云的横向精度，在画面中心附近几乎无影响。

### 常见问题

| 现象 | 处理 |
| --- | --- |
| 插上相机灯不亮 | 先确认 USB 已识别（`ioreg` 中可见 `ASTRA` / `ORBBEC`，或在系统报告 → USB 中看到 `ORBBEC Depth Sensor`）；**灯只在推流开始后亮**，未启动驱动时不亮属正常 |
| `找不到 OpenNI2 运行时目录` | 用 `--openni-dist` 或 `ASTRA_OPENNI2_DIST` 指向含 `libOpenNI2.dylib`/`libOpenNI2.so` 的目录；确认已完成上面的构建 |
| `Astra 需要可选依赖 openni` | `pip install -e ".[astra]"` |
| `打开 Orbbec Astra 失败` | 确认相机未被其它程序（如 NiViewer / 社区查看器）占用；macOS 上试直接插电脑 USB 口而不是多级 Hub |
| `2eyes devices` 看不到它 | 正常：`devices` 只列出 UVC 摄像头，Astra 走 OpenNI 协议，无需出现在 AVFoundation 列表中 |

**限制**：只验证了初代 Astra（`2bc5:0401`）；Astra Pro / Mini 等其他 OpenNI 设备可能可用但未测试。不支持同时开启 IR 辅助流（原厂固件与深度流互斥），因此界面不显示「右目」。macOS 上依赖社区 OpenNI2 补丁；官方 SDK 仅提供 Windows / Linux / Android 旧版支持。

## AI 深度模型（Depth Pro 2 / LingBot-Depth / Lotus）

> 三者都是**可选**功能：没有安装对应依赖或权重时，2eyes 其它模式不受影响；模型权重不随本仓库分发，首次使用时自动下载。

| 模型 | 来源 | 类型 | 命令行 | 权重大小 | 许可 |
| --- | --- | --- | --- | --- | --- |
| **Apple Depth Pro 2** | [apple-aiml-research/ml-depth-pro-2](https://github.com/apple-aiml-research/ml-depth-pro-2) | 单目**度量**深度（RGB → 米 + 焦距估计） | `--source mono --mono-model depthpro2-s\|b\|l\|h` | S 97 MB + 焦距估计器 94 MB；H+ 3.5 GB | 代码/权重：Apple ML Research Model License（**仅科研/非商业**） |
| **LingBot-Depth** | [Robbyant/lingbot-depth](https://github.com/Robbyant/lingbot-depth) | **深度补全/增强**（RGB + 原始深度 → 米制深度） | `--refine lingbot`（可与 astra / camera / demo / mono 叠加） | v0.5：1.28 GB（公开的最新通用权重，Apache-2.0） | Apache-2.0 |
| **Lotus** | [EnVision-Research/Lotus](https://github.com/EnVision-Research/Lotus) | 扩散式单目深度（**仿射不变**，非度量） | `--source mono --mono-model lotus --align-model depthpro2-s` | 约 5.2 GB（SD2 结构） | Apache-2.0（**不是 Apple 的项目**） |

> 关于 **LingBot-Depth 2.0**：2026-07 发布的 LingBot-Depth 2.0（LingBot-Vision 编码器 + 1.5 亿 RGB-D 样本）目前只开源了技术报告与 LingBot-Vision 基座权重，**2.0 的深度检查点尚未公开发布**；HuggingFace 上公开可用的最新权重是 `lingbot-depth-pretrain-vitl-14-v0.5`（2026-02 修复版）。2eyes 使用与 2.0 相同的 `mdm` v2 推理接口，等 2.0 权重发布后可用 `--lingbot-model <HF仓库ID或本地 model.pt>` 直接切换，无需改代码。
> 关于 **LOTUS**：它是 HKUST(GZ) 等机构的扩散式深度模型，并非苹果开源项目；苹果开源的是 Depth Pro / Depth Pro 2。2eyes 将两者都接入：Depth Pro 2 提供米制深度，Lotus 输出经最小二乘 `1/Z ≈ a·pred + b`（a 可为负）对齐到锚点模型后才用于测距。

### 1. Apple Depth Pro 2：单摄像头 → 米制深度（无需标定）

```bash
pip install -e ".[depthpro2]"      # 等价于 pip install "git+https://github.com/apple-aiml-research/ml-depth-pro-2"

# 任意一个 RGB 摄像头（索引 0，可用 --left 指定），不需要棋盘格标定
2eyes serve --source mono --mono-model depthpro2-s          # 浏览器 http://127.0.0.1:8737/
2eyes run   --source mono --mono-model depthpro2-s          # OpenCV 窗口
```

- 模型自动估计焦距（`/api/status` 的 `focal_px`，Web 界面「焦距」），用于点云与斜向距离；**无需标定**。
- 权重自动下载：S 模型 `model.safetensors` 97 MB + 焦距估计器 94 MB（来自 HuggingFace / Apple CDN）。可用 `--left` 选择摄像头索引，`--width/--height/--fps` 等设置只影响采集。
- 设备优先级 CUDA > MPS > CPU（`--mono-model` 的预设 `depthpro2-s/b/l/h` 对应 24M / 97M / 334M / 872M 参数）；M4 Pro MPS 实测 S 模型约 **0.07–0.10 s/帧**。
- `--source mono` 在 Web/OpenCV 中显示为「单目深度 AI」：仅「单目深度（RGB）+ 深度图」两面板，隐藏右目与视差行；点击彩色画面即可测距。
- ⚠️ **许可证**：Depth Pro 2 的代码与权重适用 Apple Machine Learning Research Model License（**仅限非商业科研/学术用途**）；本项目仅以可选依赖方式调用，不分发权重。若需商用请改用其它后端或联系 Apple。

### 2. LingBot-Depth：深度补全 / 增强（Astra 最佳搭档）

```bash
# 1) 安装官方仓库（其 pyproject 固定 torch==2.6 与 CUDA-only 的 xformers，因此 --no-deps 安装）
git clone https://github.com/Robbyant/lingbot-depth.git
pip install --no-deps -e ./lingbot-depth          # 需要已安装 torch、huggingface_hub

# 2) 对已有米制深度做增强：Astra / 双摄 / demo / 单目 AI 均可
2eyes serve --source astra --refine lingbot                     # Astra 原生深度 + LingBot 补全
2eyes serve --left 0 --right 1 --calib calibration.json --refine lingbot
2eyes serve --source mono --mono-model depthpro2-s --refine lingbot
2eyes run   --source astra --refine lingbot
```

- 输入：RGB 彩色图 + 当前深度（米，0=空洞）+ 归一化相机内参；输出：补全、去噪、边缘更干净的米制深度（默认最大 8 m，`--max-depth` 可调）。**无需重新标定**；对 Astra 只需 OpenNI2 原始深度，对双摄先用 SGBM 得到原始深度再增强。
- 权重自动下载（默认 `robbyant/lingbot-depth-pretrain-vitl-14-v0.5`，1.28 GB）；`--lingbot-model` 可指定 HuggingFace 仓库 ID、本地 `model.pt` 或目录（例如未来 LingBot-Depth 2.0 权重、或稀疏深度特化的 `lingbot-depth-postrain-dc-vitl14`）。
- **MPS/CPU 兼容**：官方代码在“嵌套张量”注意力路径依赖 xFormers（仅 CUDA）。2eyes 自动以等价的 `enable_depth_mask=False` 路径调用，MPS 与 CPU 均可运行，无需安装 xFormers。
- 实测（M4 Pro，Astra 640×480）：原始深度有效 47.8%（玻璃窗、暗部等大片空洞）→ LingBot-Depth v0.5 补全后 **100% 有效**，表面连续；但 ViT-L 在 MPS 上较慢（约 **0.4 fps / 2–5 s 每帧**，受 `resolution_level` 与硬件影响，M4 Pro 上 level 3–9 约 2.7–5.6 s/帧）。需要实时帧率请使用 NVIDIA GPU，或仅对关键帧/离线数据运行增强。
- **异步增强（CLI 默认）**：`--refine lingbot` 在 `run`/`serve` 中会让采集与预览按采集帧率运行（实测约 **28.7 fps**），增强在独立线程处理最新一帧（旧请求自动丢弃、不积压），完成后再附加到后续帧；增强出错只写入 `status.refine_error`，不会中断预览。`/api/status` 新增 `refine_async`、`refined_frames`、`refine_error`。可用 `--lingbot-level 3~9` 调节速度/质量（MPS 上 level 5 约 3 s/帧）。
- 若环境设置了 `HF_HUB_OFFLINE=1` 或不可达的 `HF_ENDPOINT` 导致下载失败，请先 `unset HF_HUB_OFFLINE`（或配置 `HF_ENDPOINT=https://hf-mirror.com`）后重试；也可手动下载 `model.pt` 并用 `--lingbot-model /path/to/model.pt`。

### 3. Lotus：扩散式单目深度（仿射不变）+ 度量锚点

```bash
git clone https://github.com/EnVision-Research/Lotus.git    # 官方仓库（无 pip 包）
pip install torch torchvision diffusers transformers accelerate safetensors
pip install --no-deps -e /path/to/2eyes                     # 或设置 PYTHONPATH 指向 2eyes/src

# Lotus 输出仿射不变深度：自动用 Depth Pro 2-S 作为度量锚点做逐帧最小二乘对齐
2eyes serve --source mono --mono-model lotus --lotus-repo /path/to/Lotus --align-model depthpro2-s
# 也可用环境变量 LOTUS_REPO 指定仓库目录；--lotus-model 可换权重（默认 jingheya/lotus-depth-d-v1-0）
```

- 依赖版本提示：Lotus 官方 `pipeline.py` 基于 diffusers 0.28 / transformers 4.40 编写。已验证可用的组合为 **diffusers 0.35.2 + transformers 4.57.3 + accelerate 1.10.1 + tokenizers 0.22.2 + huggingface_hub 0.36.2**（在 torch 2.5.1 与工作区 torch 2.16 上均跑通；torch 2.5.1 在 conda 环境验证，torch 2.16 + hub 0.36.2 在工作区 venv 验证）。它与 Depth Pro 2（要求 torch ≥ 2.7、元数据要求 huggingface_hub ≥ 1.0）存在版本约束冲突：实测 hub 0.36.2 下两者仍可正常工作，但如遇依赖问题建议为 Lotus 使用独立环境；`--align-model` 的锚点模型需在同一进程中可用。本项目的 CI 不安装这些可选重依赖，Lotus 相关重型测试会自动跳过。
- MPS 兼容：Lotus 预处理里的双线性抗锯齿上采样在部分 torch 版本的 MPS 上未实现；`twoeyes.foundation` 会自动设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`，失败时回退 CPU 重试。
- 实测（M4 Pro MPS + torch 2.5.1）：首次约 13 s，之后约 **4–7 s/帧**（640×480）；对齐使用 RANSAC（10% 深度相对残差内点 + 内点最小二乘精修），在同一室内帧上把中位相对误差从普通最小二乘的 **7.3%** 降到 **5.5%**（远处玻璃窗低估更明显）。`--lotus-res 384` 可降低处理分辨率换取速度。
- 若不提供度量锚点（`--align-model none`），Lotus 无法给出米制测距，2eyes 会直接给出明确报错。

### 4. 状态字段与接口变化

`/api/status` 新增：`model`（单目模型名，如 `depthpro2-s`、`lotus + depthpro2-s`）、`refiner`（`lingbot` 或 `null`）、`refiner_model`（如 `lingbot-depth-pretrain-vitl-14-v0.5`），以及 v0.4 的 `refine_async`、`refined_frames`、`refine_error`。单目模式 `source` 与 `mode` 为 `"mono"`、`native_depth: true`、`baseline_m: null`、`calibrated: true`（内参由模型焦距动态更新）；`/api/measure` 直接基于米制深度图计算。

### 5. 科研评测与实测摘要（v0.4）

```bash
# 采集 8 帧 Astra 参考数据（含彩色画面，请勿提交到公开仓库），然后评测多个后端
2eyes bench --capture 8 --data /tmp/2eyes-eval \
  --models raw,depthpro2-s,depthpro2-b,lingbot,lingbot+depthpro2-s --json /tmp/bench.json

# Lotus 需在能同时导入 depth_pro_2 的环境中运行；或用 --lotus-repo 指定官方仓库
2eyes bench --data /tmp/2eyes-eval --models lotus+depthpro2-s --lotus-repo /path/to/Lotus
```

本机实测摘要（Apple M4 Pro / MPS，8 帧真实 Astra 室内场景，参考=Astra 原始深度，有效 0.3–8 m）：

| 后端 | 延迟均值 | AbsRel | δ1 | 中位相对误差 | 预测覆盖 | 参考空洞处预测有效 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| depthpro2-s | 72 ms | 0.272 | 0.330 | 23.1% | 99.1% | 98.4% |
| depthpro2-b | 141 ms | 0.212 | 0.529 | 19.1% | 98.5% | 97.2% |
| lingbot（增强 Astra） | 2123 ms | 0.036 | 0.972 | 1.1% | 100.0% | 100.0% |
| lingbot+depthpro2-s | 2223 ms | 0.275 | 0.314 | 23.4% | 99.1% | 98.3% |
| lotus+depthpro2-s（对齐） | ~5.5 s + 72 ms | 0.270 | 0.387 | 22.6% | 94.0% | 93.9% |

> 参考深度是传感器测量而非真值（近景 <0.6 m、玻璃/远窗无效），精度差异包含传感器系统误差；LingBot 的“精度”高是因为它被引导贴合输入 Astra 深度。完整的指标定义、解读、优化细节与后续研究方向见 **[docs/ai-depth-models.md](docs/ai-depth-models.md)**。

## 路线测试台（Route Lab）

![2eyes 路线测试台](docs/lab-screenshot.png)

```bash
2eyes lab                         # 打开 http://127.0.0.1:8740/lab
2eyes lab --mono-input demo       # 没有 Astra/UVC 时，单目路线用合成演示 RGB 输入
2eyes lab --port 9000 --lingbot-level 5 --mono-input astra-color
```

在页面左侧选择路线即可启动测试（同一时刻只运行一条，切换时旧路线自动停止并在后台加载新路线）：

| 分组 | 路线 id | 名称 | 需要的条件 |
| --- | --- | --- | --- |
| 基础路线 | `demo` | 演示双目 SGBM | 无硬件（合成场景） |
| 基础路线 | `stereo` | 双 USB 双目 SGBM | 2 个 UVC 摄像头 + `calibration.json` |
| 基础路线 | `astra` | Astra 原生深度 | Orbbec Astra + `openni` + OpenNI2 运行时 |
| 基础路线 | `depthpro2-s` / `depthpro2-b` | Depth Pro 2-S / 2-B 单目 | `depth_pro_2`（权重首次自动下载） |
| 基础路线 | `lotus+depthpro2-s` | Lotus + Depth Pro 2-S 尺度对齐 | diffusers/transformers/accelerate + Lotus 仓库与权重 + Depth Pro 2-S 锚点 |
| 技术组合 | `astra+lingbot` | Astra + LingBot-Depth 补全 | Astra + `mdm` + LingBot 权重 |
| 技术组合 | `stereo+lingbot` | 双 USB SGBM + LingBot-Depth | 标定文件 + 2 个 UVC 摄像头 + `mdm` |
| 技术组合 | `depthpro2-s+lingbot` / `depthpro2-b+lingbot` | Depth Pro 2-S/B + LingBot-Depth | `depth_pro_2` + `mdm` + 权重 |

- **单目路线的 RGB 输入**（`--mono-input`）：默认 `auto` —— 若 Astra 运行时可用则用 **Astra 彩色画面**（不受 macOS UVC 相机权限影响），否则用 UVC 摄像头；也可显式指定 `camera`（`--mono-camera N` 选索引）、`astra-color` 或 `demo`（合成演示画面，用于无硬件测试）。当前输入显示在侧栏「单目输入」。
- **状态与错误**：加载中显示已等待时间与首次下载权重提示；路线启动失败（如相机未连接、模型加载失败、缺依赖）在顶部横幅给出完整错误，可点「重启路线」重试；运行中若增强线程出错，预览继续使用原始深度并显示警告。视频流跨路线切换保持连接，进入运行态时前端自动重连。
- **不可用路线**：在侧栏置灰并显示原因（例如「需要棋盘格标定」「缺少 diffusers, transformers, accelerate」）；满足条件后重启 `2eyes lab` 即可变为可用。
- **性能提示**：`depthpro2-s+lingbot` 这类组合需要两个模型共用同一块 GPU（MPS）：增强线程运行时 DP2 推理会被抢占，预览帧率会明显下降（实测可降到约 0.5 fps）；`astra+lingbot`（主循环不占 GPU）可保持约 29 fps 预览、增强按模型速率（约 2–5 s/帧）异步刷新。Lotus 首次加载约 15–18 s，之后约 4 s/帧。
- 相关参数：`--host/--port`（默认 8740）、`--left/--right/--calib`（双 USB 路线）、`--width/--height/--fps/--fourcc`、`--openni-dist`、`--lingbot-model/--lingbot-level`、`--lotus-repo/--lotus-model`、`--mono-input/--mono-camera`、`--max-depth`、`--record-dir/--jpeg-quality`、`--verbose`。
- 定量评测（各路线在同一参考数据上的 AbsRel/RMSE/δ1/延迟）仍用 `2eyes bench`，见上文与 [docs/ai-depth-models.md](docs/ai-depth-models.md)。

## 命令行参考

```
2eyes [--version] <命令> [选项]

命令：
  devices     列出本机可用摄像头
  calibrate   棋盘格标定（实时采集或离线图像目录）
  run         OpenCV 实时窗口（双目 + 深度 + 点击测距 + 录像）
  serve       Web 实时预览界面（MJPEG + 点击测距 + 录像/快照 API）
  depth       离线处理一对已标定图像：输出深度伪彩图与 PLY 点云
  bench       AI 深度模型评测：精度 / 覆盖率 / 延迟（--data 目录或 --capture 现场采集）
  lab         路线测试台（Web）：逐一切换测试全部深度路线与技术组合（默认 http://127.0.0.1:8740/lab）
```

常用参数（`run` 与 `serve` 共用）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--source {camera,demo,astra,mono}` | `camera` | 双 USB 摄像头 / 合成演示场景 / Orbbec Astra 原生深度 / 单摄像头 + AI 单目深度 |
| `--left N` / `--right N` | `0` / `1` | 左右目摄像头索引 |
| `--calib PATH` | 自动 | `camera` 默认查找 `./calibration.json`；`demo` 默认使用内置合成标定 |
| `--width` / `--height` / `--fps` | 640 / 480 / 30 | 采集（或演示）分辨率与帧率 |
| `--fourcc` / `--backend` | 无 | 像素格式（如 `MJPG`）与采集后端（`avfoundation`/`v4l2`/`dshow` 等） |
| `--matcher {sgbm,bm}` | `sgbm` | 立体匹配算法 |
| `--num-disparities N` | 64 | 视差搜索范围（16 的倍数），越大越能测近处、越慢 |
| `--block-size N` | 9 | 匹配块大小（奇数），越大越平滑但细节越少 |
| `--max-depth M` | 5.0 | 最大测距距离 / 深度图量程（米） |
| `--min-depth M` | 0.05 | 点云最小深度（米） |
| `--colormap NAME` | `turbo` | `turbo/viridis/plasma/inferno/jet/magma/rainbow/hot` |
| `--wls` | 关 | WLS 视差滤波（需 `opencv-contrib-python`） |
| `--no-depth` | 关 | 关闭深度计算，仅显示双目视频 |
| `--demo-fps` / `--demo-focal` / `--demo-baseline` | 24 / 520 / 0.06 | 合成场景帧率、焦距（px）、基线（m） |
| `--openni-dist DIR` | 自动 | Astra 的 OpenNI2 运行时目录（`$ASTRA_OPENNI2_DIST` → `~/.local/share/2eyes/astra/openni2`） |
| `--astra-focal PX` | 520 | Astra 配准后相机的焦距（像素），影响点云 / 斜向距离 |
| `--mono-model NAME` | `depthpro2-s` | 单目模型：`depthpro2-s/b/l/h`（Apple Depth Pro 2）或 `lotus` |
| `--align-model NAME` | `depthpro2-s` | 仿射模型（Lotus）的度量锚点模型；`none` 禁用（Lotus 将报错） |
| `--lotus-repo DIR` / `--lotus-model ID` | 环境变量 `LOTUS_REPO` / `jingheya/lotus-depth-d-v1-0` | Lotus 官方仓库目录与权重 |
| `--refine {none,lingbot}` | `none` | 深度增强模型：`lingbot` 启用 LingBot-Depth 补全/细化 |
| `--lingbot-model PATH_OR_ID` | `robbyant/lingbot-depth-pretrain-vitl-14-v0.5` | LingBot-Depth 权重（HF 仓库 ID、本地 model.pt 或目录；2.0 权重发布后可指向它） |
| `--lingbot-level 3..9` | `9` | LingBot-Depth 分辨率等级，越低越快（MPS 建议 5 左右） |
| `--lotus-res N` | `0`（自动约 768） | Lotus 处理分辨率，如 `384` 更快、细节略降 |

`bench` 选项：`--data DIR`、`--capture N`、`--models a,b,c`、`--anchor`、`--max-frames`、`--focal`、`--min-depth`、`--max-depth`、`--json OUT`、`--no-warmup`。

`serve` 额外参数：`--host`（默认 `127.0.0.1`）、`--port`（默认 `8737`）、`--record-dir`（默认 `recordings`）、`--jpeg-quality`（30~95，默认 80）、`--verbose`。

`depth` 额外参数：`--left` / `--right`（必填图像路径）、`--calib`、`--out-dir`（默认 `out`）、`--ply`、`--stride`（点云步长，默认 1）、`--voxel`（体素边长，默认 0 关闭）、`--binary-ply`、`--measure U,V`。

## Web 界面与 HTTP API

`2eyes serve` 默认只监听 `127.0.0.1`，包含三路 MJPEG 实时流：

- `/stream/left`、`/stream/right`：校正后的左右目彩色画面
- `/stream/depth`：深度伪彩图（无效像素为黑色；未标定时为占位图）

页面功能：点击左目画面测距（显示距离、视差、深度、三维坐标、采样点数与像素坐标）、切换深度伪彩映射、调整最大深度、开始/停止 MP4 录像、下载单路或三合一快照；状态栏实时显示模式（演示/已标定/未标定）、FPS、分辨率、基线；断流 2 秒后自动重连，服务不可达时显示离线状态并持续重试。

HTTP API：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 单页前端 |
| `GET` | `/static/<file>` | 前端静态资源（`index.html` / `style.css` / `app.js`） |
| `GET` | `/stream/left\|right\|depth` | `multipart/x-mixed-replace` MJPEG 流 |
| `GET` | `/api/status` | 运行状态：`mode`、`calibrated`、`depth_enabled`、`width`、`height`、`fps`、`baseline_m`、`focal_px`、`max_depth_m`、`colormap`、`sync_ms`、`recording`、`record_path`、`frames`、`uptime_s`、`error`、`version` |
| `GET` | `/api/measure?u=320&v=240` | 左目校正图像素测距；返回 `valid`、`distance_m`、`depth_m`、`disparity_px`、`point{x,y,z}`、`samples`、`reason`（无效原因：`out_of_range` / `no_disparity` / `too_far`）、`error` |
| `POST` | `/api/settings` | JSON：`{"colormap": "viridis"}` 和/或 `{"max_depth_m": 4.0}`，立即生效 |
| `POST` | `/api/record` | JSON：`{"action": "start"}` / `{"action": "stop"}`；返回 `recording`、`path`、`elapsed_s` |
| `GET` | `/api/snapshot?view=left\|right\|depth\|all` | 下载 JPEG 快照（`all` 为左/右/深度三联图） |
| `GET` | `/healthz` | 健康检查 |

示例：

```bash
curl -s http://127.0.0.1:8737/api/status
curl -s "http://127.0.0.1:8737/api/measure?u=120&v=80"
curl -s -X POST http://127.0.0.1:8737/api/settings -H 'Content-Type: application/json' -d '{"colormap":"viridis","max_depth_m":3.0}'
curl -s -X POST http://127.0.0.1:8737/api/record -H 'Content-Type: application/json' -d '{"action":"start"}'
curl -s -o snap.jpg "http://127.0.0.1:8737/api/snapshot?view=all"
```

> ⚠️ 服务**没有鉴权**。默认绑定 `127.0.0.1` 仅本机可用；如确需局域网访问，请用 `--host 0.0.0.0` 并自行确认网络环境可信，切勿直接暴露到公网。

> `--source astra` 时：`/api/status` 的 `source` 与 `mode` 为 `"astra"`、`native_depth: true`、`baseline_m: null`、`calibrated: true`；`/api/measure` 直接读取相机深度（`disparity_px` 为 `null`）；`/api/snapshot?view=all` 为「彩色 + 深度」两联图（1280×480）；`/stream/right` 返回占位图，前端会自动隐藏右目面板。
> `--source mono` 时：`source` 与 `mode` 为 `"mono"`，`model` 为单目模型名，`focal_px` 随模型焦距估计更新；界面模式为「单目深度 AI」，同样是「彩色 + 深度」两面板。启用 `--refine lingbot` 时状态额外包含 `refiner: "lingbot"` 与 `refiner_model`；双摄/演示模式下增强后的深度测距仍可用（`disparity_px` 为 `null`）。

![2eyes 单目深度 AI 模式（Apple Depth Pro 2-S）](docs/mono-screenshot.png)

## 离线处理图像对

```bash
2eyes depth --left left.png --right right.png --calib calibration.json \
    --out-dir out --colormap turbo --max-depth 5.0 --stride 2 --measure 320,240
```

输出：

- `out/depth.png`：深度伪彩图（近处暖色、远处冷色，无效像素黑色）
- `out/pointcloud.ply`：带 RGB 颜色的点云，可用 MeshLab、CloudCompare、Open3D 等查看
- 终端打印有效像素比例、中值深度、耗时与点云点数；带 `--measure U,V` 时额外输出该像素的测距 JSON

左右图像应为**同一分辨率、大致行对齐**的原始（或已校正）图像；工具会按标定参数自动校正后再计算深度。

## 原理与调参

### 深度公式

```
depth = f_x × B / d
```

- `f_x`：校正后左目焦距（像素），取自 `P1[0,0]`
- `B`：基线（米），`‖T‖`
- `d`：左目到右目的水平视差（像素）

由 `stereoRectify` 得到投影矩阵 `P1/P2` 与重投影矩阵 `Q`，`X = (u - c_x)·Z / f_x`、`Y = (v - c_y)·Z / f_y`、`Z` 为深度。测距结果给出的 `distance_m = √(X² + Y² + Z²)` 是目标到相机光心的直线距离，因此大于 `Z`（画面边缘尤其明显）。

> `--source astra`（原生深度相机）不经过上述视差公式：`Z` 直接取自相机深度流，`X/Y` 用内参 `P1` 反算；因此不存在 `--num-disparities`、`--block-size`、WLS 等立体匹配参数的影响。

### 视差误差 → 深度误差

一像素视差误差对应的深度误差约为 `ΔZ ≈ Z² / (f_x · B)`。例如 `f=520 px`、`B=60 mm`：

| 目标深度 | 1 px 视差误差约合深度误差 |
| --- | --- |
| 0.6 m | 1.2 cm |
| 1.6 m | 8.4 cm |
| 3.0 m | 29 cm |
| 5.0 m | 80 cm |

因此：**基线越大、焦距越长、目标越近，测距越准**；小基线双摄在 3 m 以外误差迅速增大。

### 可测范围与 `num_disparities`

- 最近可测深度约 `f_x × B / (num_disparities - 1)`；默认 `num_disparities=64`、`f=520`、`B=0.06 m` 时约 **0.5 m**，想让近处物体可测就加大该值（16 的倍数，同时变慢）。
- 最远距离由 `--max-depth` 限制（默认 5 m，也是深度图 / 测距 / 点云的截断距离）。
- SGBM 输出结果中最左侧约 `num_disparities` 列像素视差为 0（无效），属于正常现象。

### 提高深度质量的建议

| 问题 | 建议 |
| --- | --- |
| 弱纹理 / 白墙 / 天空出现空洞 | 增加纹理或补光；调小 `uniqueness_ratio`；适当增大 `block_size`（如 11~15） |
| 噪声点多 | 增大 `speckle_window_size`（默认 100）、开启 `median_blur`（默认 5）；或启用 `--wls`（需 contrib） |
| 近处物体缺失 | 增大 `--num-disparities`（如 96 / 128） |
| 帧率太低 | 降低分辨率、减小 `num_disparities` / `block_size`；使用 `--fourcc MJPG`；关闭 WLS |
| 视差整体偏小/偏大、测距明显不对 | 重新标定；确认左右目索引没有接反；确认运行时分辨率与标定一致 |

`DepthConfig` 还提供 `min_disparity`、`disp12_max_diff`（左右一致性检查）、`pre_filter_cap`、`p1_scale`/`p2_scale`、`min_valid_disparity` 等高级参数，可在 Python 中直接构造。

## Python API

```python
from twoeyes.calibration import Calibration
from twoeyes.rectify import StereoRectifier
from twoeyes.depth import StereoDepth, DepthConfig, colorize_depth
from twoeyes.measure import measure_pixel
from twoeyes.cloud import depth_to_pointcloud

calib = Calibration.load("calibration.json")
left_r, right_r = StereoRectifier(calib).rectify(left_bgr, right_bgr)

engine = StereoDepth(calib, DepthConfig(num_disparities=64, block_size=9, max_depth_m=5.0))
result = engine.compute(left_r, right_r)          # DepthResult: disparity / depth / valid
print(result.stats())                             # 有效比例、最小/中值/最大深度

m = measure_pixel(result, calib, 320, 240)        # 像素测距
print(m.distance_m, m.point_m, m.disparity_px)

cloud = depth_to_pointcloud(result, left_r, calib, stride=2, voxel_size_m=0.01)
cloud.write_ply("cloud.ply")
```

实时管线：

```python
from twoeyes.capture import CameraConfig, StereoCameraSource
from twoeyes.pipeline import LivePipeline
from twoeyes.viewer import run_viewer

source = StereoCameraSource(0, 1, CameraConfig(width=640, height=480, fourcc="MJPG"))
pipeline = LivePipeline(source, Calibration.load("calibration.json"))
run_viewer(pipeline)                              # 或自行 pipeline.start() 后调用 latest()/measure()
```

原生深度相机（Orbbec Astra）：

```python
from twoeyes.astra import AstraSource
from twoeyes.pipeline import LivePipeline
from twoeyes.depth import DepthConfig

source = AstraSource()                       # 默认查找 ~/.local/share/2eyes/astra/openni2
pipeline = LivePipeline(source, None, DepthConfig(max_depth_m=5.0))   # 自动使用 source.calibration
pipeline.start()
frame = pipeline.wait_next(None, timeout=5)  # frame.left=彩色, frame.depth=原生深度(米)
print(pipeline.status()["mode"])             # "astra"
print(pipeline.measure(320, 240).distance_m) # 米
pipeline.close()
```

AI 深度模型（可选依赖）：

```python
from twoeyes.foundation import DepthPro2Estimator, LingBotRefiner, LotusEstimator, MonocularSource

# 单目：任意一个摄像头 → 米制深度（MonocularSource 也接受已有的 CameraSource 或假相机用于测试）
est = DepthPro2Estimator("depthpro2-s").load()
pred = est.predict(color_bgr)          # pred.depth: (H,W) 米；pred.focal_px: 自动估计的焦距
with MonocularSource(camera_index=0, model="depthpro2-s") as ...   # 或直接交给 LivePipeline(source, None)

# 深度增强：对任一已有米制深度做补全
refiner = LingBotRefiner().load()
refined_m = refiner.refine(color_bgr, raw_depth_m, calibration)     # 0=空洞，返回米制深度

# Lotus：仿射深度 + Depth Pro 2 尺度锚点（MonocularSource 自动逐帧对齐）
src = MonocularSource(camera_index=0, model="lotus", model_kwargs={"lotus_repo": "/path/to/Lotus"},
                      align_model="depthpro2-s")
```

更多示例见 [`examples/demo_depth.py`](examples/demo_depth.py) 与 [`examples/live_dual_camera.py`](examples/live_dual_camera.py)。

## 项目结构

```
2eyes/
├── src/twoeyes/
│   ├── calibration.py    # 标定：角点检测、内参/外参/校正参数、JSON 序列化
│   ├── capture.py        # 摄像头线程采集、双摄数据源、合成演示源工厂
│   ├── rectify.py        # 立体校正（重映射）
│   ├── depth.py          # SGBM/BM 立体匹配、深度换算、伪彩色
│   ├── cloud.py          # 点云重建与 PLY 导出
│   ├── measure.py        # 像素测距
│   ├── pipeline.py       # LivePipeline：后台处理、录像、点云、状态
│   ├── viewer.py         # OpenCV 实时窗口
│   ├── server.py         # Web 服务（标准库 http.server + MJPEG + JSON API）
│   ├── demo.py           # 合成双目演示场景与内置标定
│   ├── astra.py          # Orbbec Astra 原生深度源（OpenNI2，可选）
│   ├── foundation.py     # AI 深度模型：Depth Pro 2 / LingBot-Depth / Lotus + 单目数据源
│   ├── benchmark.py      # AI 深度模型评测（指标、数据集采集、run_benchmark）
│   ├── lab.py            # 路线测试台：路线注册表、RouteLab 切换/代理、单目 RGB 输入适配
│   ├── cli.py            # 2eyes 命令行
│   ├── errors.py         # 异常类型
│   └── static/           # Web 前端（index.html/style.css/app.js 主工作台 + lab.html/lab.css/lab.js 测试台）
├── tests/                # 156 项 pytest 测试
├── examples/             # 可运行示例
├── docs/screenshot.png   # Web 界面截图（双摄 / 演示模式）
├── docs/astra-screenshot.png  # Web 界面截图（Astra 原生深度模式）
├── docs/mono-screenshot.png   # Web 界面截图（单目深度 AI：Apple Depth Pro 2-S）
├── docs/ai-depth-models.md    # 科研笔记：AI 模型原理、实测数据、优化记录与复现
├── docs/lab-screenshot.png    # 路线测试台（/lab）截图
├── .github/workflows/    # GitHub Actions CI
├── pyproject.toml
├── LICENSE               # MIT
├── CONTRIBUTING.md
├── README.en.md
└── README.md
```

## 测试与开发

```bash
pip install -e ".[dev]"
pytest -q
```

- 测试全部使用合成数据与随机端口上的本地 HTTP 服务，**不需要真实摄像头**。
- 覆盖内容：合成棋盘格检测与标定精度（基线误差 < 2 mm）、SGBM/BM 恒定视差平面精度、demo 场景深度（球 0.6 m / 墙 1.6 m）、点云过滤与 PLY 格式、测距与无效原因、管线录像/设置/错误处理、HTTP API 与 MJPEG 流、CLI 端到端；Astra 原生深度模式（内参、原生深度测距、合成原生帧管线与 Web API、OpenNI2 路径解析、缺依赖报错）。
- 真实 Astra 硬件的烟测（`test_real_astra_smoke`）在缺少 `openni` 绑定、OpenNI2 运行时或相机时自动跳过，因此 CI 与无硬件环境不受影响。
- AI 深度模型（`tests/test_foundation.py`）：仿射尺度对齐（含 RANSAC 离群值鲁棒性）、模型工厂、缺依赖报错、假估计器 + 假相机的单目源（含 Lotus 对齐路径）、管线 `mono` 源与 LingBot 增强（原生/立体/异步三种管线、增强失败隔离）、CLI 参数；真实模型烟测（Depth Pro 2 / LingBot / Lotus）在缺少依赖、权重或环境时自动跳过。
- 评测工具（`tests/test_benchmark.py`）：指标计算、数据集读写、`run_benchmark`（raw/未知后端/缺依赖）、假源采集、`2eyes bench` CLI 与 JSON 输出。
- 路线测试台（`tests/test_lab.py`）：默认路线表与可用性、单目输入解析、假路线的加载/切换/失败/恢复与代理接口、跨路线帧号单调、`/lab` 页面与 `/api/lab/*` 端点（真实端口）、缺失端点、DemoColorCamera / 原生深度源作为单目 RGB 输入。
- 本机实测 154 passed + 2 skipped（共 156 项；跳过的是未连接 Astra 的真实硬件烟测，以及需要 `LOTUS_REPO` 环境变量的 Lotus 重型烟测——该测试已在设置 `LOTUS_REPO=~/.local/share/2eyes/ai/Lotus` 后单独运行通过，约 54 s）。
- `.github/workflows/ci.yml` 在 Python 3.10 / 3.11 / 3.12 上运行 `pytest -q`（使用 `opencv-python-headless`）。

欢迎参与贡献，请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 已知限制

- **不是硬件同步**：两个普通 UVC 摄像头各自独立取帧，动态物体或快速运动时两目时间差会造成深度误差；状态接口会报告 `sync_ms` 供参考。需要严格同步时请使用支持硬件同步的双目模组。
- 深度质量受纹理、光照、反光、遮挡与基线限制；弱纹理区域会出现空洞，边缘存在飞点（可使用 `--wls` 改善）。
- 未标定时无法测距/生成点云（`run`/`serve` 会提示先标定）；`--source demo` 使用合成标定，仅用于体验与测试。
- WLS 滤波需要 `opencv-contrib-python`，未安装时启用 `--wls` 会给出明确报错。
- Astra 原生深度模式（`--source astra`）只验证了初代 Orbbec Astra（`2bc5:0401`）；依赖可选的 `openni` 绑定与 OpenNI2 运行时，Apple Silicon macOS 需自行编译社区 OpenNI2 arm64 补丁版本；内置相机内参为典型值（`fx=520 px`），需要精确点云时请用 `--astra-focal` 或自定义内参 JSON；不支持与其 IR 流同时使用。
- AI 深度模型：权重与依赖均不随仓库分发，首次使用需联网下载（离线环境请预先准备缓存或本地权重）；**Depth Pro 2 的代码与权重为 Apple 科研用途许可（非商用）**；LingBot-Depth 重量级（MPS 上约 0.4 fps，CUDA 推荐），且 **2.0 权重截至 2026-12 尚未公开发布**，当前接入的是公开的 v0.5 权重；Lotus 不是 Apple 模型、依赖较旧/特定版本的 diffusers 与 transformers，且必须借助度量锚点才能测距（远距离精度有限）；单目 AI 深度是估计值，不等同于标定双目的几何测量，精度随场景/模型变化。
- `twoeyes.foundation` 仅在 `load()` 时惰性导入 torch 等重依赖；`--source mono` 的 UVC 摄像头仍受系统相机权限（macOS TCC）限制。
- 路线测试台同时只运行一条路线（相机与显存互斥）；单目 + LingBot 组合在 MPS 上两个模型共用 GPU 会互相拖慢（预览可降至约 0.5 fps）；Lotus 路线首次加载约 15–18 s、推理约 4 s/帧；`stereo` / `stereo+lingbot` 需要先准备 `calibration.json` 与两个 UVC 摄像头。录制文件保存在 `--record-dir`（测试台默认为 `recordings`）。
- Web 服务无鉴权，仅适合本机或可信局域网使用。
- 项目处于 Alpha 阶段，API 与默认参数可能调整；暂不支持多相机阵列、SLAM、三维重建或目标检测。

## Roadmap

- [x] Orbbec Astra 初代原生深度源（OpenNI2，`--source astra`）
- [x] AI 深度模型：Apple Depth Pro 2 单目度量深度、LingBot-Depth 深度增强、Lotus 仿射深度 + 尺度对齐
- [ ] LingBot-Depth 2.0 权重发布后的一键切换与基准（接口已预留 `--lingbot-model`）
- [x] `2eyes bench` 评测工具、异步深度增强、RANSAC 稳健尺度对齐、可调参数（v0.4）
- [x] 路线测试台 `2eyes lab`：每条技术路线与技术组合的独立测试界面（v0.5）
- [ ] Depth Pro 2 `stream(mode="unbuffered")` 时序推理接入，提升视频/实时帧间一致性
- [ ] Depth Pro 2 输出与传感器度量尺度的逐帧对齐融合（稠密 + 度量一致性）
- [ ] 离线视频文件 / 视频对处理
- [ ] Web 界面增加点云预览（Three.js）
- [ ] WLS 之外更多视差后处理（引导滤波、置信度图）
- [ ] 自动采集姿态引导（覆盖度提示）
- [ ] 标定结果可视化（极线检查、重投影误差分布）
- [ ] 多语言 README 与更多示例（ROS 2 节点、Open3D 可视化）

## 许可证

本项目基于 [MIT License](LICENSE) 开源。使用 OpenCV、NumPy 等第三方库时请遵守其各自许可证。
