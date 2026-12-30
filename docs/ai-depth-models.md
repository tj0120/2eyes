# AI 深度模型技术笔记：原理、实测与优化（科研用）

本文记录 2eyes 中三个 AI 深度后端的原理要点、本机实测数据与已做的优化，便于科研复现与继续改进。
所有数字来自一台 **Apple M4 Pro / macOS 27**（PyTorch MPS），单场景 8 帧（Orbbec Astra 640×480 真实采集），
**不是**通用基准，仅供方向性参考。复现命令见文末。

## 1. 三个模型是什么

### 1.1 Apple Depth Pro 2（单目**度量**深度）

- 仓库：<https://github.com/apple-aiml-research/ml-depth-pro-2>；论文 arXiv:2611.26603；权重：`apple/DepthPro2-S/B/L/H`。
- 输入一帧普通 RGB，输出**每个像素的米制深度**（沿光轴的 Z）以及（未给焦距时自动估计的）焦距
  `focallength_px`。支持单图、整段视频（16 帧窗口 + 4 帧重叠）与实时流（`stream(mode="unbuffered")`，
  当前帧 + 之前 15 帧的时序注意力）。paper 的关键点：全分辨率锐利边缘、帧间稳定的度量深度、尺度随焦距
  变化（焦距估计错 10% → 深度整体偏 10%）、天空深度为无穷大（小模型可能是数公里，需要按最大深度截断）。
- 四档参数：S 24M（97 MB）、B 97M（386 MB）、L 334M（1.3 GB）、H+ 872M（3.5 GB），另共享焦距估计器
  （23.5M，94 MB）。CUDA / MPS 默认 bfloat16 autocast，CPU 为 fp32。权重许可：**Apple AMLR（仅科研/非商业）**。
- 2eyes 中的用法：`--source mono --mono-model depthpro2-s|b|l|h`（单摄像头、免标定；焦距自动更新内参）。
  目前逐帧调用 `model.infer()`（单图模式），**尚未接入**官方的 `stream(mode="unbuffered")` 时序路径——
  这是后续提升“帧间稳定性”的直接方向。

### 1.2 LingBot-Depth（深度补全 / 增强）

- 仓库：<https://github.com/Robbyant/lingbot-depth>；技术报告 arXiv:2601.17895；权重许可 Apache-2.0。
- 方法核心是 **Masked Depth Modeling**：ViT RGB-D 编码器（内部为 DINOv2 风格的 RGB/深度双流，注意力里做
  模态对齐）+ 解码器/头，输入 `RGB + 原始深度（米，0 表示空洞）+ 归一化相机内参`，输出补全后的**度量深度**
  与点云、掩码。训练数据 3M RGB-D（`robbyant/mdm_depth`），擅长玻璃、镜面、反光地面、大面积空洞。
- 版本现状：公开可用的最新权重是 **v0.5**（`robbyant/lingbot-depth-pretrain-vitl-14-v0.5`，1.28 GB，
  2026-02 修复版），另有权重 `lingbot-depth-postrain-dc-vitl14`（稀疏深度补全特化）。**LingBot-Depth 2.0**
  （2026-07 发布，换成 LingBot-Vision ViT-L/g 编码器 + 1.5 亿 RGB-D 样本，报告称大面积缺失场景 RMSE
  0.132→0.062，玻璃/镜面明显更好）目前**只开源了技术报告与 LingBot-Vision 主干权重**，2.0 深度权重尚未
  公开发布；2eyes 通过同一 `mdm` v2 接口接入 v0.5，`--lingbot-model` 可在 2.0 权重发布后直接指向其检查点。
- 官方代码在“嵌套张量”注意力路径依赖 xFormers（仅 CUDA），macOS/CPU 会直接报错 `xFormers is required for
  using nested tensors`。2eyes 用等价的 `enable_depth_mask=False` 路径调用（把 RGB 与深度 token 作为 batch
  拼接，注意力同样是块对角的，数学等价），因此 **MPS 与 CPU 均可用**，无需 xFormers。
- 性能（M4 Pro MPS，640×480 输入，ViT-L）：**约 0.4 fps（2–5 s/帧）**，`resolution_level` 3–9 实测
  约 2.7–5.6 s/帧（level 越低 token 数越少，质量略降）。官方建议 CUDA GPU。
- 2eyes 用法：`--refine lingbot`，可叠加在 `astra / camera / demo / mono` 的米制深度上；异步模式（见 §2.1）
  下预览保持采集帧率，深度图按模型速率刷新。

### 1.3 Lotus（扩散式单目深度，**非 Apple 项目**）

- 仓库：<https://github.com/EnVision-Research/Lotus>（HKUST(GZ)、Adelaide、Noah's Ark Lab）；论文
  arXiv:2409.18124；权重 `jingheya/lotus-depth-d-v1-0` 等，Apache-2.0。后续还有 Lotus-2（FLUX 基座，实验性）。
- 基于 Stable Diffusion 2 的 UNet/VAE，把扩散模型适配为稠密几何预测：回归模式（`LotusDPipeline`）用
  **单步**（`num_inference_steps=1`、`timesteps=[999]`）预测深度，附加 `task_emb = [sin, cos]` 任务嵌入。
  输出是**仿射不变**的（不是米制）：与视差 1/Z 成线性关系，但尺度和平移未知；官方需要与其它度量信息对齐。
- 依赖：`diffusers==0.28.0`、`transformers==4.40.1` 时代的代码；实测可用的较新组合为 **torch 2.5.1 +
  torchvision 0.20.1 + diffusers 0.35.2 + transformers 4.57.3 + accelerate 1.10.1**（Python 3.9）。
  与 Depth Pro 2（要求 torch ≥ 2.7）**有版本冲突**，建议独立环境；2eyes 的 `LotusEstimator` 需要
  `--lotus-repo` 指向官方仓库（其 `pipeline.py` 未被 pip 打包）。
- MPS 兼容：预处理的双线性抗锯齿上采样在部分 torch 版本的 MPS 上未实现；`twoeyes.foundation` 会在导入时
  设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`，失败时自动回退 CPU 再试。实测 M4 Pro：首帧约 13 s（含预热），
  之后约 **4–7 s/帧**（随热状态波动）。
- 2eyes 用法：`--source mono --mono-model lotus --lotus-repo PATH --align-model depthpro2-s`。每帧先用
  Depth Pro 2-S 估计米制深度作锚点，再把 Lotus 输出经稳健最小二乘对齐到该锚点（见 §2.2）。

## 2. 优化记录

### 2.1 异步深度增强（预览不再被慢模型拖住）

**问题**：旧实现中 `LivePipeline._process()` 同步调用 `refiner.refine()`，Astra 采集被阻塞在增强上：
实测真实 `--source astra --refine lingbot` 的状态接口只有 **0.45 fps**，画面约 2 s 才更新一帧。

**改动**：`LivePipeline(..., refine_async=True)`（CLI 启用 `--refine lingbot` 时默认开启）：

- 采集/校正/立体匹配/发布循环保持采集帧率；每帧把 `(彩色图, 原始深度, 内参)` 放入**单槽请求**（旧请求被新帧
  覆盖，永远处理最新画面，不积压队列）。
- 独立后台线程 `_refine_loop` 运行增强；完成后把结果存为最新的 `DepthResult` 并附加到后续帧
  （测量在拿到增强结果后自动改用米制深度；之前先用原始深度）。
- 增强异常只记录在 `status.refine_error`，不终止预览（深度回退为原始深度）。
- `/api/status` 新增 `refine_async`、`refined_frames`、`refine_error`。

**实测**（真实 Astra + LingBot v0.5，M4 Pro）：启动 6 s 后 `fps ≈ 25.8`，13 s 后 `fps ≈ 28.7`、已发布 212 帧、
后台 `refined_frames = 2`（LingBot 约 2–5 s 一帧）；对比旧实现 0.45 fps，**预览帧率提升约 60×**，深度图仍随
模型速率平滑刷新。单测覆盖：慢增强器不阻塞发布、结果随后附加、增强失败不影响预览。

> 注意：异步只解决“主循环不等增强”的问题，不解决 **GPU 争用**。若主路线本身也在 GPU/MPS 上推理
> （`depthpro2-s+lingbot`、`depthpro2-b+lingbot`），增强线程运行时主模型推理会被抢占——路线测试台实测
> `depthpro2-s+lingbot` 的预览在增强开始后可降到约 0.45 fps；而 `astra+lingbot` / `stereo+lingbot`
> 主循环是深度传感器/CPU SGBM，预览可保持约 29 fps。真机部署时可考虑把 LingBot 放到独立 GPU/降频运行，
> 或仅在关键帧触发增强。

### 2.2 稳健（RANSAC）仿射尺度对齐

**问题**：Lotus 等仿射模型的输出与 1/Z 线性相关但尺度/平移未知。普通最小二乘会被强反光、玻璃、天空、
运动边缘的离群像素带偏。

**改动**：`align_affine_to_metric(..., robust=True)` 改为：

1. 在（最多 3 万）有效样本上用 256 轮随机两点采样拟合直线 `1/Z ≈ a·s + b`（深度相对残差 < 10% 记为内点）；
2. 用最大内点集做最小二乘，并以内点再精修一次；
3. 返回 `info = {a, b, samples, inliers, iterations, robust}`。

**实测**：
- 真实室内帧（Lotus 输出对齐到 Depth Pro 2）：普通 OLS 的中位相对误差 **7.3%**（P90 23.0%），RANSAC 后
  **5.5%**（P90 23.4%），平均误差 10.1% → 9.4%；在 8 帧评测集上 Lotus+DP2-S 的 δ1 从 DP2-S 单独时的 0.33
  提升到 0.39（见 §3，场景含近景人物与窗户，仍有明显偏差）。
- 合成数据：20% 高杠杆离群值时 OLS 完全失败，RANSAC 精确恢复 `a=3.500, b=0.700`。
- 干净数据：RANSAC 退化为 OLS（结果一致），不影响既有数值。

### 2.3 可调参数与模型选择

- `--lingbot-level 3..9`（默认 9）：MPS 上 level 9→5.6 s、7→3.8 s、5→3.0 s、3→2.7 s 每帧（单帧基准）；
  预览时配合异步增强使用；需要最高质量可保持 9。
- `--lotus-res N`：传给 Lotus 管线的 `processing_res`（默认自动约 768）。降低（如 384）可显著减少扩散计算
  量，细节/精度会下降——作为速度-精度折中提供，请按任务评估。
- `--mono-model depthpro2-s|b|l|h`：实测 S ≈ 72 ms/帧、B ≈ 141 ms/帧，B 精度更好（见 §3）。L 约 1.3 GB、
  H+ 约 3.5 GB 权重，延迟更高，建议离线或高精度需求使用。
- 单目 AI 源（`--source mono`）自动用 Depth Pro 2 的焦距估计更新 `focal_px`（Astra 帧上约 645.7 px），
  无需棋盘格标定；`LotusEstimator` 的锚点 `depthpro2` 需要与 Lotus 在同一进程中。

### 2.4 评测工具 `2eyes bench`

- 见 §4。逐帧记录 latency 与指标、汇总均值并输出 JSON；首次推理自动预热（`--no-warmup` 可关闭）；
  后端复用一个已加载模型缓存，避免重复加载；缺失依赖/权重时在结果表中以 ✗ 报告，不会中断其它后端。

## 3. 实测结果

**数据集**：8 帧真实 Orbbec Astra（640×480，RGB + 原始深度，`2eyes bench --capture 8`）。场景为室内
（近景人物约 0.5 m + 窗户/玻璃 + 房间）。参考深度 = Astra 原始深度，有效范围 0.3–8.0 m，参考有效像素
约 **47.2%**（其余为传感器空洞/超范围/玻璃等）。

| 后端 | 延迟均值 / P90 (ms) | AbsRel ↓ | RMSE ↓ (m) | δ1 ↑ | 中位相对误差 ↓ | 预测覆盖 ↑ | 参考空洞处预测有效 ↑ | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| raw（Astra 参考） | 0.1 / 0.1 | 0.000 | 0.00 | 1.000 | 0.0% | 47.2% | 0.0% | 基线 |
| depthpro2-s | 72.2 / 74.3 | 0.272 | 0.75 | 0.330 | 23.1% | 99.1% | 98.4% | 单目米制深度，免标定 |
| depthpro2-b | 141.3 / 148.1 | 0.212 | 0.57 | 0.529 | 19.1% | 98.5% | 97.2% | 更大权重，精度更好、约 2× 延迟 |
| lingbot（增强 Astra） | 2122.8 / 2301.3 | 0.036 | 0.20 | 0.972 | 1.1% | 100.0% | 100.0% | 与输入传感器高度一致（按构造），同时填满空洞 |
| lingbot+depthpro2-s | 2222.8 / 2528.2 | 0.275 | 0.76 | 0.314 | 23.4% | 99.1% | 98.3% | 用 DP2 深度做初值：保留了 DP2 的系统偏差 |
| lotus+depthpro2-s | ~5.5 s + 72 ms | 0.270 | 0.83 | 0.387 | 22.6% | 94.0% | 93.9% | Lotus 仿射深度 + RANSAC 对齐到 DP2-S（离线评测） |

**如何解读（重要）**：

- 参考深度是**传感器测量**而非真值：它有近距下限（Astra 标称约 0.6 m，近景人物在 0.5 m 附近）、玻璃/窗户
  无效、边缘与反光误差；DP2 与 Astra 在近景/远窗上的差异一部分来自传感器量与单目模型尺度的系统差，
  不应直接读作“DP2 误差 23%”。要更严谨，需要移动相机、与更高精度参考（如尺子/平面标定靶/ToF）做受控实验。
- LingBot 的数字高是因为它**输入就是 Astra 深度**，在有效像素上被引导去贴合传感器（一致性高是构造使然），
  它真正的价值体现在：空洞补全率（47.8% → 100%）与视觉上连续、平整的表面。
- 把 Depth Pro 2 深度送进 LingBot 并没有改善与传感器的差异（0.272→0.275），说明“增强”不会纠正上游
  深度模型的系统尺度/几何偏差——**想兼顾稠密与度量一致性，下一步应对 DP2 深度做传感器尺度对齐**。
- 场景只有 1 个、8 帧、同一设备；延迟受热状态影响（Lotus 实测 4–24 s 波动）。这些数字只能作为趋势。
- 许可证：Depth Pro 2 为科研/非商业用途；LingBot-Depth、Lotus 为 Apache-2.0。

## 4. 复现

```bash
# 1) 采集参考数据（需要 Astra 相机；数据含彩色画面，请勿公开）
2eyes bench --capture 8 --data /tmp/2eyes-eval --models raw

# 2) 评测已安装的后端（按需删减）
2eyes bench --data /tmp/2eyes-eval \
  --models raw,depthpro2-s,depthpro2-b,lingbot,lingbot+depthpro2-s \
  --json /tmp/2eyes-bench.json

# 3) Lotus（需在同时可导入 depth_pro_2 的环境中运行；或手动把 Lotus 输出与 DP2 深度分别保存后离线对齐）
2eyes bench --data /tmp/2eyes-eval --models lotus+depthpro2-s --lotus-repo /path/to/Lotus

# 4) 实时验证异步增强（预览应保持 ~采集帧率）
2eyes serve --source astra --refine lingbot
curl -s http://127.0.0.1:8737/api/status   # 观察 fps / refined_frames / refine_error
```

## 5. 后续可做的研究方向

1. **Depth Pro 2 流式 API**：用 `model.stream(mode="unbuffered", window=...)` 替代逐帧 `infer()`，提升跨帧
   一致性与时间稳定性（对视频/实时场景尤其重要）。
2. **尺度对齐的融合**：用 Astra/双摄的度量深度对 DP2 输出做 per-frame affine 对齐（类似 Lotus 的对齐），
   兼顾稠密覆盖与传感器尺度；或反过来用 DP2 补全后作为 LingBot 输入。
3. **LingBot-Depth 2.0 权重**发布后：`--lingbot-model` 指向新检查点，在相同评测集上做 A/B；并尝试
   `lingbot-depth-postrain-dc-vitl14`（稀疏深度特化）。
4. **MPS 推理加速**：Depth Pro 2 官方提供 Core ML 导出（`apple/DepthPro2-coreml`）；LingBot 可尝试更低
   `resolution_level`、bf16 权重/关闭 autocast、TorchInductor/MPS 图形捕获，或在 CUDA 上服务、Mac 上只做可视化。
5. **评测扩展**：更多场景（玻璃/镜面/暗光/远距）、多设备、与真值标定靶对照；加入边界 F1（Depth Pro 的
   边界指标）与帧间闪烁指标；错误按深度区间分层统计。
6. **Lotus**：尝试 `lotus-depth-g-v2-1-disparity` 等后续权重、更低分辨率/步数、独立锁版本环境，或换用
   Lotus-2；验证其对透明/反光区域的结构补全价值。

## 参考

- Depth Pro 2: <https://github.com/apple-aiml-research/ml-depth-pro-2>，arXiv:2611.26603
- Depth Pro（初代）: arXiv:2410.02073，<https://github.com/apple/ml-depth-pro>
- LingBot-Depth: <https://github.com/Robbyant/lingbot-depth>，arXiv:2601.17895
- LingBot-Vision: <https://github.com/Robbyant/lingbot-vision>
- Lotus: <https://github.com/EnVision-Research/Lotus>，arXiv:2409.18124
- Orbbec Astra: <https://www.orbbec.com/products/structured-light-camera/astra-series/>
