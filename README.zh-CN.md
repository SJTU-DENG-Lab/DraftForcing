<div align="center">

<h1><img src="assets/draft-forcing-logo.svg" width="600" alt="Draft Forcing"></h1>

<p><strong>Target-guided Speculative Drafting and Learned Verifier for Autoregressive Video Generation</strong></p>

Chenkai Xu<sup>1,*</sup>, Yuji Ren<sup>1,*</sup>, Zihui Liu<sup>1</sup>, Yijie Jin<sup>1</sup>, Yuhao Shen<sup>2</sup>, Xin Wang<sup>3</sup>, Yajing Chen<sup>3</sup>, Keyang Luo<sup>3</sup>, Shengju Qian<sup>3</sup>, Litong Gong<sup>4</sup>, Tiezheng Ge<sup>4</sup>, Zhijie Deng<sup>1,†</sup>

¹ Shanghai Jiao Tong University · ² Zhejiang University · ³ LIGHTSPEED · ⁴ Alibaba Group

<sup>*</sup> 共同第一作者 · <sup>†</sup> 通讯作者

[![项目主页](https://img.shields.io/badge/Project-Draft%20Forcing-245537)](https://sjtu-deng-lab.github.io/Draft-Forcing/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.30328-b31b1b?logo=arxiv)](https://arxiv.org/abs/2611.30328)
[![GitHub](https://img.shields.io/badge/GitHub-Code-181717?logo=github)](https://github.com/SJTU-DENG-Lab/DraftForcing)
[![Krea 权重](https://img.shields.io/badge/Hugging%20Face-Krea%20Realtime%2014B-FFD21E?logo=huggingface)](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Krea-Realtime-14B)
[![RAVEN 权重](https://img.shields.io/badge/Hugging%20Face-RAVEN--H3-FFD21E?logo=huggingface)](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Raven-H3)

[方法](#方法) · [视频对比](#视频对比) · [评测结果](#主要结果) · [快速开始](#快速开始) · [训练](#训练) · [发布计划](#发布计划) · [引用](#引用) · [English](README.md)

</div>

<p align="center">
  <a href="assets/demos/Draft-Forcing-bilingual.mp4"><img src="assets/demos/draft-forcing-overview.jpg" width="760" alt="观看 Draft Forcing 双语总览"></a>
</p>

[观看完整双语演示（MP4）](assets/demos/Draft-Forcing-bilingual.mp4)

Draft Forcing 通过目标引导的推测式生成加速自回归视频生成。在 Krea Realtime 14B 上实现 **1.57× 端到端加速**，VBench 得分为 **84.41**，纯 Target 得分为 **84.55**。

## 发布计划

**2026-12-06 · 首次代码与权重发布**

| 已发布 | 使用入口 |
| --- | --- |
| ✅ Krea Realtime 14B 基础推理 | [运行 14B](#krea-realtime-14b) |
| ✅ RAVEN-H3 基础推理 | [运行 H3](#raven-h3) |
| ✅ Krea Realtime 14B Draft 和 Verifier | [Hugging Face 模型卡](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Krea-Realtime-14B) |
| ✅ RAVEN-H3 Draft、内置 Mapper 和 Verifier | [Hugging Face 模型卡](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Raven-H3) |
| ✅ 两套模型的训练流程 | [训练命令](#训练) |
| ✅ VBench 和 MovieGenVideoBench 评测 | [评测指南](docs/reproduction.zh-CN.md#评测) |

当前发布的推理后端为基础 PyTorch 实现。

**筹备中**

- [ ] [LightX2V](https://github.com/ModelTC/LightX2V) 推理集成。
- [ ] [SGLang](https://github.com/sgl-project/sglang) 推理集成。

## 方法

![Draft Forcing 训练流程，展示目标引导的草稿训练和基于在线轨迹的验证器训练](assets/draft-forcing-method.png)

**目标引导的草稿生成。** 1.3B 草稿模型融合目标模型缓存的多层历史特征，提议下一个视频块。

**基于在线轨迹的验证器。** 训练时比较推测生成轨迹中配对的草稿和目标输出，让验证器学习逐帧一致性。生成时，通过验证的块直接加入视频。未通过的块由目标模型重生成，再更新历史和缓存。

[训练流程（论文图 2）](https://arxiv.org/html/2611.30328v2#S1.F2) · [流式推理流程（论文图 3）](https://arxiv.org/html/2611.30328v2#S2.F3)

## 视频对比

### 红气球 · Krea Realtime 14B

三路同步对照使用[论文图 1](https://arxiv.org/html/2611.30328v2#S0.F1)的红气球样例。Training-free Draft 在每个目标块后固定接受一个原始草稿模型生成的块。

[![红气球场景，三种方法同步对比](assets/demos/14b-comparison.gif)](assets/demos/14b-comparison.mp4)

[并排对照 MP4](assets/demos/14b-comparison.mp4) · [Target](assets/demos/14b-target.mp4) · [Training-free Draft](assets/demos/14b-training-free.mp4) · [Draft Forcing](assets/demos/14b-draft-forcing.mp4)

### 海滩上的柯基 · RAVEN-H3

两路视频使用同一提示词，分别展示纯 Target 和 Draft Forcing。训练好的 Mapper 将草稿映射到 RAVEN-H3 的潜空间。

[![RAVEN-H3 生成的柯基视频同步对比](assets/demos/h3-comparison.gif)](assets/demos/h3-comparison.mp4)

[并排对照 MP4](assets/demos/h3-comparison.mp4) · [Target](assets/demos/h3-target.mp4) · [Draft Forcing](assets/demos/h3-draft-forcing.mp4)

## 主要结果

**Krea Realtime 14B · VBench**（[论文表 1](https://arxiv.org/html/2611.30328v2#S4.T1)）

| 方法 | VBench 总分 ↑ | SSIM ↑ | PSNR ↑ | LPIPS ↓ | Draft 比例 | DiT 加速 ↑ | 端到端加速 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯 Target | 84.55 | — | — | — | — | 1.00× | 1.00× |
| Training-free Draft | **84.57** | 0.5982 | 18.61 | 0.3268 | 42.86% | 1.38× | 1.35× |
| Draft Forcing | 84.41 | **0.6764** | **20.26** | **0.2635** | **56.77%** | **1.63×** | **1.57×** |

SSIM、PSNR 和 LPIPS 以配对的纯 Target 视频为参照，加速比以纯 Target 推理为基准。参考配置的验证阈值为 0.25，累计 RMSE 预算为 1.6。

**RAVEN-H3 · MovieGenVideoBench**（[论文表 2](https://arxiv.org/html/2611.30328v2#S4.T2)）

| 方法 | 时序质量 ↑ | 画面质量 ↑ | 文本对齐 ↑ | SSIM ↑ | PSNR ↑ | LPIPS ↓ | Draft 比例 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯 Target | 91.13 | 64.33 | 25.96 | — | — | — | — |
| **Draft Forcing** | 89.74 | 60.41 | 25.96 | 0.6818 | 22.65 | 0.3355 | **51.99%** |

两种方法按 CausVid 协议使用相同的 128 条提示词。Draft 比例为草稿生成帧占全部输出帧的比例。

## 快速开始

### 安装

使用 Linux x86-64、Python 3.10，并确保 `PATH` 上有 FFmpeg。NVIDIA GPU 需要支持 BF16，并有足够显存容纳所选目标模型。参考环境为 PyTorch 2.5.1、torchvision 0.20.1 和 CUDA 12.1。按当前 PyTorch 选择兼容的 CUDA 工具链编译 FlashAttention。

```bash
git clone https://github.com/SJTU-DENG-Lab/DraftForcing.git
cd DraftForcing

conda create -n draft-forcing python=3.10 pip -y
conda activate draft-forcing

python -m pip install --no-deps -r requirements.txt
python -m pip install --no-build-isolation --no-deps flash-attn==2.8.3.post1
```

### 生成视频

任选一个目标模型。`setup.sh inference` 会准备上游基础权重，并从 Hugging Face 下载配套的 Draft 和 Verifier。

#### Krea Realtime 14B

```bash
./14B/setup.sh inference

./14B/infer.sh \
  --gpu 0 \
  --prompt "A red balloon drifts above a quiet cobblestone street." \
  --output my/output/krea-14b.mp4
```

#### RAVEN-H3

MiniMax-H3 基础权重通过 ModelScope 下载。发布的 H3 Draft 已内置 Sol Mapper。

```bash
python -m pip install modelscope
./H3/setup.sh inference

./H3/infer.sh \
  --gpu 0 \
  --prompt "A corgi runs along a sunny beach." \
  --output my/output/raven-h3.mp4
```

示例在单卡上生成 MP4。使用本地权重、种子、提示词文件或多卡 H3 时，见[推理参考](docs/reproduction.zh-CN.md#推理)。

## 训练

完成[安装](#安装)后，在仓库根目录运行对应模型的命令。用 `GPU_IDS` 指定可用的训练设备。两套流程均使用 VidProm 提示词生成训练轨迹。

### 训练 Krea Realtime 14B

先生成目标轨迹，再训练并导出 Draft，最后训练配套的 Verifier。

```bash
./14B/setup.sh models
./14B/setup.sh prompts

export GPU_IDS=0,1
./14B/train.sh dataset
./14B/train.sh draft
CUDA_VISIBLE_DEVICES=0 ./14B/train.sh export
./14B/train.sh scorer
```

### 训练 RAVEN-H3

先生成配对的 H3 和 Wan 轨迹，再依次训练 Sol Mapper、Draft 和 Verifier。

```bash
python -m pip install modelscope
./H3/setup.sh models
./H3/setup.sh prompts

export GPU_IDS=0,1
./H3/train.sh dataset
./H3/train.sh mapper
./H3/train.sh draft
./H3/train.sh scorer
```

更多细节见[训练配置和检查点路径](docs/reproduction.zh-CN.md#训练)与[使用自行训练的权重](docs/reproduction.zh-CN.md#使用自行训练的权重)。

## 引用

论文和可复制的 BibTeX 见[英文 README 引用](README.md#citation)。

## 致谢与许可

Draft Forcing 基于 [Self Forcing](https://github.com/guandeh17/Self-Forcing)、[Krea Realtime Video](https://github.com/krea-ai/realtime-video)、[MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3) 和 [RAVEN](https://github.com/mvp-ai-lab/RAVEN)。评测使用 [VBench](https://github.com/Vchitect/VBench)。

项目代码采用 [Apache 2.0](LICENSE)。内置第三方代码、上游权重和评测数据各自遵循其许可。相关代码许可见 [Krea](vendor/krea/LICENSE.md) 和 [RAVEN](vendor/raven/LICENSE)。
