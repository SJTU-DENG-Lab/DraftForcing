<div align="center">

<h1><img src="assets/draft-forcing-logo.svg" width="660" alt="Draft Forcing"></h1>

<p><strong>Target-guided Speculative Drafting and Learned Verifier for Autoregressive Video Generation</strong></p>

Chenkai Xu<sup>1,*</sup>, Yuji Ren<sup>1,*</sup>, Zihui Liu<sup>1</sup>, Yijie Jin<sup>1</sup>, Yuhao Shen<sup>2</sup>, Xin Wang<sup>3</sup>, Yajing Chen<sup>3</sup>, Keyang Luo<sup>3</sup>, Shengju Qian<sup>3</sup>, Litong Gong<sup>4</sup>, Tiezheng Ge<sup>4</sup>, Zhijie Deng<sup>1,†</sup>

¹ Shanghai Jiao Tong University · ² Zhejiang University · ³ LIGHTSPEED · ⁴ Alibaba Group

<sup>*</sup> 共同第一作者 · <sup>†</sup> 通讯作者

[![arXiv](https://img.shields.io/badge/arXiv-2611.30328-b31b1b?logo=arxiv)](https://arxiv.org/abs/2611.30328)
[![GitHub](https://img.shields.io/badge/GitHub-Code-181717?logo=github)](https://github.com/SJTU-DENG-Lab/DraftForcing)
[![Krea 权重](https://img.shields.io/badge/Hugging%20Face-Krea%20Realtime%2014B-FFD21E?logo=huggingface)](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Krea-Realtime-14B)
[![RAVEN 权重](https://img.shields.io/badge/Hugging%20Face-RAVEN--H3-FFD21E?logo=huggingface)](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Raven-H3)

[English](README.md) · [视频对比](#视频对比) · [快速开始](#快速开始) · [主要结果](#主要结果) · [BibTeX](README.md#citation)

</div>

## 项目演示

[![播放 Draft Forcing 双语总览](assets/demos/draft-forcing-overview.jpg)](assets/demos/Draft-Forcing-bilingual.mp4)

[观看双语总览（MP4）](assets/demos/Draft-Forcing-bilingual.mp4)

Draft Forcing 使用 1.3B 草稿模型加速自回归视频生成。草稿模型读取目标模型在历史视频块上缓存的多层特征，提议下一个视频块。验证器在推测生成的轨迹上训练，预测提议与目标输出的一致程度。通过验证的块直接加入视频，其余块由目标模型重新生成。对于 RAVEN-H3，额外训练的 mapper 将草稿输出映射到目标模型的潜空间。

## 发布计划

- [x] **2026-12-06** · 提供 Krea Realtime 14B 和 RAVEN-H3 的基础 PyTorch 推理实现。
- [ ] LightX2V 推理集成 · 筹备中。
- [ ] SGLang 推理集成 · 筹备中。

## 视频对比

### Krea Realtime 14B · 红气球

选自[论文图 1](https://arxiv.org/html/2611.30328v2#S0.F1)。从左到右依次为纯 Target、每个 Target 块后固定接受一个草稿块的 Training-free Draft，以及 Draft Forcing。

[![论文中的红气球场景，三种方法同步对比](assets/demos/14b-comparison.gif)](assets/demos/14b-comparison.mp4)

[对比 MP4](assets/demos/14b-comparison.mp4) · [Target](assets/demos/14b-target.mp4) · [Training-free Draft](assets/demos/14b-training-free.mp4) · [Draft Forcing](assets/demos/14b-draft-forcing.mp4)

### RAVEN-H3 · 海滩上的柯基

左侧为纯 Target，右侧为 Draft Forcing。

[![Target 和 Draft Forcing 生成的海滩场景同步对比](assets/demos/h3-comparison.gif)](assets/demos/h3-comparison.mp4)

[对比 MP4](assets/demos/h3-comparison.mp4) · [Target](assets/demos/h3-target.mp4) · [Draft Forcing](assets/demos/h3-draft-forcing.mp4)

## 主要结果

**Krea Realtime 14B，VBench**（论文表 1）。默认配置的验证阈值为 0.25，累计 RMSE 预算为 1.6。加速比以纯 Target 为基准。

| Method | VBench total ↑ | Draft ratio | DiT speedup | End-to-end speedup |
| --- | ---: | ---: | ---: | ---: |
| Target only | 84.55 | — | 1.00× | 1.00× |
| Training-free draft | 84.57 | 42.86% | 1.38× | 1.35× |
| Draft Forcing | 84.41 | 56.77% | **1.63×** | **1.57×** |

**RAVEN-H3，MovieGenVideoBench**（论文表 2）。按 CausVid 协议评测 128 条提示词。SSIM、PSNR 和 LPIPS 使用同一提示词的 Target 视频作参考，Draft ratio 表示由草稿模型生成的输出帧占比。

| Method | Temporal quality ↑ | Frame quality ↑ | Text alignment ↑ | SSIM ↑ | PSNR ↑ | LPIPS ↓ | Draft ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target only | 91.13 | 64.33 | 25.96 | — | — | — | — |
| Draft Forcing | 89.74 | 60.41 | 25.96 | 0.6818 | 22.65 | 0.3355 | 51.99% |

下文命令从仓库根目录运行。`./14B/train.sh --help`、`./14B/eval.sh --help` 及对应的 H3 入口会列出可用子命令。传入脚本的路径可以是仓库相对路径或绝对路径。

## 环境与依赖

使用 Linux x86-64、Python 3.10、支持 BF16 的 NVIDIA GPU，并将 `ffmpeg` 加入 `PATH`。[requirements.txt](requirements.txt) 来自实测使用的 `video-spec` 环境，包含 PyTorch 2.5.1 和 torchvision 0.20.1 的 CUDA 12.1 版本。

```bash
conda create -n video-spec python=3.10 pip
conda activate video-spec
python -m pip install --no-deps -r requirements.txt
python -m pip install --no-build-isolation --no-deps flash-attn==2.8.3.post1
python -m pip install modelscope
```

`--no-deps` 保留实测环境的依赖版本，因为 VBench 和 OpenCLIP 声明的部分依赖范围与这份快照不同。安装 FlashAttention 时使用与 PyTorch 和 CUDA 工具链兼容的构建版本。ModelScope CLI 用于下载 MiniMax-H3 基础权重。运行完整 16 维 VBench 还需要安装与当前 PyTorch 和 CUDA 兼容的 Detectron2。

多卡入口通常通过 `GPU_IDS=0,1` 选择 GPU。14B 单条推理和两套导出入口使用 `CUDA_VISIBLE_DEVICES=0`。H3 单条推理可用 `GPU_IDS=0 NUM_SAMPLES=1` 生成一个样本。每个 GPU 或协作组需要容纳对应模型。

实测 H20 上，PyTorch CUDA 12.1 自带的 cuBLAS 执行 14B BF16 运算时出现 `SIGFPE`。如果遇到这个问题，并且系统的 CUDA 12.8 安装在 `/usr/local/cuda`，可以按实测方式为 14B 命令加载系统 cuBLAS。CUDA 安装在其他位置时，对应修改路径。

```bash
cuda_lib=/usr/local/cuda/targets/x86_64-linux/lib
LD_PRELOAD="$cuda_lib/libcublasLt.so.12:$cuda_lib/libcublas.so.12" \
  CUDA_VISIBLE_DEVICES=0 ./14B/infer.sh
```

## 快速开始

用发布检查点直接推理可按下面的顺序执行。已备齐的资源可以复用。要从头训练，按后文各流程的 `train.sh` 章节执行。

`setup.sh release` 从对应的 Hugging Face 仓库下载配套的 Draft 和 Verifier。可通过 `configs/run.yaml` 或环境变量中的 `DRAFT_FORCING_DIR` 指定其他目录。

| 流程 | Hugging Face | 仓库相对路径 |
| --- | --- | --- |
| 14B | [Draft_Forcing_Krea-Realtime-14B](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Krea-Realtime-14B) | `my/checkpoints/Draft_Forcing_Krea-Realtime-14B/` |
| H3 | [Draft_Forcing_Raven-H3](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Raven-H3) | `my/checkpoints/Draft_Forcing_Raven-H3/` |

### 用 14B 生成一条视频

```bash
./14B/setup.sh models
./14B/setup.sh prompts
./14B/setup.sh release
CUDA_VISIBLE_DEVICES=0 ./14B/infer.sh
```

### 用 H3 生成一条视频

H3 的 Draft 已内置冻结的 Sol mapper。若要单独指定 H3 的发布检查点目录，设置 `H3_RELEASE_DIR`。

```bash
./H3/setup.sh models
./H3/setup.sh release
GPU_IDS=0 NUM_SAMPLES=1 ./H3/infer.sh
```

## 目录与配置

```text
14B/        setup.sh、train.sh、infer.sh、eval.sh、configs/、src/
H3/         setup.sh、train.sh、infer.sh、eval.sh、configs/、src/
evaluation/ VBench、MovieGen/CausVid、配对指标及评测提示词
shared/     提示词筛选和两条流程使用的 Wan 运行组件
vendor/     运行所需的 Krea 和 RAVEN 代码及许可证
```

| 配置文件 | 控制内容 |
| --- | --- |
| [`14B/configs/run.yaml`](14B/configs/run.yaml) | 14B 各阶段的 GPU、数据条数、检查点、推理种子与评测范围 |
| [`14B/configs/draft.yaml`](14B/configs/draft.yaml) | 14B 训练数据路径、历史层、LoRA、损失、优化器和去噪步表 |
| [`14B/configs/scorer.yaml`](14B/configs/scorer.yaml) | 14B Anchor Gap scorer 的结构、rollout 和训练参数 |
| [`H3/configs/run.yaml`](H3/configs/run.yaml) | H3 各阶段的 GPU、权重路径、生成样本数、scorer 策略与 MovieGen 范围 |
| [`H3/configs/model.yaml`](H3/configs/model.yaml) | H3 的视频尺寸、帧数、分块、历史层和基础模型路径 |
| [`H3/configs/mapper.yaml`](H3/configs/mapper.yaml) | Sol mapper 结构、配对数据和三阶段训练参数 |
| [`H3/configs/draft.yaml`](H3/configs/draft.yaml) | H3 Draft 的历史融合、LoRA 和训练参数 |
| [`H3/configs/scorer.yaml`](H3/configs/scorer.yaml) | H3 Anchor Gap scorer 的 rollout、接受预算和训练参数 |
| [`H3/configs/raven_runtime.yaml`](H3/configs/raven_runtime.yaml) | H3 加载 RAVEN 模型时使用的模板 |

两个 `run.yaml` 都以 `common` 提供共享参数，以 `dataset`、`infer`、`vbench` 或 `moviegen128` 等小节提供对应阶段的参数。阶段参数优先于 `common`，命令前显式设置的环境变量优先于 YAML。`null` 沿用脚本默认值。`RUN_CONFIG` 可以指向另一份运行配置，`CONFIG` 可以指定某个阶段的模型或训练 YAML。路径以仓库根目录为基准，`base_config` 的继承路径相对所在 YAML。

14B 的 `infer` 和 `vbench` 共用 `dynamic` 的采样配置。默认阈值为 0.25，连续 Draft 块上限为 `all`，累计 RMSE 预算为 1.6，模式为 `next_target`。分数下降早停默认关闭，可用 `EARLY_STOP=1` 开启。显式设置 `SCORER_THRESHOLD=""` 可读取 scorer 检查点保存的阈值。

H3 的 `infer`（含合并版）和 `moviegen128` 共用 `H3/configs/draft.yaml`，默认阈值为 0.25，连续 Draft 块上限为 `all`，累计 RMSE 预算为 3.0，模式为 `next_target`。基础随机种子为 0，噪声协议为 `chunk_rng_replay_v1`。

例如，可在 `14B/configs/run.yaml` 的 `dynamic` 小节设置以下参数，再执行 `./14B/eval.sh dynamic`。

```yaml
dynamic:
  GPU_IDS: "0"
  NUM_PROMPTS: 8
  MODEL_NAME: 14b-smoke
```

## 资源准备脚本

[`14B/setup.sh`](14B/setup.sh) 和 [`H3/setup.sh`](H3/setup.sh) 将各自的模型类型和子命令传给 [共享准备脚本](scripts/setup.sh)。这些入口负责下载和布置文件。

| 子命令 | `14B/setup.sh` 做什么 | `H3/setup.sh` 做什么 |
| --- | --- | --- |
| `all`（省略子命令时） | 依次执行 14B 的 `models`、`prompts` 和 `eval` | 依次执行 H3 的 `models`、`prompts` 和 `eval` |
| `models` | 校验仓库内的 Krea runtime，准备 Wan 1.3B、Self-Forcing Draft 基座、Wan 14B transformer、Krea Target 和 LPIPS 权重 | 准备 Wan 1.3B、Self-Forcing Draft 基座、MiniMax-H3 的 FL2VA transformer、文本编码器、tokenizer、视频 VAE、音频 VAE、RAVEN 4-NFE LoRA 和 LPIPS，并检查官方分片索引引用的文件 |
| `prompts` | 下载 VidProm 到 `my/prompts/vidprom_filtered_extended.txt`，供 14B 数据构造和单条推理使用 | 下载同一份 VidProm，供 H3 数据构造使用 |
| `eval` | 准备标准 16 维 VBench 权重，导出原始与扩写提示词、维度清单和 `VBench_full_info.json` | 准备 MovieGen/CausVid 打分所需的权重。128 条 MovieGen 提示词已随仓库提供 |
| `eval-full` | 同 `eval` | — |
| `release` | 从 Hugging Face 下载 `SelfForcing14B_Draft.pt` 和 `SelfForcing14B_Verifier.pt`，或复用完整的本地权重 | 从 Hugging Face 下载 `RAVEN-H3_Draft.pt` 和 `RAVEN-H3_Verifier.pt`，或复用完整的本地权重。配套 Sol mapper 已嵌入 Draft |

基础模型位于 `my/models/` 和 `my/checkpoints/`，H3 官方模型默认位于 `my/models/h3/`，评测权重缓存位于 `my/cache/vbench_home/.cache/vbench/`。`release` 使用快速开始中的 Hugging Face 路径，兼容 `../checkpoint/Draft_Forcing/` 和旧 ModelScope 缓存中的完整权重组合。可用 `FINAL_14B_DIR` 指定 14B 权重目录，用 `H3_RELEASE_DIR` 指定 H3 发布检查点目录，用 `H3_MODELS_DIR` 指定 H3 官方模型缓存。

## 14B 脚本说明

### `14B/train.sh`

从头训练按 `dataset`、`draft`、`export`、`scorer` 的顺序执行。

```bash
./14B/setup.sh models
./14B/setup.sh prompts

./14B/train.sh dataset
./14B/train.sh draft
./14B/train.sh export
./14B/train.sh scorer
```

| 子命令 | 读取什么、执行什么 | 产物 |
| --- | --- | --- |
| `dataset` | 从 VidProm 筛选提示词。用冻结的 Krea 14B Target 生成视频块轨迹，保存提示词嵌入和 clean latent 块，供 Draft 训练使用。`NUM_PROMPTS` 默认 10,000，`GPU_IDS` 控制生成分片 | `my/dataset/self_forcing_v9_draft-final_live_10k/` 下的 `prompts.txt` 和样本 `.pt` |
| `draft` | 读取数据集和 Self-Forcing 1.3B 基座。按默认配置回放 14B Target 历史，训练 v9 的历史融合和 LoRA 参数。`CONFIG` 指定训练 YAML，`RESUME` 可指定恢复检查点 | `my/logs/self_forcing_v9_draft-final_30_lora_final32/` 下的 `draft_step_*.pt` 和日志 |
| `export` | 从 `TRAINING_DIR` 自动选最新 Draft，或用 `TRAINING_CHECKPOINT` 指定具体文件。用 GPU 加载对应基座，将训练好的 LoRA 合并进 Draft | `my/checkpoints/self-forcing-v9-final/self_forcing_v9_30_final.pt` 及同名推理 YAML。可用 `FINAL_CHECKPOINT` 修改输出路径 |
| `scorer` | 读取提示词条件和 `FINAL_CHECKPOINT`。冻结已经导出的 Draft，按当前接受策略在线生成 Draft 提议及对应的 Target 参考，再训练 Anchor Gap scorer | `my/logs/self_forcing_v9_draft-final/anchor_gap/` 下的 `discrepancy_head_step_*.pt` 和日志 |

使用自定义 Draft 拓扑时，将对应 YAML 作为 scorer 训练的 `MODEL_CONFIG`，并作为推理及评测的 `CONFIG`。

### `14B/infer.sh`

从 VidProm 文件读取 `PROMPT_INDEX` 指定的一条提示词。加载 Krea 14B Target、v9 Draft 和配套 scorer，按块生成视频，再用 Wan VAE 解码。默认选择发布检查点，输出一条 832×480、81 帧的 MP4，默认落在 `my/output/stage1_eval_simple/custom/noise_aligned/`。`SEED` 和 `OUTPUT` 分别设定随机种子和输出文件。

用 `FINAL_CHECKPOINT` 选择本地导出的 Draft，用 `SCORER_CHECKPOINT` 指定其配套 scorer。`SCORER_CHECKPOINT=latest` 选择默认 Anchor Gap 日志目录中的最新文件。设为 `SCORER_CHECKPOINT=""` 可走固定 K 路径，`DRAFT_CHUNKS_AFTER_TARGET` 控制连续 Draft 块数。

```bash
draft=my/checkpoints/self-forcing-v9-final/self_forcing_v9_30_final.pt
FINAL_CHECKPOINT="$draft" SCORER_CHECKPOINT=latest SCORER_THRESHOLD=0.25 \
  DRAFT_CHUNKS_AFTER_TARGET=all CUDA_VISIBLE_DEVICES=0 ./14B/infer.sh
```

### `14B/eval.sh`

批量质量评测先运行 `./14B/setup.sh eval`。本地发布目录中的 `SelfForcing14B_Draft.pt` 是第 22500 步的合并版，供推理及两种评测使用。复现原 100bench 配方时，将 `CHECKPOINT` 指向训练版 `draft_step_0022500.pt`，将 `SCORER_CHECKPOINT` 指向配套的 Anchor Gap scorer。使用旧 ModelScope 缓存时，评测默认选训练版。使用 `GPU_IDS` 分配生成和评分工作。

| 子命令 | 执行内容 | 产物 |
| --- | --- | --- |
| `vbench`（默认） | 用标准原始提示词命名输出，用对应扩写提示词生成。每条生成 5 个样本，为 `temporal_flickering` 对应提示词额外生成 45 个样本，再分配 16 个维度评分 | MP4 写入 `my/output/stage1_eval_simple/standard/noise_aligned/`，分数与汇总写入 `my/output/stage1_eval_simple_vbench/standard/noise_aligned/` |
| `dynamic` | 使用 `100bench.txt` 批量生成，按 `prompts.json` 将视频对应到提示词，只计算 VBench `dynamic_degree`。`NUM_PROMPTS` 可限制生成数量 | 同样的输出根目录，使用 `custom/noise_aligned/` 分支 |

运行发布检查点的标准 16 维评测需要 Detectron2。

```bash
./14B/setup.sh eval
GPU_IDS=0,1 ./14B/eval.sh vbench
```

## H3 脚本说明

### `H3/train.sh`

从头训练按 `dataset`、`mapper`、`draft`、`scorer` 的顺序执行。H3 的训练版 Draft 已包含冻结 mapper，可直接用于训练 scorer 和推理。需要合并版时再运行 `export`。

```bash
./H3/setup.sh models
./H3/setup.sh prompts

./H3/train.sh dataset
./H3/train.sh mapper
./H3/train.sh draft
./H3/train.sh scorer
```

| 子命令 | 读取什么、执行什么 | 产物 |
| --- | --- | --- |
| `dataset` | 从 VidProm 筛选提示词，用 H3 Target 分块生成，保存 H3 latent 和量化历史特征，并从同一视频生成 Wan latent，供 mapper 和 Draft 训练配对使用。重跑时先补齐已有 H3 样本的 Wan 编码，再处理新提示词。`NUM_PROMPTS` 默认 5,000 | `my/dataset/h3_wan_speculative/` 下的提示词、H3 样本、配对 Wan 数据和训练所需的像素缓存 |
| `mapper` | 读取 H3/Wan 配对数据，准备后验众数标签和解码器梯度检查。按 `latent`、`decoder_1`、`decoder_2` 三阶段训练 Wan latent 到 H3 latent 的 Sol mapper | 默认标签缓存 `my/dataset/h3_wan_mapper_sol_modes/`，检查点 `my/logs/h3_wan_speculative/mapper_sol_v2/mapper_step_*.pt` |
| `draft` | 读取 H3/Wan 数据和 `decoder_1` 完成时的 mapper。固定 mapper，训练 Wan Draft 的历史适配和 LoRA。自定义 mapper 步数或输出目录时，用 `MAPPER_INIT` 指向对应的 `decoder_1` 检查点 | `my/logs/h3_wan_speculative/draft_sol_fusion_final32_ddp/` 下的 `draft_step_*.pt`。Draft 文件嵌入冻结 mapper |
| `scorer` | 读取数据集和 `CHECKPOINT` 对应的 Draft，默认选最新 Draft。使用冻结 Draft 和 mapper 做在线 rollout，根据 H3 Target 参考训练 Anchor Gap scorer | `my/logs/h3_wan_speculative/scorer_sol_fusion_anchor_gap_budget16_batch8/` 下的 `scorer_step_*.pt` |
| `export` | 自动选择最新 Draft，或读取 `TRAINING_CHECKPOINT` 指定的 Draft。在 GPU 上合并 LoRA，将配套 mapper 一并写入最终文件 | `my/checkpoints/h3-wan-speculative/h3_wan_draft_sol_fusion_final.pt` 及同名推理 YAML |

### `H3/infer.sh`

默认从 H3 训练数据目录的 `prompts.txt` 读取提示词，缺失时读取仓库内置 MovieGen 提示词。可用 `PROMPTS_FILE`、`PROMPT_INDEX`、`SEED` 和 `OUTPUT` 覆盖。输出为 MP4、无损首帧和生成统计，默认位置是 `my/output/h3_wan_speculative/`。`GPU_IDS=0 NUM_SAMPLES=1` 生成一个样本。

| 子命令 | 执行内容 |
| --- | --- |
| `draft`（默认） | 加载 `CHECKPOINT` 对应的 Draft、其内置 mapper 和 `SCORER_CHECKPOINT`，由 H3 Target 与 Draft 分块生成。省略检查点时选择发布组合。`CHECKPOINT=latest SCORER_CHECKPOINT=latest` 可选当前训练目录中的最新组合 |
| `exported` | 改用 `FINAL_CHECKPOINT` 指定的合并版 Draft。`USE_SCORER=0` 使用固定 K。使用 scorer 时，需先用 `CHECKPOINT` 指向同一份合并版 Draft 来训练与之配套的 scorer |

`CHECKPOINT=latest` 适用于只有一组 Draft 与 scorer 的训练目录。训练多个 Draft 时，用明确的 `CHECKPOINT` 配对 scorer 训练、推理及评测。

```bash
GPU_IDS=0 NUM_SAMPLES=1 CHECKPOINT=latest SCORER_CHECKPOINT=latest ./H3/infer.sh
```

### `H3/eval.sh`

| 子命令 | 执行内容 | 产物 |
| --- | --- | --- |
| `moviegen128`（默认） | 读取仓库内置的 128 条 MovieGen 提示词。对每条用相同种子生成原生 Target 和 Draft + scorer 两条视频，分别评 CausVid 时序、画面、文本对齐，并对视频对计算 SSIM、PSNR 和 LPIPS | 视频位于 `my/output/stage1_eval_simple/custom/`。CausVid 分数位于 `my/output/stage1_eval_simple_vbench/causvid128/`。默认汇总为 `my/logs/h3_wan_speculative/causvid128_target_vs_scorer539.tsv` |

`moviegen128` 使用 `./H3/setup.sh eval` 准备资源。评估本地训练产物时，可用 `CHECKPOINT` 和 `SCORER_CHECKPOINT` 指定配套权重。使用 `VBENCH_GPU_IDS` 选择 CausVid 和配对指标的评分设备。

```bash
./H3/setup.sh eval
GPU_IDS=0,1 VBENCH_GPU_IDS=0 ./H3/eval.sh moviegen128
```

## 8 条小样运行示例

准备好模型和提示词后，可以在独立副本中运行以下命令。也可通过 `OUTPUT` 指定各自的小样数据目录。

```bash
GPU_IDS=0 NUM_PROMPTS=8 ./14B/train.sh dataset
GPU_IDS=0 NUM_PROMPTS=8 ./H3/train.sh dataset
```

继续短训时，通过 `CONFIG` 传入临时 YAML，将 Draft 和 scorer 的 `max_steps`、`save_every` 改为 2。H3 mapper 的 `mapper_latent_steps`、`mapper_decoder_1_steps`、`mapper_decoder_2_steps`、`mapper_save_every` 可各设为 1，并用 `MAPPER_INIT` 指定短训后得到的 `decoder_1` 检查点。H3 mapper 按样本 ID 分配训练、验证、测试集，小样需要确保三个分组均有样本。移动 YAML 后，按新位置调整 `base_config` 的相对路径。

14B 的 `dynamic` 从内置 100bench 中取前 8 条提示词。先完成 `./14B/setup.sh eval`。

```bash
GPU_IDS=0 NUM_PROMPTS=8 MODEL_NAME=14b-smoke ./14B/eval.sh dynamic
```

H3 先运行 `./H3/setup.sh eval`，再用一份独立的 8 条提示词文件和输出名称。更换检查点、提示词或运行设置时，为该次评测设置独立的 `MODEL_NAME`（14B）或 `TARGET_MODEL`、`SCORER_MODEL`（H3）。自定义 MovieGen 提示词文件名需包含 `short_prompt_list`。

```bash
smoke_dir=$(mktemp -d)
awk 'NF { print; if (++n == 8) exit }' \
  evaluation/causvid_competition/prompts/moviegen_short_prompt_list_128.txt \
  > "$smoke_dir/moviegen_short_prompt_list_8.txt"

GPU_IDS=0,1 VBENCH_GPU_IDS=0 \
  PROMPT_FILE="$smoke_dir/moviegen_short_prompt_list_8.txt" EXPECTED_PROMPT_COUNT=8 \
  TARGET_MODEL=h3-smoke-target SCORER_MODEL=h3-smoke-scorer \
  SUMMARY="$smoke_dir/h3-moviegen-eight.tsv" ./H3/eval.sh moviegen128
```

## GPU 验证范围

以下阶段使用本仓库的公开入口，在 NVIDIA H20 上以 `video-spec` 和本地模型完成 GPU 小样验证。短训与评测在独立副本中运行。14B 使用环境章节记录的 CUDA 12.8 cuBLAS，H3 使用环境自带的运行库。

| 入口 | 14B | H3 |
| --- | --- | --- |
| `train.sh dataset` | 构造并检查 8 条样本 | 构造并检查 8 条样本及 Wan 配对数据 |
| `train.sh mapper` | — | 三个 Sol 阶段各完成一次参数更新 |
| `train.sh draft` | 训练 2 步并保存 | 使用本轮的 `decoder_1` mapper 训练 2 步并保存 |
| `train.sh export` | 在 GPU 上合并 LoRA，写出检查点及 YAML | 在 GPU 上合并 LoRA，写出检查点及 YAML |
| `train.sh scorer` | 用本轮合并 Draft 完成 2 轮 rollout、12 次参数更新 | 训练版和合并版 Draft 分别训练配套 scorer，各完成 2 轮 rollout、14 次参数更新 |
| `infer.sh` | 发布组合和本轮训练组合各生成一条 81 帧视频 | 本地最终组合、本轮训练版组合和本轮合并版组合各生成一条 141 帧视频 |
| `eval.sh` | 用第 22500 步训练版 Draft，`dynamic` 和 `vbench` 各生成 8 条视频并完成 `dynamic_degree` GPU 评分 | `moviegen128` 以 8 条提示词生成两组同种子视频，完成 CausVid、SSIM、PSNR 和 LPIPS，并汇总到 TSV |

表中的 14B GPU 评测开启了分数下降早停。标准 VBench 小样在独立副本中选用 8 条官方提示词，每条生成一个样本，仅评分 `dynamic_degree`。H3 单条 GPU 小样使用当时的 1.6 预算，MovieGen 以 3.0 预算生成并评测了 8 对视频，共 1,128 帧。完整 16 维和 128 条对应前文的正式评测命令。`setup.sh` 用缓存检查了资源清单和落盘路径。

## 代码与许可

- 14B 实现和配置位于 [`14B/src`](14B/src)。
- H3 实现和配置位于 [`H3/src`](H3/src)。
- 评测代码和提示词位于 [`evaluation/`](evaluation)。

流程代码源自源码版本 `9a19c853754d7bb1d6c1b8704df8a1d477cbb1cb`。代码许可见 [LICENSE](LICENSE)。第三方代码、模型权重和评测数据遵循各自的许可。
