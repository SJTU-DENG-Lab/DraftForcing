# Draft Forcing 复现指南

[项目首页](../README.zh-CN.md) · [English](reproduction.md)

先完成[环境安装](../README.zh-CN.md#安装)，再从仓库根目录执行命令。运行默认值见 [14B 配置](../14B/configs/run.yaml)和 [H3 配置](../H3/configs/run.yaml)。YAML 里的阶段设置覆盖共享设置。命令行参数优先于环境变量，环境变量优先于 YAML。

## 推理

### 发布权重

| 目标模型 | 发布文件 | 默认本地目录 |
| --- | --- | --- |
| [Krea Realtime 14B](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Krea-Realtime-14B) | `SelfForcing14B_Draft.pt`、`SelfForcing14B_Verifier.pt` | `my/checkpoints/Draft_Forcing_Krea-Realtime-14B/` |
| [RAVEN-H3](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Raven-H3) | `RAVEN-H3_Draft.pt`、`RAVEN-H3_Verifier.pt` | `my/checkpoints/Draft_Forcing_Raven-H3/` |

首次运行用对应模型的 `setup.sh inference` 准备上游模型和发布权重。只下载 Draft 和 Verifier 时用 `setup.sh release`。脚本也可以复用 `../checkpoint/Draft_Forcing/` 中的完整组合。已有本地权重时，可用 `DRAFT_FORCING_DIR` 指定保留发布文件名的目录。

### 常用参数

| 参数 | 作用 |
| --- | --- |
| `--prompt` | 直接传入文本提示词，无需下载提示词文件。 |
| `--prompt-index` | 选择默认提示词文件中从 0 开始的一行。14B 先运行 `./14B/setup.sh prompts`，H3 可使用仓库内置的 MovieGen 提示词。 |
| `--gpu` | 选择单张可见 GPU 的编号。 |
| `--seed` | 设置随机种子。参考配置为 0。 |
| `--output` | 指定输出 MP4 路径。 |

H3 可用 `PROMPTS_FILE` 指定自定义提示词文件。多卡时用 `GPU_IDS` 选择设备，用 `H3_GPUS_PER_WORKER` 设置单个目标模型副本使用的卡数。下例用两张卡组成一个 worker，生成一个样本。

```bash
GPU_IDS=0,1 H3_GPUS_PER_WORKER=2 NUM_SAMPLES=1 \
  ./H3/infer.sh \
    --prompt "A corgi runs along a sunny beach." \
    --output my/output/raven-h3.mp4
```

### 使用自行训练的权重

14B 用 `FINAL_CHECKPOINT` 指定 Draft，H3 用 `CHECKPOINT` 指定训练版 Draft。两者都用 `SCORER_CHECKPOINT` 选择与该 Draft 配套的 Verifier。自定义 Draft 结构时，训练 Verifier 和生成视频使用同一份模型 YAML。以下示例使用 14B 默认导出路径和默认训练目录中的最新 Verifier。

```bash
FINAL_CHECKPOINT=my/checkpoints/self-forcing-v9-final/self_forcing_v9_30_final.pt \
SCORER_CHECKPOINT=latest \
  ./14B/infer.sh \
    --gpu 0 \
    --prompt "A red balloon drifts above a quiet cobblestone street." \
    --output my/output/krea-14b-local.mp4
```

合并版 H3 Draft 使用 `./H3/infer.sh exported`，用 `FINAL_CHECKPOINT` 指定合并权重并配对 Verifier。这一路径可用 `USE_SCORER=0` 启用固定 K。14B 可将 `SCORER_CHECKPOINT` 显式设为空字符串启用固定 K。

## 训练

训练使用 VidProm 提示词构造本地轨迹。可在运行 YAML 中设置训练设备，或在训练会话中设置 `GPU_IDS`。单卡导出使用 `CUDA_VISIBLE_DEVICES`。

### Krea Realtime 14B

```bash
./14B/setup.sh models
./14B/setup.sh prompts

export GPU_IDS=0,1
./14B/train.sh dataset
./14B/train.sh draft
CUDA_VISIBLE_DEVICES=0 ./14B/train.sh export
./14B/train.sh scorer
```

| 阶段 | 产物 |
| --- | --- |
| `dataset` | 最多 10,000 条提示词的文本条件和 Krea 目标 latent。 |
| `draft` | 在 Self-Forcing 1.3B 上训练的历史融合与 LoRA 参数。 |
| `export` | `my/checkpoints/self-forcing-v9-final/` 下的合并版 Draft 和配套 YAML。 |
| `scorer` | 在冻结 Draft 的在线 rollout 上训练的 Anchor Gap Verifier。 |

导出默认读取训练目录的最新 Draft。可用 `TRAINING_CHECKPOINT` 固定训练步数。自定义导出路径时，训练 Verifier 和推理使用同一个 `FINAL_CHECKPOINT`。

### RAVEN-H3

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

| 阶段 | 产物 |
| --- | --- |
| `dataset` | 最多 5,000 套配对 H3/Wan latent 和 H3 历史特征。 |
| `mapper` | `latent`、`decoder_1`、`decoder_2` 三个阶段的 Sol Mapper 检查点。 |
| `draft` | 带 LoRA 和历史适配的 Wan Draft，内嵌冻结的 `decoder_1` Mapper。 |
| `scorer` | 与当前 Draft 和 Mapper 配套的 Anchor Gap Verifier。 |

自定义 Mapper 日程时，用 `MAPPER_INIT` 指向 `decoder_1` 完成时的检查点。训练多组 Draft 时，训练 Verifier、推理、评测均用 `CHECKPOINT` 固定同一份 Draft。需要合并权重时运行 `CUDA_VISIBLE_DEVICES=0 ./H3/train.sh export`，再在训练 Verifier 时把 `CHECKPOINT` 指向合并文件。

## 评测

先按[快速开始](../README.zh-CN.md#快速开始)准备推理权重。评测时保持 Draft 和 Verifier 配对。

### VBench · Krea Realtime 14B

标准 VBench 使用官方提示词与元数据，每条生成 5 个样本，另为 temporal flickering 提示词生成 45 个额外样本。完整 16 维评分需要 [Detectron2](https://github.com/facebookresearch/detectron2)。

```bash
./14B/setup.sh eval
GPU_IDS=0,1 ./14B/eval.sh vbench
```

视频写入 `my/output/stage1_eval_simple/standard/noise_aligned/`，分数写入 `my/output/stage1_eval_simple_vbench/standard/noise_aligned/`。

`dynamic` 只评 VBench 的 dynamic degree。下例从内置的 100bench 选用前八条提示词。

```bash
GPU_IDS=0 NUM_PROMPTS=8 MODEL_NAME=14b-smoke \
  ./14B/eval.sh dynamic
```

### MovieGenVideoBench · RAVEN-H3

CausVid 流程使用同一提示词和种子分别生成纯 Target 和 Draft Forcing 视频，输出时序质量、画面质量、文本对齐及成对的 SSIM、PSNR、LPIPS。

```bash
./H3/setup.sh eval
GPU_IDS=0,1 VBENCH_GPU_IDS=0 ./H3/eval.sh moviegen128
```

汇总默认写入 `my/logs/h3_wan_speculative/causvid128_target_vs_scorer539.tsv`。运行小样时，用 `PROMPT_FILE` 指定文件名包含 `short_prompt_list` 的提示词子集，用 `EXPECTED_PROMPT_COUNT` 填入条数。每次新对照使用不同的 `TARGET_MODEL` 和 `SCORER_MODEL`，方便定位输出。

<details>
<summary>H3 八条提示词小样</summary>

```bash
smoke_dir=$(mktemp -d)
prompts=evaluation/causvid_competition/prompts/moviegen_short_prompt_list_128.txt
subset="$smoke_dir/moviegen_short_prompt_list_8.txt"
head -n 8 "$prompts" > "$subset"

GPU_IDS=0,1 VBENCH_GPU_IDS=0 \
PROMPT_FILE="$subset" EXPECTED_PROMPT_COUNT=8 \
TARGET_MODEL=h3-smoke-target SCORER_MODEL=h3-smoke-speculative \
SUMMARY="$smoke_dir/results.tsv" \
  ./H3/eval.sh moviegen128
```

</details>

## H20 cuBLAS 兼容设置

若 H20 在使用 PyTorch 自带的 CUDA 12.1 cuBLAS 进行 14B BF16 推理时退出并报 `SIGFPE`，可预加载系统中 CUDA 12.8 的 cuBLAS 库。将 `cuda_lib` 设为实际安装路径。

```bash
cuda_lib=/usr/local/cuda/targets/x86_64-linux/lib

LD_PRELOAD="$cuda_lib/libcublasLt.so.12:$cuda_lib/libcublas.so.12" \
  ./14B/infer.sh \
    --gpu 0 \
    --prompt "A red balloon drifts above a quiet cobblestone street." \
    --output my/output/krea-14b.mp4
```

## 仓库目录

| 路径 | 内容 |
| --- | --- |
| [14B/](../14B) | Krea 的入口、配置、训练和推理实现。 |
| [H3/](../H3) | RAVEN 的入口、配置、潜空间 Mapper 和跨骨干推理。 |
| [evaluation/](../evaluation) | VBench、CausVid、成对指标和基准提示词。 |
| [shared/](../shared) | 两条流程共用的 Wan 运行组件与提示词准备代码。 |
| [vendor/](../vendor) | 内置的 Krea、RAVEN 运行组件和许可证。 |

参考环境记录在 [requirements.txt](../requirements.txt)。安装命令使用 `--no-deps`，用于保留与 VBench、OpenCLIP 声明范围不同的实测版本。
