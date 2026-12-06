<div align="center">

<h1><img src="assets/draft-forcing-logo.svg" width="660" alt="Draft Forcing"></h1>

<p><strong>Target-guided Speculative Drafting and Learned Verifier for Autoregressive Video Generation</strong></p>

<p>
Chenkai Xu<sup>1,*</sup>, Yuji Ren<sup>1,*</sup>, Zihui Liu<sup>1</sup>, Yijie Jin<sup>1</sup>, Yuhao Shen<sup>2</sup>, Xin Wang<sup>3</sup>, Yajing Chen<sup>3</sup>, Keyang Luo<sup>3</sup>, Shengju Qian<sup>3</sup>, Litong Gong<sup>4</sup>, Tiezheng Ge<sup>4</sup>, Zhijie Deng<sup>1,†</sup>
</p>

¹ Shanghai Jiao Tong University · ² Zhejiang University · ³ LIGHTSPEED · ⁴ Alibaba Group

<sup>*</sup> Equal contribution · <sup>†</sup> Corresponding author

[![arXiv](https://img.shields.io/badge/arXiv-2611.30328-b31b1b?logo=arxiv)](https://arxiv.org/abs/2611.30328)
[![GitHub](https://img.shields.io/badge/GitHub-Code-181717?logo=github)](https://github.com/SJTU-DENG-Lab/DraftForcing)
[![Krea weights](https://img.shields.io/badge/Hugging%20Face-Krea%20Realtime%2014B-FFD21E?logo=huggingface)](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Krea-Realtime-14B)
[![RAVEN weights](https://img.shields.io/badge/Hugging%20Face-RAVEN--H3-FFD21E?logo=huggingface)](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Raven-H3)

[简体中文](README.zh-CN.md) · [Demos](#demos) · [Quick start](#quick-start) · [Results](#results) · [BibTeX](#citation)

</div>

## Project demo

[![Play the Draft Forcing bilingual overview](assets/demos/draft-forcing-overview.jpg)](assets/demos/Draft-Forcing-bilingual.mp4)

[Watch the bilingual overview (MP4)](assets/demos/Draft-Forcing-bilingual.mp4)

Draft Forcing speeds up autoregressive video generation with a 1.3B draft and a learned verifier. The draft proposes the next chunk using cached target features. The verifier accepts confident proposals and sends the rest to the target for regeneration. On Krea Realtime 14B, this yields a **1.57× end-to-end speedup** on VBench with a score of **84.41** versus **84.55** for target-only generation.

## Release and roadmap

- [x] **2026-12-06** · Reference PyTorch inference for Krea Realtime 14B and RAVEN-H3.
- [ ] LightX2V integration · On the way.
- [ ] SGLang integration · On the way.

## Demos

### Krea Realtime 14B · Red balloon

The red-balloon example from [Figure 1](https://arxiv.org/html/2611.30328v2#S0.F1). The three synchronized views compare target-only generation, one training-free draft chunk per target chunk, and Draft Forcing.

[![The paper's red-balloon example, with three labeled and synchronized views](assets/demos/14b-comparison.gif)](assets/demos/14b-comparison.mp4)

[Comparison MP4](assets/demos/14b-comparison.mp4) · [Target](assets/demos/14b-target.mp4) · [Training-free draft](assets/demos/14b-training-free.mp4) · [Draft Forcing](assets/demos/14b-draft-forcing.mp4)

### RAVEN-H3 · Corgi on a beach

A learned mapper brings draft proposals into the RAVEN-H3 latent space. The two views show the same prompt with the target alone and with Draft Forcing.

[![Synchronized Target and Draft Forcing videos of a corgi on a beach](assets/demos/h3-comparison.gif)](assets/demos/h3-comparison.mp4)

[Comparison MP4](assets/demos/h3-comparison.mp4) · [Target](assets/demos/h3-target.mp4) · [Draft Forcing](assets/demos/h3-draft-forcing.mp4)

## Quick start

### Installation

Use Linux x86-64, Python 3.10, FFmpeg on `PATH`, and NVIDIA GPUs with BF16 support and enough memory for the selected models. The tested environment uses PyTorch 2.5.1 and torchvision 0.20.1 with CUDA 12.1.

```bash
conda create -n video-spec python=3.10 pip
conda activate video-spec
python -m pip install --no-deps -r requirements.txt
python -m pip install --no-build-isolation --no-deps flash-attn==2.8.3.post1
python -m pip install modelscope
```

`--no-deps` preserves the dependency versions from `video-spec`, including the Transformers and timm versions used alongside VBench and OpenCLIP. Build FlashAttention with a CUDA toolchain compatible with the installed PyTorch. H3 base-model setup uses ModelScope. Full 16-dimension VBench requires [Detectron2](https://github.com/facebookresearch/detectron2). See the [Chinese guide](README.zh-CN.md#环境与依赖) for the tested CUDA 12.8 cuBLAS workaround on H20.

### Weights

The `release` command downloads each paired draft and verifier to a repository-relative path. The `models` command prepares the required upstream weights separately.

| Target | Hugging Face | Local release directory |
| --- | --- | --- |
| Krea Realtime 14B | [Draft_Forcing_Krea-Realtime-14B](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Krea-Realtime-14B) | `my/checkpoints/Draft_Forcing_Krea-Realtime-14B/` |
| RAVEN-H3 | [Draft_Forcing_Raven-H3](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Raven-H3) | `my/checkpoints/Draft_Forcing_Raven-H3/` |

Run the following commands from the repository root for your target. To use an existing checkpoint pair, set `DRAFT_FORCING_DIR` to its directory.

### Krea Realtime 14B

```bash
./14B/setup.sh models
./14B/setup.sh prompts
./14B/setup.sh release
CUDA_VISIBLE_DEVICES=0 PROMPT_INDEX=0 OUTPUT=demo-14b.mp4 ./14B/infer.sh
```

### RAVEN-H3

The draft checkpoint includes the frozen mapper. Inference uses the bundled MovieGen prompts when a local H3 training prompt list is unavailable.

```bash
./H3/setup.sh models
./H3/setup.sh release
GPU_IDS=0 NUM_SAMPLES=1 PROMPT_INDEX=0 OUTPUT=demo-h3.mp4 ./H3/infer.sh
```

Configure GPUs, seeds, checkpoints and verifier settings in the run file for your target. Environment variables override the stage settings. [14B configuration](14B/configs/run.yaml) · [H3 configuration](H3/configs/run.yaml)

## Results

**Krea Realtime 14B on VBench** (paper, Table 1). Speedups are relative to target-only generation. The default verifier threshold is 0.25 and the cumulative RMSE budget is 1.6.

| Method | VBench total ↑ | Draft ratio | DiT speedup | End-to-end speedup |
| --- | ---: | ---: | ---: | ---: |
| Target only | 84.55 | — | 1.00× | 1.00× |
| Training-free draft | 84.57 | 42.86% | 1.38× | 1.35× |
| Draft Forcing | 84.41 | 56.77% | **1.63×** | **1.57×** |

**RAVEN-H3 on MovieGenVideoBench** (paper, Table 2). The CausVid protocol uses 128 prompts. SSIM, PSNR and LPIPS compare each output with the matching target video. Draft ratio is the share of output frames generated by the draft.

| Method | Temporal quality ↑ | Frame quality ↑ | Text alignment ↑ | SSIM ↑ | PSNR ↑ | LPIPS ↓ | Draft ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target only | 91.13 | 64.33 | 25.96 | — | — | — | — |
| Draft Forcing | 89.74 | 60.41 | 25.96 | 0.6818 | 22.65 | 0.3355 | 51.99% |

## Training

The data builders use VidProm text and local Targets to generate training trajectories. Pretrained models and VidProm prompts are prerequisites for both workflows. Select GPUs in the pipeline's `configs/run.yaml` or set `GPU_IDS` on each command.

### 14B

```bash
./14B/setup.sh models
./14B/setup.sh prompts
./14B/train.sh dataset
./14B/train.sh draft
./14B/train.sh export
./14B/train.sh scorer
```

`dataset` saves prompt embeddings and Krea Target latent chunks. `draft` learns the v9 history fusion and LoRA parameters with the original Target-history training path. `export` folds LoRA into the final Draft and writes a matching YAML. `scorer` trains the Anchor Gap head on online rollouts against this frozen Draft.

To generate from your own trained pair, use the exported Draft and its paired scorer.

```bash
FINAL_CHECKPOINT=my/checkpoints/self-forcing-v9-final/self_forcing_v9_30_final.pt \
  SCORER_CHECKPOINT=latest SCORER_THRESHOLD=0.25 DRAFT_CHUNKS_AFTER_TARGET=all \
  CUDA_VISIBLE_DEVICES=0 ./14B/infer.sh
```

### H3

```bash
./H3/setup.sh models
./H3/setup.sh prompts
./H3/train.sh dataset
./H3/train.sh mapper
./H3/train.sh draft
./H3/train.sh scorer
```

`dataset` builds paired H3 and Wan training samples. `mapper` prepares posterior-mode labels and runs `latent`, `decoder_1`, and `decoder_2`. `draft` uses the mapper from the end of `decoder_1` and embeds it in the saved Draft. Set `MAPPER_INIT` explicitly if you use a custom mapper schedule or output directory. `scorer` trains against the selected Draft using online Target comparisons. The Draft checkpoint itself can be used for inference. `./H3/train.sh export` also supports a merged Draft.

```bash
CHECKPOINT=latest SCORER_CHECKPOINT=latest GPU_IDS=0 NUM_SAMPLES=1 ./H3/infer.sh
```

Keep `CHECKPOINT` fixed across scorer training, inference, and evaluation when running several Draft experiments. The validation checks the Draft, the mapper, and the scorer's training identity.

## Evaluation

### 14B VBench

```bash
./14B/setup.sh eval
GPU_IDS=0,1 ./14B/eval.sh vbench
```

The standard protocol generates five samples per prompt and 45 additional samples for temporal flickering prompts. It uses the official prompt metadata to report the 16 VBench dimensions. Videos and scores are written under `my/output/stage1_eval_simple/standard/noise_aligned/` and `my/output/stage1_eval_simple_vbench/standard/noise_aligned/`.

Use the 100bench `dynamic_degree` entry for a small end-to-end check with the original Anchor Gap routing policy.

```bash
GPU_IDS=0 NUM_PROMPTS=8 MODEL_NAME=14b-smoke ./14B/eval.sh dynamic
```

### H3 MovieGen

Use the H3 checkpoint directory from Quick start, or set `CHECKPOINT` and `SCORER_CHECKPOINT` to a pair you trained.

```bash
./H3/setup.sh eval
GPU_IDS=0,1 VBENCH_GPU_IDS=0 ./H3/eval.sh moviegen128
```

The evaluator uses the same seed for each pair of native Target and speculative videos. It reports CausVid temporal, frame-wise, and text-alignment scores, plus paired SSIM, PSNR, and LPIPS. The default report is `my/logs/h3_wan_speculative/causvid128_target_vs_scorer539.tsv`.

## Citation

```bibtex
@misc{xu2026draftforcing,
  title         = {Draft Forcing: Target-guided Speculative Drafting and Learned Verifier for Autoregressive Video Generation},
  author        = {Xu, Chenkai and Ren, Yuji and Liu, Zihui and Jin, Yijie and Shen, Yuhao and Wang, Xin and Chen, Yajing and Luo, Keyang and Qian, Shengju and Gong, Litong and Ge, Tiezheng and Deng, Zhijie},
  year          = {2026},
  eprint        = {2611.30328},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.30328}
}
```

## Acknowledgements and license

Draft Forcing builds on [Self Forcing](https://github.com/guandeh17/Self-Forcing), [Krea Realtime Video](https://github.com/krea-ai/realtime-video), [MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3) and [RAVEN](https://github.com/mvp-ai-lab/RAVEN). We use [VBench](https://github.com/Vchitect/VBench) for evaluation.

Project code is released under the [Apache License 2.0](LICENSE). Vendored components retain their own licenses, including [Krea](vendor/krea/LICENSE.md) and [RAVEN](vendor/raven/LICENSE). Model weights and evaluation data are subject to their upstream terms.
