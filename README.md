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

[Demos](#demos) · [Quick start](#quick-start) · [Benchmarks](#results) · [Roadmap](#release-and-roadmap) · [Citation](#citation) · [简体中文](README.zh-CN.md)

</div>

[![Watch the Draft Forcing bilingual project overview](assets/demos/draft-forcing-overview.jpg)](assets/demos/Draft-Forcing-bilingual.mp4)

[Watch the full bilingual demo (MP4)](assets/demos/Draft-Forcing-bilingual.mp4)

Draft Forcing accelerates autoregressive video generation. A 1.3B draft proposes chunks from cached target features, and a learned verifier sends uncertain proposals back to the target. On Krea Realtime 14B, the paper reports **1.57× end-to-end speedup** with **84.41 VBench** versus **84.55** for the target alone.

## Release and roadmap

**2026-12-06 · Initial code and checkpoint release**

| Released | Get started |
| --- | --- |
| ✅ Krea Realtime 14B reference inference | [Run the 14B model](#krea-realtime-14b) |
| ✅ RAVEN-H3 reference inference | [Run the H3 model](#raven-h3) |
| ✅ Krea Realtime 14B draft and verifier | [Hugging Face model card](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Krea-Realtime-14B) |
| ✅ RAVEN-H3 draft, embedded mapper and verifier | [Hugging Face model card](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Raven-H3) |
| ✅ Training recipes for both backbones | [Training guide](docs/reproduction.md#training) |
| ✅ VBench and MovieGenVideoBench evaluation | [Evaluation guide](docs/reproduction.md#evaluation) |

The released inference backend is the reference PyTorch implementation.

**On the way**

- [ ] [LightX2V](https://github.com/ModelTC/LightX2V) integration.
- [ ] [SGLang](https://github.com/sgl-project/sglang) integration.

## Demos

### Red balloon · Krea Realtime 14B

The example from [Figure 1](https://arxiv.org/html/2611.30328v2#S0.F1) compares three synchronized outputs. The training-free draft accepts one off-the-shelf draft chunk after each target chunk.

[![Red balloon comparison, from left to right Target only, Training-free draft, and Draft Forcing](assets/demos/14b-comparison.gif)](assets/demos/14b-comparison.mp4)

[Side-by-side MP4](assets/demos/14b-comparison.mp4) · [Target](assets/demos/14b-target.mp4) · [Training-free draft](assets/demos/14b-training-free.mp4) · [Draft Forcing](assets/demos/14b-draft-forcing.mp4)

### Corgi on a beach · RAVEN-H3

The same prompt runs through the native target and Draft Forcing. A learned mapper converts the draft proposals to RAVEN-H3's latent space.

[![Synchronized RAVEN-H3 target and Draft Forcing videos of a corgi on a beach](assets/demos/h3-comparison.gif)](assets/demos/h3-comparison.mp4)

[Side-by-side MP4](assets/demos/h3-comparison.mp4) · [Target](assets/demos/h3-target.mp4) · [Draft Forcing](assets/demos/h3-draft-forcing.mp4)

## Quick start

### Install

Use Linux x86-64, Python 3.10, FFmpeg on `PATH`, and an NVIDIA GPU with BF16 support and enough memory for your target. The reference environment pins PyTorch 2.5.1 and torchvision 0.20.1 with CUDA 12.1. Build FlashAttention with a compatible CUDA toolkit.

```bash
git clone https://github.com/SJTU-DENG-Lab/DraftForcing.git
cd DraftForcing

conda create -n draft-forcing python=3.10 pip -y
conda activate draft-forcing

python -m pip install --no-deps -r requirements.txt
python -m pip install --no-build-isolation --no-deps flash-attn==2.8.3.post1
```

> [!TIP]
> See the [H20 cuBLAS workaround](docs/reproduction.md#h20-cublas-workaround) if BF16 inference exits with `SIGFPE`.

### Generate a video

Choose one target. The `setup.sh inference` command prepares the upstream models and downloads the matching draft and verifier from Hugging Face.

#### Krea Realtime 14B

```bash
./14B/setup.sh inference

./14B/infer.sh \
  --gpu 0 \
  --prompt "A red balloon drifts above a quiet cobblestone street." \
  --output my/output/krea-14b.mp4
```

#### RAVEN-H3

Install ModelScope for the MiniMax-H3 base weights. The released H3 draft already includes the Sol mapper.

```bash
python -m pip install modelscope
./H3/setup.sh inference

./H3/infer.sh \
  --gpu 0 \
  --prompt "A corgi runs along a sunny beach." \
  --output my/output/raven-h3.mp4
```

The examples use a single GPU and save an MP4 at the requested path. See the [inference reference](docs/reproduction.md#inference) for local weights, seeds, prompt files, and multi-GPU H3.

## Results

**Krea Realtime 14B · VBench** ([paper Table 1](https://arxiv.org/html/2611.30328v2#S4.T1))

| Method | VBench total ↑ | Draft ratio | DiT speedup | End-to-end speedup |
| --- | ---: | ---: | ---: | ---: |
| Target only | 84.55 | — | 1.00× | 1.00× |
| Training-free draft | 84.57 | 42.86% | 1.38× | 1.35× |
| **Draft Forcing** | **84.41** | **56.77%** | **1.63×** | **1.57×** |

Speedups are relative to the target-only run. The reference settings use a verifier threshold of 0.25 and a cumulative RMSE budget of 1.6.

**RAVEN-H3 · MovieGenVideoBench** ([paper Table 2](https://arxiv.org/html/2611.30328v2#S4.T2))

| Method | Temporal quality ↑ | Frame quality ↑ | Text alignment ↑ | SSIM ↑ | PSNR ↑ | LPIPS ↓ | Draft ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target only | 91.13 | 64.33 | 25.96 | — | — | — | — |
| **Draft Forcing** | 89.74 | 60.41 | 25.96 | 0.6818 | 22.65 | 0.3355 | **51.99%** |

The comparisons use the same 128 prompts under the CausVid protocol. The draft ratio is the share of output frames generated by the draft.

## Documentation

| Task | Guide |
| --- | --- |
| Download a release pair or use your own weights | [Inference reference](docs/reproduction.md#inference) |
| Train the draft, mapper, or verifier | [Training recipes](docs/reproduction.md#training) |
| Reproduce the paper's benchmarks | [Evaluation recipes](docs/reproduction.md#evaluation) |
| Configure runtime and training | [14B run config](14B/configs/run.yaml) · [H3 run config](H3/configs/run.yaml) |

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

Draft Forcing builds on [Self Forcing](https://github.com/guandeh17/Self-Forcing), [Krea Realtime Video](https://github.com/krea-ai/realtime-video), [MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3), and [RAVEN](https://github.com/mvp-ai-lab/RAVEN). We use [VBench](https://github.com/Vchitect/VBench) for evaluation.

Project code is released under the [Apache License 2.0](LICENSE). Vendored code, upstream weights, and evaluation data have their own licenses. See the [Krea license](vendor/krea/LICENSE.md) and [RAVEN license](vendor/raven/LICENSE).
