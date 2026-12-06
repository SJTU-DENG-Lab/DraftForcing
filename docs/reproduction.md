# Reproducing Draft Forcing

[Project README](../README.md) · [简体中文](reproduction.zh-CN.md)

Run commands from the repository root after completing [installation](../README.md#install). The scripts read their defaults from [14B/configs/run.yaml](../14B/configs/run.yaml) or [H3/configs/run.yaml](../H3/configs/run.yaml). A stage can override shared settings. Explicit command-line flags take precedence over environment variables, which take precedence over YAML.

## Inference

### Released checkpoints

| Target | Release files | Default local directory |
| --- | --- | --- |
| [Krea Realtime 14B](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Krea-Realtime-14B) | `SelfForcing14B_Draft.pt`, `SelfForcing14B_Verifier.pt` | `my/checkpoints/Draft_Forcing_Krea-Realtime-14B/` |
| [RAVEN-H3](https://huggingface.co/SJTU-DENG-Lab/Draft_Forcing_Raven-H3) | `RAVEN-H3_Draft.pt`, `RAVEN-H3_Verifier.pt` | `my/checkpoints/Draft_Forcing_Raven-H3/` |

Run the target's `setup.sh inference` for a first run. Run `setup.sh release` to fetch only the two release files. Existing pairs under `../checkpoint/Draft_Forcing/` are still discovered. Set `DRAFT_FORCING_DIR` to use a custom directory with the release filenames.

### Command-line options

| Flag | Value |
| --- | --- |
| `--prompt` | Text for the video. A direct prompt needs no prompt-file download. |
| `--prompt-index` | Zero-based row in the default prompt file. For 14B, run `./14B/setup.sh prompts` first. H3 uses local training prompts or the bundled MovieGen prompts. |
| `--gpu` | Index of one GPU visible to the launcher. |
| `--seed` | Random seed. The reference run configs use 0. |
| `--output` | Path to the output MP4. |

For H3, set `PROMPTS_FILE` to select a different prompt list. Use `GPU_IDS` for multi-GPU work and `H3_GPUS_PER_WORKER` to control how many GPUs share a single target replica. For example, the following runs one sample on a two-GPU worker.

```bash
GPU_IDS=0,1 H3_GPUS_PER_WORKER=2 NUM_SAMPLES=1 \
  ./H3/infer.sh \
    --prompt "A corgi runs along a sunny beach." \
    --output my/output/raven-h3.mp4
```

### Use a trained pair

Set `FINAL_CHECKPOINT` for 14B or `CHECKPOINT` for H3, and set `SCORER_CHECKPOINT` to the verifier trained with that draft. For a custom draft topology, use the same model YAML for scorer training and generation. The following example uses the default output of the 14B export stage and selects the newest verifier in the default training directory.

```bash
FINAL_CHECKPOINT=my/checkpoints/self-forcing-v9-final/self_forcing_v9_30_final.pt \
SCORER_CHECKPOINT=latest \
  ./14B/infer.sh \
    --gpu 0 \
    --prompt "A red balloon drifts above a quiet cobblestone street." \
    --output my/output/krea-14b-local.mp4
```

H3's default mode accepts the draft training checkpoint and its embedded mapper. For a merged H3 draft, use `./H3/infer.sh exported` with `FINAL_CHECKPOINT` and the corresponding verifier. Setting `USE_SCORER=0` on that path uses fixed-K routing. For 14B, an empty `SCORER_CHECKPOINT` selects fixed-K routing.

## Training

Training builds local trajectories from VidProm. Choose GPUs in the run YAML or set `GPU_IDS` for the training session. Use `CUDA_VISIBLE_DEVICES` for the single-GPU export stages.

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

| Stage | What it produces |
| --- | --- |
| `dataset` | Prompt embeddings and Krea target latents for up to 10,000 prompts. |
| `draft` | Self-Forcing 1.3B with learned target-history fusion and LoRA parameters. |
| `export` | The merged draft and matching YAML under `my/checkpoints/self-forcing-v9-final/`. |
| `scorer` | An Anchor Gap verifier trained on rollouts from the frozen exported draft. |

Export defaults to the latest training checkpoint in the default training directory. Set `TRAINING_CHECKPOINT` to select a specific step. If the export path is customized, pass the same `FINAL_CHECKPOINT` to scorer training and inference.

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

| Stage | What it produces |
| --- | --- |
| `dataset` | Paired H3 and Wan latents and cached H3 history for up to 5,000 prompts. |
| `mapper` | Sol mapper checkpoints from the `latent`, `decoder_1`, and `decoder_2` stages. |
| `draft` | LoRA and target-history adapters on the Wan draft, with the frozen `decoder_1` mapper embedded. |
| `scorer` | An Anchor Gap verifier for the selected H3 draft and mapper. |

For a custom mapper schedule, set `MAPPER_INIT` to the checkpoint at the end of `decoder_1`. When multiple drafts have been trained, pin the draft using `CHECKPOINT` during verifier training, inference, and evaluation. To use the merged draft, run `CUDA_VISIBLE_DEVICES=0 ./H3/train.sh export` and train the matching verifier with that file as `CHECKPOINT`.

## Evaluation

Prepare inference weights with the [quick start](../README.md#quick-start). Use matching draft and verifier files throughout a comparison.

### VBench · Krea Realtime 14B

The standard run uses the official prompt metadata, five samples per prompt, and 45 additional temporal-flickering samples. Install [Detectron2](https://github.com/facebookresearch/detectron2) for all 16 dimensions.

```bash
./14B/setup.sh eval
GPU_IDS=0,1 ./14B/eval.sh vbench
```

Outputs go to `my/output/stage1_eval_simple/standard/noise_aligned/`. Scores go to `my/output/stage1_eval_simple_vbench/standard/noise_aligned/`.

The smaller `dynamic` run scores only VBench dynamic degree. The following command selects eight prompts from the bundled 100bench list.

```bash
GPU_IDS=0 NUM_PROMPTS=8 MODEL_NAME=14b-smoke \
  ./14B/eval.sh dynamic
```

### MovieGenVideoBench · RAVEN-H3

The CausVid recipe generates target-only and speculative videos with matching prompts and seeds. It reports temporal quality, frame quality, text alignment, SSIM, PSNR, and LPIPS.

```bash
./H3/setup.sh eval
GPU_IDS=0,1 VBENCH_GPU_IDS=0 ./H3/eval.sh moviegen128
```

The default paired report is `my/logs/h3_wan_speculative/causvid128_target_vs_scorer539.tsv`. To run fewer prompts, set `PROMPT_FILE` to your subset, name the file with `short_prompt_list`, and set `EXPECTED_PROMPT_COUNT` to the number of prompts. Give each new comparison distinct `TARGET_MODEL` and `SCORER_MODEL` values to keep outputs separate.

<details>
<summary>Eight-prompt H3 smoke run</summary>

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

## H20 cuBLAS workaround

If 14B BF16 inference on H20 exits with `SIGFPE` using the bundled PyTorch CUDA 12.1 cuBLAS, preload the installed CUDA 12.8 cuBLAS libraries. Set `cuda_lib` to the directory on your machine.

```bash
cuda_lib=/usr/local/cuda/targets/x86_64-linux/lib

LD_PRELOAD="$cuda_lib/libcublasLt.so.12:$cuda_lib/libcublas.so.12" \
  ./14B/infer.sh \
    --gpu 0 \
    --prompt "A red balloon drifts above a quiet cobblestone street." \
    --output my/output/krea-14b.mp4
```

## Repository layout

| Path | Contents |
| --- | --- |
| [14B/](../14B) | Krea launchers, configs, training and inference implementation. |
| [H3/](../H3) | RAVEN launchers, configs, latent mapper and cross-backbone inference. |
| [evaluation/](../evaluation) | VBench, CausVid, paired metrics and benchmark prompts. |
| [shared/](../shared) | Shared Wan runtime and prompt preparation. |
| [vendor/](../vendor) | Krea and RAVEN runtime components and their licenses. |

The reference dependencies are pinned in [requirements.txt](../requirements.txt). The installation command uses `--no-deps` to preserve upstream package versions that differ from the VBench and OpenCLIP dependency ranges.
