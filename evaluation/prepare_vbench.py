#!/usr/bin/env python3
"""Copy VBench's official prompt metadata and export text prompt lists."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("--self-forcing-original", required=True)
    p.add_argument("--self-forcing-extended", required=True)
    args = p.parse_args()

    try:
        import vbench
    except Exception as exc:
        raise RuntimeError("当前环境无法 import vbench，请先检查 prepare_vbench.sh 的安装输出") from exc

    package_root = Path(vbench.__file__).resolve().parent
    candidates = [package_root / "VBench_full_info.json", *package_root.rglob("VBench_full_info.json")]
    source = next((path for path in candidates if path.is_file()), None)
    if source is None:
        raise FileNotFoundError(f"在 VBench 包内没有找到 VBench_full_info.json: {package_root}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    per_dimension = output_dir / "per_dimension"
    per_dimension.mkdir(parents=True, exist_ok=True)
    target = output_dir / "VBench_full_info.json"
    shutil.copy2(source, target)

    data = json.loads(target.read_text(encoding="utf-8"))
    dimensions: dict[str, list[str]] = {}
    all_prompts: list[str] = []
    seen_all: set[str] = set()
    for item in data:
        prompt = item.get("prompt_en")
        if not prompt:
            continue
        if prompt not in seen_all:
            all_prompts.append(prompt)
            seen_all.add(prompt)
        for dimension in item.get("dimension", []):
            dimensions.setdefault(dimension, [])
            if prompt not in dimensions[dimension]:
                dimensions[dimension].append(prompt)

    (output_dir / "all_prompts.txt").write_text("\n".join(all_prompts) + "\n", encoding="utf-8")
    for dimension, prompts in sorted(dimensions.items()):
        (per_dimension / f"{dimension}.txt").write_text("\n".join(prompts) + "\n", encoding="utf-8")

    sf_original = Path(args.self_forcing_original).expanduser().resolve()
    sf_extended = Path(args.self_forcing_extended).expanduser().resolve()
    original_lines = [line.strip() for line in sf_original.read_text(encoding="utf-8").splitlines()]
    extended_lines = [line.strip() for line in sf_extended.read_text(encoding="utf-8").splitlines()]
    if not original_lines or len(original_lines) != len(extended_lines):
        raise ValueError(
            "Self-Forcing original/extended prompt 数量不一致: "
            f"{len(original_lines)} != {len(extended_lines)}"
        )
    if any(not original or not extended for original, extended in zip(original_lines, extended_lines)):
        raise ValueError("Self-Forcing prompt 文件包含空行，无法可靠配对")

    # The official suite has 946 rows but two duplicate original prompts.  VBench
    # metadata and this project's generation list contain 944 unique prompts in
    # first-occurrence order, so preserve that exact first-occurrence mapping.
    extended_by_original: dict[str, str] = {}
    for original, extended in zip(original_lines, extended_lines):
        extended_by_original.setdefault(original, extended)
    missing = [prompt for prompt in all_prompts if prompt not in extended_by_original]
    extra = [prompt for prompt in extended_by_original if prompt not in seen_all]
    if missing or extra:
        raise ValueError(
            "Self-Forcing 与 VBench prompt 集不一致: "
            f"missing={missing[:3]}, extra={extra[:3]}"
        )

    all_extended = [extended_by_original[prompt] for prompt in all_prompts]
    (output_dir / "all_prompts_extended.txt").write_text(
        "\n".join(all_extended) + "\n", encoding="utf-8"
    )
    per_dimension_extended = output_dir / "per_dimension_extended"
    per_dimension_extended.mkdir(parents=True, exist_ok=True)
    for dimension, prompts in sorted(dimensions.items()):
        extended = [extended_by_original[prompt] for prompt in prompts]
        (per_dimension_extended / f"{dimension}.txt").write_text(
            "\n".join(extended) + "\n", encoding="utf-8"
        )

    print(f"VBench_full_info: {target}")
    print(f"全部去重 prompts: {len(all_prompts)} -> {output_dir / 'all_prompts.txt'}")
    print(f"按维度 prompt 文件: {per_dimension}")
    print(f"Self-Forcing 扩写 prompts: {len(all_extended)} -> {output_dir / 'all_prompts_extended.txt'}")
    print(f"按维度扩写 prompt 文件: {per_dimension_extended}")


if __name__ == "__main__":
    main()
