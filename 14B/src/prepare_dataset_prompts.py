#!/usr/bin/env python3
"""Create or extend the immutable prompt list for a v9-draft dataset.

The list under ``<dataset>/prompts.txt`` is the source of truth for sample
indices.  Keeping it immutable is essential: sample filenames are indexed by
prompt position, so re-running the global prompt filter with a larger total
would otherwise reshuffle old prompts and silently associate old trajectories
with different text conditions.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch


def normalize(text: str) -> str:
    return " ".join(text.split())


def read_prompts(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if any(not line.strip() for line in lines):
        raise ValueError(f"Prompt list contains blank lines: {path}")
    prompts = [normalize(line) for line in lines]
    if len({line.casefold() for line in prompts}) != len(prompts):
        raise ValueError(f"Prompt list contains duplicate prompts: {path}")
    return prompts


def atomic_write(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def saved_samples(samples_dir: Path) -> dict[int, str]:
    result: dict[int, str] = {}
    for path in sorted(samples_dir.glob("p*_s000.pt")):
        sample = torch.load(path, map_location="cpu", weights_only=False)
        try:
            index, prompt = int(sample["prompt_index"]), normalize(str(sample["prompt"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Cannot recover prompt metadata from {path}") from error
        previous = result.setdefault(index, prompt)
        if previous != prompt:
            raise ValueError(f"Conflicting saved prompts for index {index}")
    return result


def legacy_candidates(output: Path, explicit: Path | None) -> list[Path]:
    candidates: list[Path] = []
    if explicit is not None and explicit.is_file():
        candidates.append(explicit)
    # The previous script stored this shared selection file.  Searching it is
    # only a one-time migration path for datasets created before prompts.txt.
    prompts_root = output.parent.parent / "prompts"
    if prompts_root.is_dir():
        candidates.extend(sorted(prompts_root.glob("vidprom_motion_balanced_*.txt")))
    deduplicated: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        path = path.resolve()
        if path not in seen:
            deduplicated.append(path)
            seen.add(path)
    return deduplicated


def recover_legacy_prompts(output: Path, explicit: Path | None) -> list[str]:
    samples = saved_samples(output / "samples")
    if not samples:
        return []
    max_index = max(samples)
    for candidate in legacy_candidates(output, explicit):
        try:
            prompts = read_prompts(candidate)
        except ValueError:
            continue
        if len(prompts) <= max_index:
            continue
        if all(prompts[index] == prompt for index, prompt in samples.items()):
            print(f"Migrating legacy prompt list from: {candidate}", flush=True)
            return prompts
    # A fully completed old dataset can be reconstructed exactly from its
    # payloads.  A sparse interrupted dataset needs its old selection file,
    # because missing indices cannot be inferred safely.
    expected = list(range(max_index + 1))
    if sorted(samples) == expected:
        print("Migrating contiguous legacy prompt list from saved sample metadata", flush=True)
        return [samples[index] for index in expected]
    raise RuntimeError(
        "Existing dataset has no prompts.txt and has missing sample indices. "
        "Set LEGACY_PROMPTS to the old motion-balanced prompt file once; this "
        "preserves the unfinished indices without regenerating completed samples."
    )


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-output", type=Path, required=True)
    parser.add_argument("--raw-prompts", type=Path, required=True)
    parser.add_argument("--total", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--filter-script", type=Path, required=True)
    parser.add_argument("--legacy-prompts", type=Path)
    return parser.parse_args()


def main() -> None:
    a = args()
    if a.total <= 0:
        raise ValueError("--total must be positive")
    if not a.raw_prompts.is_file():
        raise FileNotFoundError(f"Missing raw prompt file: {a.raw_prompts}")
    if not a.filter_script.is_file():
        raise FileNotFoundError(f"Missing filter script: {a.filter_script}")
    output = a.dataset_output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    canonical = output / "prompts.txt"
    existing = read_prompts(canonical) if canonical.is_file() else recover_legacy_prompts(output, a.legacy_prompts)
    for index, prompt in saved_samples(output / "samples").items():
        if index >= len(existing) or existing[index] != prompt:
            raise RuntimeError(
                f"Saved sample p{index:06d} does not match {canonical}. Refusing to reshuffle "
                "or regenerate an existing trajectory; restore the matching legacy prompt list first."
            )
    if len(existing) > a.total:
        raise ValueError(
            f"Dataset already has {len(existing)} selected prompts, larger than requested total {a.total}. "
            "Use a different output directory rather than shrinking this dataset."
        )
    # Persist a recovered legacy list before collecting any new samples.  This
    # makes future restarts independent from global/shared prompt files.
    if not canonical.is_file():
        atomic_write(canonical, "".join(f"{prompt}\n" for prompt in existing))

    additional = a.total - len(existing)
    if additional:
        with tempfile.TemporaryDirectory(prefix=".prompt_expand_", dir=output) as temporary_dir:
            temporary = Path(temporary_dir)
            new_prompts = temporary / "new_prompts.txt"
            command = [
                sys.executable, str(a.filter_script),
                "--input", str(a.raw_prompts), "--output", str(new_prompts),
                "--total", str(additional), "--seed", str(a.seed),
            ]
            if existing:
                command.extend(["--exclude-file", str(canonical)])
            subprocess.run(command, check=True)
            appended = read_prompts(new_prompts)
        if len(appended) != additional:
            raise RuntimeError(f"Filter returned {len(appended)} prompts, expected {additional}")
        overlap = {prompt.casefold() for prompt in existing} & {prompt.casefold() for prompt in appended}
        if overlap:
            raise RuntimeError(f"Filter returned existing prompts despite exclusion: {next(iter(overlap))!r}")
        existing.extend(appended)
        atomic_write(canonical, "".join(f"{prompt}\n" for prompt in existing))
        print(f"Added {additional} new prompts; dataset prompt list is now {len(existing)}", flush=True)
    else:
        print(f"Dataset prompt list already has requested {len(existing)} prompts; no reselection", flush=True)

    report = {
        "prompt_list": str(canonical),
        "total_prompts": len(existing),
        "new_prompts": additional,
        "raw_prompts": str(a.raw_prompts.resolve()),
        "seed": a.seed,
    }
    atomic_write(output / "prompt_selection_state.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
