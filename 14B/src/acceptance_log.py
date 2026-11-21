#!/usr/bin/env python3
"""Write one compact scorer-decision text file per video from existing stats.

This is intentionally stdlib-only. Historical scorer evaluations can be
backfilled without loading PyTorch, target/draft models, VAE or VBench.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


BRANCHES = (
    ("reconstruction_scores", "rec"),
    ("local_scores", "local"),
    ("global_scores", "global"),
    ("smooth_scores", "smooth"),
    ("motion_scores", "motion"),
    ("ssim_scores", "ssim_cdf"),
    ("lpips_scores", "lpips_cdf"),
)


def _scores(values: Any) -> str:
    if values is None:
        return "-"
    return "[" + ",".join(f"{float(value):.6f}" for value in values) + "]"


def render_acceptance(stats: dict[str, Any]) -> str | None:
    decisions = stats.get("decisions")
    if not isinstance(decisions, list):
        # The fixed-K policy has no scorer proposal/score to backfill.
        return None
    video = str(stats.get("video", ""))
    if not video:
        raise ValueError("scorer stats have no video filename")
    chosen = stats.get("scorer_branches", "all")
    branch_label = ",".join(chosen) if isinstance(chosen, list) else str(chosen)
    lines = [
        f"video={video}",
        f"scorer={stats.get('scorer_checkpoint') or '-'} "
        f"oracle_mode={stats.get('oracle_score_mode') or '-'} "
        f"threshold={stats.get('scorer_threshold', '-')} "
        f"branches={branch_label} "
        f"max_consecutive_drafts={stats.get('draft_chunks_after_target', '-')}",
    ]
    producers = stats.get("producer_sequence") or []
    for decision in decisions:
        block = int(decision["block"])
        framewise = decision.get("acceptance_policy") == "frame_prefix"
        producer = decision.get("result", "-") if framewise else (
            producers[block - 1] if block <= len(producers) else decision.get("result", "-"))
        accepted = decision.get("accepted")
        accepted_text = "-" if accepted is None else ("yes" if accepted else "no")
        fields = [
            f"block={block}", f"candidate={decision.get('candidate', '-')}",
            f"result={producer}", f"accepted={accepted_text}",
        ]
        if framewise:
            fields.extend((f"latent_range={decision.get('latent_range')}",
                           f"accepted_prefix_frames={decision.get('accepted_prefix_frames', 0)}",
                           f"frame_accepted={decision.get('frame_accepted', '-')}",
                           f"tail_padding_frames={decision.get('tail_padding_frames', 0)}"))
        if accepted is not None:
            fields.extend((
                f"{decision.get('score_name', 'block_score')}={float(decision['block_score']):.6f}",
                f"threshold={float(decision['threshold']):.6f}",
                f"frame={_scores(decision.get('frame_scores'))}",
            ))
            if decision.get("all_frame_scores") is not None:
                fields.append(f"all_four_frame={_scores(decision['all_frame_scores'])}")
            fields.extend(
                f"{label}={_scores(decision[key])}"
                for key, label in BRANCHES if decision.get(key) is not None
            )
            fields.extend(
                f"raw_{name}={_scores(decision.get(f'raw_{name}_errors'))}"
                for name in ("reconstruction", "local", "global", "smooth")
                if decision.get(f"raw_{name}_errors") is not None
            )
            if decision.get("raw_ssim_scores") is not None:
                fields.append(f"raw_ssim={_scores(decision['raw_ssim_scores'])}")
                if decision.get("raw_chunk_ssim_mean") is not None:
                    fields.append(f"raw_chunk_ssim_mean={float(decision['raw_chunk_ssim_mean']):.6f}")
                if decision.get("ssim_cdf_chunk_mean") is not None:
                    fields.append(f"cdf_chunk_mean={float(decision['ssim_cdf_chunk_mean']):.6f}")
                fields.append(f"ssim_cdf={decision.get('ssim_cdf_source', '-')}:"
                              f"{decision.get('ssim_cdf_samples', '-')}")
                fields.append(f"ssim_reference={decision.get('ssim_reference_source', '-')}")
            if decision.get("raw_lpips_errors") is not None:
                fields.append(f"raw_lpips={_scores(decision['raw_lpips_errors'])}")
                fields.append(f"raw_chunk_lpips_mean={float(decision['raw_chunk_lpips_mean']):.6f}")
                fields.append(f"cdf_chunk_mean={float(decision['lpips_cdf_chunk_mean']):.6f}")
                fields.append(f"lpips_cdf={decision.get('lpips_cdf_source', '-')}:"
                              f"{decision.get('lpips_cdf_samples', '-')}")
                fields.append(f"lpips_reference={decision.get('lpips_reference_source', '-')}")
            if decision.get("branch_cdf_sources") is not None:
                fields.append(f"branch_cdf_sources={decision['branch_cdf_sources']}")
                fields.append(f"branch_cdf_samples={decision.get('branch_cdf_samples')}")
        lines.append(" ".join(fields))
    return "\n".join(lines) + "\n"


def acceptance_path(stats_path: Path) -> Path:
    return stats_path.parent / "acceptance" / f"{stats_path.stem}.txt"


def write_acceptance_from_stats(stats_path: Path) -> Path | None:
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    content = render_acceptance(stats)
    if content is None:
        return None
    destination = acceptance_path(stats_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.read_text(encoding="utf-8") == content:
        return destination
    temporary = destination.with_suffix(".txt.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", required=True)
    args = parser.parse_args()
    stats_dir = Path(args.video_dir) / "generation_stats"
    if not stats_dir.is_dir():
        raise FileNotFoundError(f"no generation_stats directory: {stats_dir}")
    stats_files = sorted(path for path in stats_dir.glob("*.json") if path.name != "summary.json")
    generated = 0
    for path in stats_files:
        destination = write_acceptance_from_stats(path)
        generated += int(destination is not None)
    print(f"acceptance files: {generated}/{len(stats_files)}; directory: {stats_dir / 'acceptance'}", flush=True)


if __name__ == "__main__":
    main()
