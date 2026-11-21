"""Summarize the MovieGen per-video generation statistics."""
import argparse
import json
from pathlib import Path

import torch

from media import STATS_FORMAT


def summarize(stats_dir: Path) -> None:
    records = []
    for path in sorted(stats_dir.glob("*.json")):
        if path.name == "summary.json":
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("format") != STATS_FORMAT:
            continue
        records.append(record)
    if not records:
        raise FileNotFoundError(f"no {STATS_FORMAT} records in {stats_dir}")
    draft = sum(int(record["selected_draft_blocks"]) for record in records)
    target = sum(int(record["selected_target_blocks"]) for record in records)
    total = draft + target
    eligible = sum(int(record.get("draftable_blocks", 0)) for record in records) or max(total - len(records), 1)
    diffusion = [
        float(record["seconds"].get("total", 0.0)) - float(record["seconds"].get("decode", 0.0))
        for record in records
    ]
    summary = {
        "format": "h3_wan_generation_stats_summary_v1",
        "videos": len(records),
        "selected_target_blocks": target,
        "selected_draft_blocks": draft,
        "acceptance_rate_including_opening": draft / total if total else 0.0,
        "acceptance_rate_excluding_opening": draft / eligible if eligible else 0.0,
        "median_diffusion_seconds": float(torch.tensor(diffusion).median()) if diffusion else 0.0,
    }
    destination = stats_dir / "summary.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats-dir", type=Path, required=True)
    summarize(parser.parse_args().stats_dir)
