#!/usr/bin/env python3
"""Build a motion-rich, semantically balanced subset of VidProM prompts.

This intentionally uses only deterministic keyword rules.  The output is one
prompt per line and can be passed directly to ``collect_target_rollout.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


# The score follows my/docs/筛选数据 exactly.  Variants are spelled out so a
# word-boundary match does not mistake e.g. "running" for an unrelated token.
MOTION_TERMS = {
    "strong": {
        "run": ("run", "runs", "running", "ran"),
        "sprint": ("sprint", "sprints", "sprinting", "sprinted"),
        "jump": ("jump", "jumps", "jumping", "jumped"),
        "dance": ("dance", "dances", "dancing", "danced"),
        "fight": ("fight", "fights", "fighting", "fought"),
        "chase": ("chase", "chases", "chasing", "chased"),
        "fly": ("fly", "flies", "flying", "flew"),
        "swim": ("swim", "swims", "swimming", "swam"),
        "dive": ("dive", "dives", "diving", "dived"),
        "crash": ("crash", "crashes", "crashing", "crashed"),
        "explode": ("explode", "explodes", "exploding", "exploded", "explosion"),
        "race": ("race", "races", "racing", "raced"),
        "gallop": ("gallop", "gallops", "galloping", "galloped"),
        "spin": ("spin", "spins", "spinning", "spun"),
        "fall": ("fall", "falls", "falling", "fell"),
        "skate": ("skate", "skates", "skating", "skated"),
        "surf": ("surf", "surfs", "surfing", "surfed"),
    },
    "medium": {
        "walk": ("walk", "walks", "walking", "walked"),
        "climb": ("climb", "climbs", "climbing", "climbed"),
        "throw": ("throw", "throws", "throwing", "threw"),
        "kick": ("kick", "kicks", "kicking", "kicked"),
        "push": ("push", "pushes", "pushing", "pushed"),
        "pull": ("pull", "pulls", "pulling", "pulled"),
        "lift": ("lift", "lifts", "lifting", "lifted"),
        "carry": ("carry", "carries", "carrying", "carried"),
        "wave": ("wave", "waves", "waving", "waved"),
        "turn": ("turn", "turns", "turning", "turned"),
        "grab": ("grab", "grabs", "grabbing", "grabbed"),
        "pour": ("pour", "pours", "pouring", "poured"),
        "cook": ("cook", "cooks", "cooking", "cooked"),
    },
    "weak": {
        "talk": ("talk", "talks", "talking", "talked"),
        "look": ("look", "looks", "looking", "looked"),
        "smile": ("smile", "smiles", "smiling", "smiled"),
        "eat": ("eat", "eats", "eating", "ate"),
        "drink": ("drink", "drinks", "drinking", "drank"),
        "write": ("write", "writes", "writing", "wrote"),
    },
    "camera": {
        "pan": ("pan", "pans", "panning"),
        "tilt": ("tilt", "tilts", "tilting", "tilted"),
        "zoom": ("zoom", "zooms", "zooming", "zoomed"),
        "orbit": ("orbit", "orbits", "orbiting", "orbited"),
        "dolly": ("dolly", "dollies", "dollying"),
        "tracking": ("tracking", "track", "tracks", "tracked"),
        "handheld": ("handheld",),
        "push in": ("push in",),
        "pull out": ("pull out",),
    },
    "static": {
        "stand": ("stand", "stands", "standing", "stood"),
        "sit": ("sit", "sits", "sitting", "sat"),
        "pose": ("pose", "poses", "posing", "posed"),
        "sleep": ("sleep", "sleeps", "sleeping", "slept"),
        "stationary": ("stationary",),
        "still": ("still",),
        "portrait": ("portrait",),
    },
}

CATEGORY_TERMS = {
    "human_locomotion": (
        "walk", "walking", "run", "running", "jog", "jogging", "sprint",
        "climb", "climbing", "hike", "hiking", "crawl", "crawling", "dance",
    ),
    "human_interaction": (
        "fight", "fighting", "hug", "hugging", "kiss", "kissing", "talk",
        "talking", "conversation", "handshake", "handshaking", "dance", "dancing",
        "gesture", "gesturing", "wave", "waving",
    ),
    "sports": (
        "football", "soccer", "basketball", "baseball", "tennis", "golf", "ski",
        "skiing", "skate", "skating", "surf", "surfing", "boxing", "yoga",
        "gymnastics", "volleyball", "badminton", "athlete",
        "athletes", "golfer", "golfers", "player", "players", "game", "match",
        "tournament", "stadium", "track", "pool", "swim", "swimming", "cycling",
        "cyclist", "cyclists", "hockey", "cricket", "rugby", "bowling", "rowing",
        "sailing", "fishing", "wrestling", "martial arts", "workout", "exercise",
    ),
    "animals": (
        "dog", "cat", "horse", "bird", "fish", "lion", "tiger", "elephant",
        "bear", "wolf", "rabbit", "deer", "monkey", "animal", "puppy", "kitten",
        "butterfly", "dolphin", "whale", "shark",
    ),
    "vehicles": (
        "car", "truck", "bus", "train", "boat", "ship", "aircraft", "airplane",
        "plane", "helicopter", "motorcycle", "bike", "bicycle", "vehicle", "taxi",
        "subway", "spaceship", "rocket",
    ),
    "object_manipulation": (
        "cook", "cooking", "pour", "pouring", "throw", "throwing", "open",
        "opening", "close", "closing", "cut", "cutting", "slice", "slicing", "grab",
        "grabbing", "carry", "carrying", "lift", "lifting", "build", "building",
    ),
    "natural_motion": (
        "water", "waterfall", "river", "ocean", "wave", "waves", "fire", "flame",
        "smoke", "wind", "cloud", "clouds", "rain", "snow", "storm", "lightning",
        "leaf", "leaves", "tree", "trees", "flower", "flowers", "fog", "lava",
    ),
    "mechanical_motion": (
        "machine", "robot", "wheel", "conveyor", "engine", "gear", "gears", "factory",
        "turbine", "drone", "mechanical", "assembly line",
    ),
    "camera_motion": (
        "camera", "pan", "panning", "tilt", "tilting", "zoom", "zooming", "orbit",
        "orbiting", "dolly", "tracking", "handheld", "push in", "pull out",
    ),
}

CATEGORY_RATIOS = {
    "human_locomotion": 0.15,
    "human_interaction": 0.15,
    "sports": 0.10,
    "animals": 0.10,
    "vehicles": 0.10,
    "object_manipulation": 0.10,
    "natural_motion": 0.10,
    "mechanical_motion": 0.05,
    "camera_motion": 0.10,
    "other": 0.05,
}
STRATUM_RATIOS = {"strong": 0.50, "medium": 0.35, "mild": 0.15}
# The document gives these concrete examples for the per-action/subject cap.
# Keeping this explicit is important: capping *every* scoring keyword also
# caps generic words such as "wave" (ocean waves) and cannot produce 50k
# prompts from this corpus.  Additional terms are opt-in via --cap-terms.
DEFAULT_CAP_TERMS = ("run", "walk", "dance", "car")


def normalise(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.lower()).strip() + " "


def contains_term(text: str, tokens: set[str], term: str) -> bool:
    # Almost every keyword is one token.  Set lookup matters here: the source
    # corpus has ~250k prompts and the rule tables intentionally contain many
    # variants.  Only the three multi-word camera/mechanical terms need a
    # phrase lookup on the normalized, padded text.
    if " " not in term:
        return term in tokens
    return f" {term} " in text


def matched_canonicals(text: str, tokens: set[str], group: str) -> set[str]:
    return {
        canonical
        for canonical, variants in MOTION_TERMS[group].items()
        if any(contains_term(text, tokens, variant) for variant in variants)
    }


def rounded_quotas(total: int, ratios: dict[str, float]) -> dict[str, int]:
    raw = {key: total * value for key, value in ratios.items()}
    quotas = {key: math.floor(value) for key, value in raw.items()}
    for key, _ in sorted(raw.items(), key=lambda item: (item[1] - quotas[item[0]], item[0]), reverse=True)[:total - sum(quotas.values())]:
        quotas[key] += 1
    return quotas


@dataclass(frozen=True)
class Prompt:
    source_index: int
    text: str
    score: int
    categories: tuple[str, ...]
    stratum: str
    capped_terms: tuple[str, ...]


def analyse_prompt(source_index: int, text: str, cap_terms: tuple[str, ...]) -> Prompt:
    clean = normalise(text)
    tokens = set(clean.split())
    matched = {group: matched_canonicals(clean, tokens, group) for group in MOTION_TERMS}
    score = (
        3 * len(matched["strong"])
        + 2 * len(matched["medium"])
        + len(matched["weak"])
        + len(matched["camera"])
        - 2 * len(matched["static"])
    )
    categories = [
        category
        for category, terms in CATEGORY_TERMS.items()
        if any(contains_term(clean, tokens, term) for term in terms)
    ]
    if not categories:
        categories = ["other"]
    # The layer is defined by the strongest *kind of motion*, not by the
    # aggregate score.  For example, one ``run`` has score 3 but is plainly a
    # strong-motion example; using S>=5 would put it in the medium layer.
    stratum = "strong" if matched["strong"] else "medium" if matched["medium"] else "mild"
    capped_terms = tuple(term for term in cap_terms if contains_term(clean, tokens, term))
    return Prompt(source_index, text, score, tuple(categories), stratum, capped_terms)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Raw one-prompt-per-line file")
    parser.add_argument("--output", required=True, type=Path, help="Selected one-prompt-per-line file")
    parser.add_argument("--total", type=int, required=True, help="Exact number of prompts to select")
    parser.add_argument("--seed", type=int, default=20250812, help="Deterministic sampling seed")
    parser.add_argument("--manifest", type=Path, help="Per-selected-prompt metadata JSONL")
    parser.add_argument("--report", type=Path, help="Selection statistics JSON")
    parser.add_argument(
        "--exclude-file", type=Path,
        help="Optional one-prompt-per-line file.  Matching prompts are removed "
             "before quota sampling (whitespace and case insensitive).",
    )
    parser.add_argument("--max-term-fraction", type=float, default=0.05,
                        help="Maximum fraction for each motion term / the 'car' subject")
    parser.add_argument(
        "--cap-terms",
        default=",".join(DEFAULT_CAP_TERMS),
        help="Comma-separated canonical terms to cap (default: run,walk,dance,car)",
    )
    return parser.parse_args()


def choose(
    candidates: list[Prompt],
    needed: int,
    selected: set[int],
    term_counts: Counter[str],
    term_limit: int,
    rng: random.Random,
) -> list[Prompt]:
    """Choose unique candidates while enforcing every per-term cap."""
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    chosen: list[Prompt] = []
    for prompt in shuffled:
        if len(chosen) == needed:
            break
        if prompt.source_index in selected:
            continue
        if any(term_counts[term] >= term_limit for term in prompt.capped_terms):
            continue
        selected.add(prompt.source_index)
        term_counts.update(prompt.capped_terms)
        chosen.append(prompt)
    return chosen


def main() -> None:
    args = parse_args()
    if args.total <= 0:
        raise ValueError("--total must be positive")
    if not 0 < args.max_term_fraction <= 1:
        raise ValueError("--max-term-fraction must be in (0, 1]")
    cap_terms = tuple(
        term for term in (normalise(term).strip() for term in args.cap_terms.split(",")) if term
    )
    if len(set(cap_terms)) != len(cap_terms):
        raise ValueError("--cap-terms must not contain duplicates")
    if not args.input.is_file():
        raise FileNotFoundError(f"Missing input prompt file: {args.input}")

    raw_lines = args.input.read_text(encoding="utf-8").splitlines()
    if any(not line.strip() for line in raw_lines):
        raise ValueError(f"Prompt file contains blank lines: {args.input}")
    unique: dict[str, tuple[int, str]] = {}
    for index, line in enumerate(raw_lines):
        prompt = " ".join(line.split())
        unique.setdefault(prompt.casefold(), (index, prompt))

    excluded: set[str] = set()
    if args.exclude_file is not None:
        if not args.exclude_file.is_file():
            raise FileNotFoundError(f"Missing exclude prompt file: {args.exclude_file}")
        excluded = {
            " ".join(line.split()).casefold()
            for line in args.exclude_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    analysed = [analyse_prompt(index, text, cap_terms) for index, text in unique.values()]
    if excluded:
        analysed = [prompt for prompt in analysed if prompt.text.casefold() not in excluded]
    eligible = [prompt for prompt in analysed if prompt.score >= 2]
    if len(eligible) < args.total:
        raise RuntimeError(
            f"Only {len(eligible)} unique prompts have Motion Score >= 2; "
            f"cannot select requested {args.total}."
        )

    rng = random.Random(args.seed)
    category_quotas = rounded_quotas(args.total, CATEGORY_RATIOS)
    stratum_quotas = {
        category: rounded_quotas(quota, STRATUM_RATIOS)
        for category, quota in category_quotas.items()
    }
    selected_ids: set[int] = set()
    term_counts: Counter[str] = Counter()
    term_limit = max(1, math.floor(args.total * args.max_term_fraction))
    selected_rows: list[tuple[Prompt, str, str, bool]] = []
    stratum_fallback_counts: Counter[tuple[str, str]] = Counter()

    # Protect scarce semantic categories first.  Prompts can match several
    # categories, but are assigned to exactly one quota when selected so the
    # output itself never contains duplicate prompts.
    # A small --total leaves some category quotas at 0. Those categories have
    # nothing to protect, so they sort last instead of dividing by zero.
    category_order = sorted(
        CATEGORY_RATIOS,
        key=lambda category: (
            (
                sum(category in prompt.categories for prompt in eligible) / category_quotas[category]
                if category_quotas[category]
                else float("inf")
            ),
            category,
        ),
    )
    shortages: dict[str, dict[str, int]] = defaultdict(dict)
    for category in category_order:
        category_candidates = [prompt for prompt in eligible if category in prompt.categories]
        for stratum in ("strong", "medium", "mild"):
            needed = stratum_quotas[category][stratum]
            exact = [prompt for prompt in category_candidates if prompt.stratum == stratum]
            chosen = choose(exact, needed, selected_ids, term_counts, term_limit, rng)
            selected_rows.extend((prompt, category, stratum, False) for prompt in chosen)
            remaining = needed - len(chosen)
            if remaining:
                # Keep the category quota even when a score layer is scarce;
                # redistribute only inside the same semantic category.
                fallback = [prompt for prompt in category_candidates if prompt.stratum != stratum]
                chosen = choose(fallback, remaining, selected_ids, term_counts, term_limit, rng)
                selected_rows.extend((prompt, category, stratum, True) for prompt in chosen)
                stratum_fallback_counts[(category, stratum)] += len(chosen)
                shortages[category][stratum] = remaining - len(chosen)

    # With a very small or unusually skewed source corpus a category may be
    # exhausted after de-duplication.  Fill only the missing global count, and
    # record it explicitly rather than silently returning fewer than --total.
    remaining = args.total - len(selected_rows)
    if remaining:
        fallback = choose(eligible, remaining, selected_ids, term_counts, term_limit, rng)
        selected_rows.extend((prompt, "global_fallback", prompt.stratum, True) for prompt in fallback)
    if len(selected_rows) != args.total:
        raise RuntimeError(
            f"Could select {args.total} prompts under the per-term cap of {term_limit}; "
            f"selected only {len(selected_rows)}. Increase source diversity or --max-term-fraction."
        )

    # Randomize the final list deterministically so a later consumer that
    # shards by line index receives a balanced mixture instead of category runs.
    rng.shuffle(selected_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(row[0].text + "\n" for row in selected_rows), encoding="utf-8")
    manifest_path = args.manifest or args.output.with_suffix(".manifest.jsonl")
    report_path = args.report or args.output.with_suffix(".report.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        "".join(
            json.dumps(
                {
                    "selected_index": index,
                    "source_index": prompt.source_index,
                    "prompt": prompt.text,
                    "motion_score": prompt.score,
                    "matched_categories": prompt.categories,
                    "assigned_category": category,
                    "requested_stratum": requested_stratum,
                    "actual_stratum": prompt.stratum,
                    "stratum_fallback": fallback,
                    "capped_terms": prompt.capped_terms,
                },
                ensure_ascii=False,
            ) + "\n"
            for index, (prompt, category, requested_stratum, fallback) in enumerate(selected_rows)
        ),
        encoding="utf-8",
    )
    assigned_categories = Counter(category for _, category, _, _ in selected_rows)
    actual_strata = Counter(prompt.stratum for prompt, _, _, _ in selected_rows)
    assigned_strata = {
        category: {
            stratum: sum(
                prompt.stratum == stratum and assigned_category == category
                for prompt, assigned_category, _, _ in selected_rows
            )
            for stratum in STRATUM_RATIOS
        }
        for category in CATEGORY_RATIOS
    }
    fallback_by_requested_stratum = {
        category: {
            stratum: stratum_fallback_counts[(category, stratum)]
            for stratum in STRATUM_RATIOS
        }
        for category in CATEGORY_RATIOS
    }
    report = {
        "input": str(args.input.resolve()),
        "input_lines": len(raw_lines),
        "unique_prompts": len(unique),
        "duplicates_removed": len(raw_lines) - len(unique),
        "excluded_prompts": len(excluded),
        "motion_score_threshold": 2,
        "eligible_prompts": len(eligible),
        "selected_prompts": len(selected_rows),
        "seed": args.seed,
        "max_term_fraction": args.max_term_fraction,
        "max_term_count": term_limit,
        "cap_terms": cap_terms,
        "requested_category_quotas": category_quotas,
        "achieved_category_quotas": dict(sorted(assigned_categories.items())),
        "requested_stratum_quotas": stratum_quotas,
        "achieved_category_stratum_quotas": assigned_strata,
        "achieved_actual_strata": dict(sorted(actual_strata.items())),
        "stratum_fallback_counts": fallback_by_requested_stratum,
        "unfilled_requested_strata": {key: value for key, value in shortages.items() if any(value.values())},
        "term_counts": dict(sorted(term_counts.items())),
        "output": str(args.output.resolve()),
        "manifest": str(manifest_path.resolve()),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {len(selected_rows)} / {len(eligible)} eligible prompts")
    print(f"Prompt file : {args.output}")
    print(f"Manifest    : {manifest_path}")
    print(f"Report      : {report_path}")


if __name__ == "__main__":
    main()
