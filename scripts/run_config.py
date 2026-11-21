"""Print the selected run settings as tab-separated environment assignments."""
import re
import sys
from pathlib import Path

import yaml


path, stage = sys.argv[1:]
settings = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
if not isinstance(settings, dict):
    raise SystemExit(f"Expected a mapping in {path}")
common = settings.get("common", {})
selected = settings.get(stage, {})
if not isinstance(common, dict) or not isinstance(selected, dict):
    raise SystemExit(f"Expected mappings for common and {stage} in {path}")
for name, value in (common | selected).items():
    if not isinstance(name, str) or re.fullmatch(r"[A-Z][A-Z0-9_]*", name) is None:
        raise SystemExit(f"Invalid run setting: {name!r}")
    if value is None:
        continue
    if type(value) not in (str, int, float, bool):
        raise SystemExit(f"Use a scalar value for {name}")
    value = str(int(value)) if isinstance(value, bool) else str(value)
    if any(character in value for character in "\t\r\n\0"):
        raise SystemExit(f"Use a single-line value for {name}")
    print(f"{name}\t{value}")
