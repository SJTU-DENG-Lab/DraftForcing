"""Read-only Linux memory evidence, including container/job limits and OOM counts."""
from __future__ import annotations

from pathlib import Path


def read_text(path: Path) -> str:
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def counters(text: str) -> dict[str, int]:
    result = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            result[parts[0]] = int(parts[1])
    return result


def memory_snapshot(proc: Path = Path("/proc"), cgroup: Path = Path("/sys/fs/cgroup")) -> dict:
    host = {}
    for line in read_text(proc / "meminfo").splitlines():
        parts = line.split()
        if parts and parts[0] in {"MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:"}:
            host[parts[0].rstrip(":")] = int(parts[1]) * 1024
    roots = []
    for line in read_text(proc / "self/cgroup").splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        if parts[0] == "0" and parts[1] == "":
            roots.append((cgroup, parts[2]))
        elif "memory" in parts[1].split(","):
            roots.append((cgroup / "memory", parts[2]))
    groups = {}
    for mount, relative in roots:
        # Namespaced containers can expose their actual group as mount root.
        path = mount / relative.lstrip("/")
        if not path.is_dir() or ".." in path.relative_to(mount).parts:
            path = mount
        while path == mount or mount in path.parents:
            current = read_text(path / "memory.current") or read_text(path / "memory.usage_in_bytes")
            limit = read_text(path / "memory.max") or read_text(path / "memory.limit_in_bytes")
            events = counters(read_text(path / "memory.events"))
            stats = counters(read_text(path / "memory.stat"))
            # v1 exposes OOM kills in oom_control and limit failures in failcnt.
            if not events:
                events = counters(read_text(path / "memory.oom_control"))
                failcnt = read_text(path / "memory.failcnt")
                if failcnt.isdigit():
                    events["limit_failures"] = int(failcnt)
            if current or limit or events:
                groups[str(path)] = {"current_bytes": int(current) if current.isdigit() else None,
                                     "limit_bytes": int(limit) if limit.isdigit() else None,
                                     "reclaimable_file_bytes": stats.get("total_inactive_file", stats.get("inactive_file", 0)),
                                     "events": events}
            if path == mount:
                break
            path = path.parent
    return {"host": host, "cgroups": groups}


def oom_evidence(before: dict, after: dict) -> list[str]:
    evidence = []
    for path, group in after.get("cgroups", {}).items():
        old = before.get("cgroups", {}).get(path, {}).get("events", {})
        for name in ("oom", "oom_kill", "oom_group_kill"):
            # Do not interpret an old count or a previously unreadable counter as new evidence.
            if name in old:
                change = int(group.get("events", {}).get(name, 0)) - int(old[name])
                if change > 0:
                    evidence.append(f"{path}: {name} increased by {change}")
    return evidence
