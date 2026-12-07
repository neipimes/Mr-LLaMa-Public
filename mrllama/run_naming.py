from __future__ import annotations

import re
from pathlib import Path


def normalize_run_name(run_name: str | None) -> str | None:
    if run_name is None:
        return None

    cleaned = run_name.strip()
    if not cleaned:
        return None

    cleaned = re.sub(r"[<>:\"/\\|?*\x00-\x1f]+", "_", cleaned)
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = cleaned.strip("._-")
    return cleaned or None


def build_run_dir(runs_dir: str, timestamp: str, run_name: str | None) -> Path:
    normalized_run_name = normalize_run_name(run_name)
    if normalized_run_name:
        directory_name = f"{normalized_run_name}_run_{timestamp}"
    else:
        directory_name = f"run_{timestamp}"
    return Path(runs_dir).resolve() / directory_name