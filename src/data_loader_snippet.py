"""
Universal data loader snippet for Alibaba Cluster Trace GPU v2026 CSV tables.
Copy `load_alibaba_csv` into the top setup cell of each lab notebook so that
it runs seamlessly both locally (root or `labs/` subdir) and in Google Colab /
automated grading sandboxes via GitHub Raw fallback.

Compatible with pandas 2.2+ and pandas 3.x.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

GITHUB_RAW_BASE = (
    "https://raw.githubusercontent.com/c4erries/gpu-cluster-telemetry-ts/main/data/processed"
)


def load_alibaba_csv(
    filename: str,
    parse_dates: list[str] | None = None,
    raw_base_url: str = GITHUB_RAW_BASE,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """
    Load one of the prepared Alibaba v2026 CSV files with local-first lookup
    and GitHub Raw fallback:
      1. ./<filename>
      2. data/processed/<filename>
      3. ../data/processed/<filename>
      4. <raw_base_url>/<filename>
    """
    candidates = [
        Path(filename),
        Path("data") / "processed" / filename,
        Path("..") / "data" / "processed" / filename,
    ]
    source: Path | str | None = next((p for p in candidates if p.is_file()), None)
    if source is None:
        source = f"{raw_base_url.rstrip('/')}/{filename}"
        print(f"[data-loader] Local file not found; downloading from {source}")
    else:
        print(f"[data-loader] Loaded local file: {source}")

    try:
        df = pd.read_csv(source, parse_dates=parse_dates, **read_csv_kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load '{filename}' from local paths {[str(p) for p in candidates]} "
            f"or fallback URL '{source}'. Check GITHUB_RAW_BASE or local data/processed/. "
            f"Original error: {exc}"
        ) from exc
    return df
