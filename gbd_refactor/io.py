from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd


DEFAULT_MAPPING_SHEET_URL = (
    "https://docs.google.com/spreadsheets/d/"
    "1C4W8C92SfqhPqfHQVJqkbviaJTcEMww-w_0l4W4neKc/"
    "gviz/tq?tqx=out:csv&sheet=Mapping_Location_Name_GBD_archived"
)


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it does not exist and return as Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Read CSV from disk with a clear error if missing."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"CSV not found: {p}. Expected the same relative paths as the original notebook."
        )
    return pd.read_csv(p, **kwargs)


def write_csv(df: pd.DataFrame, path: str | Path, index: bool = False, **kwargs) -> Path:
    """Write a DataFrame to CSV, creating parent directories."""
    p = Path(path)
    ensure_dir(p.parent)
    df.to_csv(p, index=index, **kwargs)
    return p


def read_json(path: str | Path) -> Dict[str, Any]:
    """Load a JSON file from disk with a clear error if missing."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"JSON not found: {p}. Expected the same relative paths as the original notebook."
        )
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_cause_name_mapping(path: str | Path) -> Dict[str, list[str]]:
    """Load cause_name_mapping.json (group -> list of causes)."""
    mapping = read_json(path)
    if not isinstance(mapping, dict):
        raise ValueError("cause_name_mapping.json must contain a JSON object (dict)")
    return mapping  # type: ignore[return-value]


def build_reverse_mapping(group_to_causes: Dict[str, list[str]]) -> Dict[str, str]:
    """Build reverse mapping: cause -> group."""
    reverse: Dict[str, str] = {}
    for group, causes in group_to_causes.items():
        if not isinstance(causes, list):
            continue
        for cause in causes:
            reverse[str(cause)] = str(group)
    return reverse


def read_country_region_mapping(
    sheet_url: str = DEFAULT_MAPPING_SHEET_URL,
    local_cache_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Read location -> region mapping.

    By default this pulls from the Google Sheet used in the original notebook.
    Optionally provide `local_cache_path` to read/write a cached CSV for offline runs.
    """
    if local_cache_path is not None:
        cache_p = Path(local_cache_path)
        if cache_p.exists():
            return pd.read_csv(cache_p)

    df = pd.read_csv(sheet_url)

    if local_cache_path is not None:
        ensure_dir(Path(local_cache_path).parent)
        df.to_csv(local_cache_path, index=False)

    return df


def read_filter_config(path: str | Path) -> Dict[str, Any]:
    """Load a filter config JSON.

    The original notebook uses `filter_datasets_config/incidence_filterset.json`
    and `filter_datasets_config/prevalence_filterset.json`.

    We support a couple of common schemas:

    Schema A (simple):
        {"measure_name": ["Incidence"], "sex_name": ["Both"], ...}

    Schema B (explicit list):
        {"filters": [{"column": "measure_name", "include": ["Incidence"]}, ...]}

    Schema C (year limits):
        {"year_range": {"min": 1990, "max": 2021}, "filters": ...}
    """
    cfg = read_json(path)
    if not isinstance(cfg, dict):
        raise ValueError("Filter config JSON must be an object/dict")
    return cfg


@dataclass(frozen=True)
class Paths:
    """Convenience container for the original notebook's default paths."""

    gbd_csv: str = "../inputs/gbd_data_V4_19012025.csv"
    cause_mapping_json: str = "../inputs/input_json/cause_name_mapping.json"
    incidence_filter_json: str = "../filter_datasets_config/incidence_filterset.json"
    prevalence_filter_json: str = "../filter_datasets_config/prevalence_filterset.json"

    temp_outputs_dir: str = "temp_outputs"
    publication_outputs_dir: str = "publication_outputs"
