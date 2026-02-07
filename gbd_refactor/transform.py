from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# The original notebook relabels these disease group labels in multiple places.
CANONICAL_GROUP_LABELS: Dict[str, str] = {
    "Immune disorder": "IMIDs",
    "Communicable disease": "Communicable Diseases",
    "Non-communicable disease": "Non-communicable Diseases",
}

FACET_ORDER: List[str] = ["IMIDs", "Communicable Diseases", "Non-communicable Diseases"]
REGION_ORDER: List[str] = ["Global North", "Global South"]


def drop_id_columns(df: pd.DataFrame, pattern: str = "id") -> pd.DataFrame:
    """Remove columns whose name contains `pattern` (case-insensitive).

    Mirrors the original notebook's: columns.str.contains("id")
    """
    keep_cols = df.columns[~df.columns.str.contains(pattern, case=False, na=False)]
    return df.loc[:, keep_cols].copy()


def map_cause_name_group(
    df: pd.DataFrame,
    reverse_mapping: Mapping[str, str],
    *,
    cause_col: str = "cause_name",
    out_col: str = "cause_name_group",
) -> pd.DataFrame:
    """Add a `cause_name_group` column via a reverse mapping (cause -> group)."""
    out = df.copy()
    out[out_col] = out[cause_col].map(reverse_mapping)
    return out


def remove_global_location(
    df: pd.DataFrame,
    *,
    location_col: str = "location_name",
    global_value: str = "Global",
) -> pd.DataFrame:
    """Drop rows where location_name == 'Global' (as in the original notebook)."""
    if location_col not in df.columns:
        return df.copy()
    return df.loc[df[location_col] != global_value].copy()


def merge_country_region(
    df: pd.DataFrame,
    mapping_country_region_df: pd.DataFrame,
    *,
    how: str = "left",
    mapping_cols: Tuple[str, ...] = ("location_name", "region_class", "continent"),
) -> pd.DataFrame:
    """Merge GBD df with mapping df to add region_class and continent."""
    if "location_name" not in df.columns:
        raise KeyError("Expected column 'location_name' in GBD dataframe.")

    cols = [c for c in mapping_cols if c in mapping_country_region_df.columns]
    if "location_name" not in cols:
        cols = ["location_name"] + cols

    return df.merge(mapping_country_region_df[cols], on="location_name", how=how)


def clean_group_labels(
    df: pd.DataFrame,
    *,
    group_col: str = "cause_name_group",
    mapping: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Replace original disease group labels with publication-friendly ones."""
    mapping = mapping or CANONICAL_GROUP_LABELS
    out = df.copy()
    if group_col in out.columns:
        out[group_col] = out[group_col].replace(mapping)
    return out


def prepare_dataset_for_plots(
    df: pd.DataFrame,
    *,
    facet_order: List[str] = FACET_ORDER,
    region_order: List[str] = REGION_ORDER,
    group_col: str = "cause_name_group",
    region_col: str = "region_class",
) -> pd.DataFrame:
    """Apply label cleaning + categorical ordering used in plotting cells."""
    out = clean_group_labels(df, group_col=group_col)

    if group_col in out.columns:
        out = out[out[group_col].isin(facet_order)].copy()
        out[group_col] = pd.Categorical(out[group_col], categories=facet_order, ordered=True)

    if region_col in out.columns:
        out = out[out[region_col].isin(region_order)].copy()
        out[region_col] = pd.Categorical(out[region_col], categories=region_order, ordered=True)

    return out


def _coerce_values(v: Any) -> List[Any]:
    """Coerce a scalar / list-like into a Python list."""
    if v is None:
        return []
    if isinstance(v, (list, tuple, set, pd.Index)):
        return list(v)
    return [v]


def _normalize_filter_config(
    cfg: Dict[str, Any]
) -> Tuple[List[Dict[str, Any]], Optional[int], Optional[int]]:
    """
    Normalize filter config into a list of rules + optional year range.

    Supports:
    1) Your JSON schema:
       {"filters": {"measure_name": ["Incidence"], "sex_name": ["Both"], ...}}

    2) Rule list schema:
       {"filters": [{"column": "measure_name", "include": ["Incidence"]}, ...]}

    3) Simple mapping schema:
       {"measure_name": ["Incidence"], "sex_name": ["Both"], ...}

    4) Optional year range:
       {"year_range": {"min": 1990, "max": 2021}, ...}
    """

    # Some tools wrap JSON under a "root" key. Handle that safely.
    if isinstance(cfg.get("root"), dict) and ("filters" in cfg["root"] or "year_range" in cfg["root"]):
        cfg = cfg["root"]

    year_min: Optional[int] = None
    year_max: Optional[int] = None

    # --- Year range (optional) ---
    if isinstance(cfg.get("year_range"), dict):
        yr = cfg["year_range"]
        year_min = yr.get("min") or yr.get("start") or yr.get("from")
        year_max = yr.get("max") or yr.get("end") or yr.get("to")

    rules: List[Dict[str, Any]] = []

    filters = cfg.get("filters", None)

    # ✅ CASE 1: filters is a DICT (YOUR JSON)
    if isinstance(filters, dict):
        for col, values in filters.items():
            rules.append({
                "column": col,
                "include": _coerce_values(values)
            })

    # ✅ CASE 2: filters is a LIST of rule objects
    elif isinstance(filters, list):
        for f in filters:
            if not isinstance(f, dict):
                continue
            col = f.get("column") or f.get("col") or f.get("field")
            if not col:
                continue

            rule: Dict[str, Any] = {"column": col}

            if "include" in f:
                rule["include"] = _coerce_values(f["include"])
            elif "values" in f:
                rule["include"] = _coerce_values(f["values"])

            if "exclude" in f:
                rule["exclude"] = _coerce_values(f["exclude"])

            if "op" in f:
                rule["op"] = f["op"]

            rules.append(rule)

    # ✅ CASE 3: no "filters" container → treat cfg itself as mapping
    else:
        for k, v in cfg.items():
            if k in {"filters", "year_range", "root"}:
                continue
            rules.append({"column": k, "include": _coerce_values(v)})

    return rules, year_min, year_max


def filter_dataframe(
    df: pd.DataFrame,
    *,
    config: Optional[Dict[str, Any]] = None,
    config_path: Optional[str] = None,
    verbose: bool = False,
    default_year_range: Tuple[int, int] = (1990, 2021),
    strict: bool = True,
) -> pd.DataFrame:
    """
    Filter a dataframe based on a JSON config.

    - Applies year range (config or default)
    - Applies include/exclude rules from config["filters"]

    strict=True:
      - raise if a filter column is missing (prevents silent mismatches)
    """

    if config is None:
        if config_path is None:
            raise ValueError("Provide either `config` or `config_path`.")
        from .io import read_filter_config
        config = read_filter_config(config_path)

    out = df.copy()
    rules, year_min, year_max = _normalize_filter_config(config)

    # --- Year filtering ---
    if year_min is None or year_max is None:
        year_min, year_max = default_year_range

    if "year" in out.columns:
        # Ensure year is numeric for safe comparisons
        out = out.copy()
        out["year"] = pd.to_numeric(out["year"], errors="coerce")
        out = out.loc[(out["year"] >= year_min) & (out["year"] <= year_max)].copy()

    # --- Apply column filters ---
    for rule in rules:
        col = rule.get("column")
        if not col:
            continue

        if col not in out.columns:
            msg = f"[filter_dataframe] Column '{col}' not found in dataframe."
            if strict:
                raise KeyError(msg + f" Available columns: {list(out.columns)}")
            if verbose:
                print(msg + " Skipping.")
            continue

        # Include
        if rule.get("include") is not None:
            before = len(out)
            out = out[out[col].isin(rule["include"])].copy()
            if verbose:
                print(f"[filter_dataframe] include {col}={rule['include']}: {before} → {len(out)}")

        # Exclude
        if rule.get("exclude") is not None:
            before = len(out)
            out = out[~out[col].isin(rule["exclude"])].copy()
            if verbose:
                print(f"[filter_dataframe] exclude {col}={rule['exclude']}: {before} → {len(out)}")

        # Optional operator overrides
        op = rule.get("op")
        inc = rule.get("include") or []
        if op in {"==", "eq"} and len(inc) == 1:
            out = out[out[col] == inc[0]].copy()
        elif op in {"!=", "ne"} and len(inc) == 1:
            out = out[out[col] != inc[0]].copy()

    return out



def aggregate_data(
    df: pd.DataFrame,
    *,
    group_col: str,
    agg_func: str = "mean",
    log_transform: bool = False,
    value_col: str = "val",
    year_col: str = "year",
    region_col: str = "region_class",
    drop_nonpositive_for_log: bool = True,
    verbose: bool = False,
) -> pd.DataFrame:
    """Aggregate to (group, year, region) mean values (+ log if requested).

    Mirrors the usage in the notebook:
        aggregate_data(df=..., group_col="cause_name_group", agg_func="mean", log_transform=True)

    Output columns:
        - group_col
        - year
        - region_class
        - mean_val
        - log_mean_val (if log_transform)
    """
    if value_col not in df.columns:
        raise KeyError(
            f"Expected '{value_col}' column in dataframe. Available: {list(df.columns)}"
        )

    required_cols = [group_col, year_col, region_col]
    for c in required_cols:
        if c not in df.columns:
            raise KeyError(f"Expected column '{c}' in dataframe.")

    out = (
        df.groupby([group_col, year_col, region_col], as_index=False)
        .agg(mean_val=(value_col, agg_func))
    )

    if log_transform:
        if drop_nonpositive_for_log:
            out = out[out["mean_val"] > 0].copy()
        out["log_mean_val"] = np.log(out["mean_val"])

    if verbose:
        print(f"[aggregate_data] rows in: {len(df):,} | rows out: {len(out):,}")

    return out.sort_values([group_col, region_col, year_col]).reset_index(drop=True)


def summarize_by_cause(
    df: pd.DataFrame,
    *,
    group_col: str = "cause_name_group",
    cause_col: str = "cause_name",
    year_col: str = "year",
    region_col: str = "region_class",
    value_col: str = "val",
) -> pd.DataFrame:
    """Mean-by-cause summarization used for Figure 2 and individual tables."""
    required = [group_col, cause_col, year_col, region_col, value_col]
    for c in required:
        if c not in df.columns:
            raise KeyError(f"Expected column '{c}' in dataframe.")

    out = (
        df.groupby([group_col, cause_col, year_col, region_col], as_index=False)
        .agg(mean_val=(value_col, "mean"))
    )
    out = out[out["mean_val"] > 0].copy()  # guard for log
    out["log_mean_val"] = np.log(out["mean_val"])
    return out


def decade_label(year: int) -> Optional[str]:
    """Label years into the same 3 decades used in the notebook."""
    if 1990 <= year <= 2000:
        return "1990–2000"
    if 2001 <= year <= 2010:
        return "2001–2010"
    if 2011 <= year <= 2021:
        return "2011–2021"
    return None


def add_decade_labels(
    df: pd.DataFrame, *, year_col: str = "year", out_col: str = "decade"
) -> pd.DataFrame:
    """Add a decade label column (1990–2000 / 2001–2010 / 2011–2021)."""
    out = df.copy()
    out[out_col] = out[year_col].apply(decade_label)
    return out
