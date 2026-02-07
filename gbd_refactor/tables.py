from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def fmt_compact_number(x: float) -> str:
    """Format numbers like the notebook: M, K, else integer."""
    if pd.isna(x):
        return ""
    try:
        x_float = float(x)
    except Exception:
        return ""

    if x_float >= 1e6:
        return f"{x_float/1e6:.2f}M"
    if x_float >= 1e3:
        return f"{x_float/1e3:.1f}K"
    return f"{x_float:.0f}"


def fmt_slope_int(x: float) -> str:
    if pd.isna(x):
        return ""
    return f"{float(x):,.0f}"


def fmt_pct(x: float, decimals: int = 1) -> str:
    if pd.isna(x):
        return ""
    return f"{float(x):.{decimals}f}%"


def pct_fmt_signed_quoted(x: float, decimals: int = 1) -> str:
    """Matches notebook's final formatting: quoted + sign for positives."""
    if pd.isna(x):
        return '""'
    sign = "+" if float(x) > 0 else ""
    return f'"{sign}{float(x):.{decimals}f}%"'


def table_1990_2021_group(
    incidence_summary: pd.DataFrame,
    prevalence_summary: pd.DataFrame,
    *,
    group_col: str = "cause_name_group",
    region_col: str = "region_class",
    value_col: str = "mean_val",
) -> pd.DataFrame:
    """Group-level Incidence + Prevalence table for 1990 vs 2021 with % changes."""
    inc_1990_2021 = (
        incidence_summary
        .query("year in [1990, 2021]")
        .pivot_table(index=[group_col, region_col], columns="year", values=value_col)
        .reset_index()
        .rename(columns={1990: "incidence_1990", 2021: "incidence_2021"})
    )
    inc_1990_2021["incidence_pct_change"] = (
        (inc_1990_2021["incidence_2021"] - inc_1990_2021["incidence_1990"]) / inc_1990_2021["incidence_1990"]
    ) * 100

    prev_1990_2021 = (
        prevalence_summary
        .query("year in [1990, 2021]")
        .pivot_table(index=[group_col, region_col], columns="year", values=value_col)
        .reset_index()
        .rename(columns={1990: "prevalence_1990", 2021: "prevalence_2021"})
    )
    prev_1990_2021["prevalence_pct_change"] = (
        (prev_1990_2021["prevalence_2021"] - prev_1990_2021["prevalence_1990"]) / prev_1990_2021["prevalence_1990"]
    ) * 100

    final_tbl = inc_1990_2021.merge(prev_1990_2021, on=[group_col, region_col], how="inner")

    table_ms = final_tbl.copy()
    for col in ["incidence_1990", "incidence_2021", "prevalence_1990", "prevalence_2021"]:
        table_ms[col] = table_ms[col].apply(fmt_compact_number)

    table_ms["incidence_pct_change"] = table_ms["incidence_pct_change"].map(fmt_pct)
    table_ms["prevalence_pct_change"] = table_ms["prevalence_pct_change"].map(fmt_pct)

    table_ms = table_ms.rename(
        columns={
            group_col: "Disease category",
            region_col: "Region",
            "incidence_1990": "Incidence (1990)",
            "incidence_2021": "Incidence (2021)",
            "incidence_pct_change": "% change incidence (1990–2021)",
            "prevalence_1990": "Prevalence (1990)",
            "prevalence_2021": "Prevalence (2021)",
            "prevalence_pct_change": "% change prevalence (1990–2021)",
        }
    )

    return table_ms


def table_1990_2021_individual(
    inc_sum: pd.DataFrame,
    prev_sum: pd.DataFrame,
    *,
    group_col: str = "cause_name_group",
    cause_col: str = "cause_name",
    region_col: str = "region_class",
    value_col: str = "mean_val",
) -> pd.DataFrame:
    """Individual-disease (within groups) table for 1990 vs 2021 with % changes."""
    inc_ind = (
        inc_sum
        .query("year in [1990, 2021]")
        .pivot_table(index=[group_col, cause_col, region_col], columns="year", values=value_col)
        .reset_index()
        .rename(columns={1990: "incidence_1990", 2021: "incidence_2021"})
    )
    inc_ind["incidence_pct_change"] = (
        (inc_ind["incidence_2021"] - inc_ind["incidence_1990"]) / inc_ind["incidence_1990"]
    ) * 100

    prev_ind = (
        prev_sum
        .query("year in [1990, 2021]")
        .pivot_table(index=[group_col, cause_col, region_col], columns="year", values=value_col)
        .reset_index()
        .rename(columns={1990: "prevalence_1990", 2021: "prevalence_2021"})
    )
    prev_ind["prevalence_pct_change"] = (
        (prev_ind["prevalence_2021"] - prev_ind["prevalence_1990"]) / prev_ind["prevalence_1990"]
    ) * 100

    final_tbl = inc_ind.merge(prev_ind, on=[group_col, cause_col, region_col], how="inner")

    out = final_tbl.copy()
    for col in ["incidence_1990", "incidence_2021", "prevalence_1990", "prevalence_2021"]:
        out[col] = out[col].apply(fmt_compact_number)

    out["incidence_pct_change"] = out["incidence_pct_change"].map(fmt_pct)
    out["prevalence_pct_change"] = out["prevalence_pct_change"].map(fmt_pct)

    out = out.rename(
        columns={
            group_col: "Disease category",
            cause_col: "Disease",
            region_col: "Region",
            "incidence_1990": "Incidence (1990)",
            "incidence_2021": "Incidence (2021)",
            "incidence_pct_change": "% change incidence (1990–2021)",
            "prevalence_1990": "Prevalence (1990)",
            "prevalence_2021": "Prevalence (2021)",
            "prevalence_pct_change": "% change prevalence (1990–2021)",
        }
    )

    return out


def decade_mean_table(
    decade_means_df: pd.DataFrame,
    *,
    value_col: str,
    group_col: str = "cause_name_group",
    region_col: str = "region_class",
    decade_col: str = "decade",
    label_values: Sequence[str] = ("1990–2000", "2001–2010", "2011–2021"),
) -> pd.DataFrame:
    """Create a wide table of decadal means and % changes (matching notebook)."""
    wide = (
        decade_means_df
        .pivot_table(index=[group_col, region_col], columns=decade_col, values=value_col)
        .reset_index()
    )

    wide["% change (1990–2000 → 2001–2010)"] = ((wide[label_values[1]] - wide[label_values[0]]) / wide[label_values[0]]) * 100
    wide["% change (2001–2010 → 2011–2021)"] = ((wide[label_values[2]] - wide[label_values[1]]) / wide[label_values[1]]) * 100
    wide["% change (1990–2000 → 2011–2021)"] = ((wide[label_values[2]] - wide[label_values[0]]) / wide[label_values[0]]) * 100

    out = wide.copy()
    for col in label_values:
        out[col] = out[col].apply(fmt_compact_number)

    for col in [
        "% change (1990–2000 → 2001–2010)",
        "% change (2001–2010 → 2011–2021)",
        "% change (1990–2000 → 2011–2021)",
    ]:
        out[col] = out[col].map(fmt_pct)

    out = out.rename(columns={group_col: "Disease category", region_col: "Region"})
    return out


def slope_difference_table(
    decadal_slopes: pd.DataFrame,
    *,
    value_col: str = "rate_of_change",
    decade_col: str = "decade",
    group_col: str = "cause_name_group",
    region_col: str = "region_class",
) -> pd.DataFrame:
    """Pivot slopes to wide + compute differences (as in notebook)."""
    slope_wide = (
        decadal_slopes
        .pivot_table(index=[group_col, region_col], columns=decade_col, values=value_col)
        .reset_index()
    )

    # Expecting decade labels like '1990-2000', '2001-2010', '2011-2021'
    slope_wide["Δ_slope_90s_to_00s"] = slope_wide["2001-2010"] - slope_wide["1990-2000"]
    slope_wide["Δ_slope_00s_to_10s"] = slope_wide["2011-2021"] - slope_wide["2001-2010"]
    slope_wide["Δ_slope_90s_to_10s"] = slope_wide["2011-2021"] - slope_wide["1990-2000"]

    out = slope_wide.copy()

    for col in [
        "1990-2000",
        "2001-2010",
        "2011-2021",
        "Δ_slope_90s_to_00s",
        "Δ_slope_00s_to_10s",
        "Δ_slope_90s_to_10s",
    ]:
        out[col] = out[col].apply(fmt_slope_int)

    out = out.rename(
        columns={
            group_col: "Disease category",
            region_col: "Region",
            "1990-2000": "Slope (1990–2000)",
            "2001-2010": "Slope (2001–2010)",
            "2011-2021": "Slope (2011–2021)",
            "Δ_slope_90s_to_00s": "Δ slope (1990–2000 → 2001–2010)",
            "Δ_slope_00s_to_10s": "Δ slope (2001–2010 → 2011–2021)",
            "Δ_slope_90s_to_10s": "Δ slope (1990–2000 → 2011–2021)",
        }
    )

    return out


CANONICAL_CAUSE_MAP: Dict[str, str] = {
    # Communicable
    "Communicable disease": "Communicable disease",
    "Communicable Diseases": "Communicable disease",

    # IMIDs
    "Immune disorder": "Immune disorder",
    "IMIDs": "Immune disorder",

    # Non-communicable
    "Non-communicable disease": "Non-communicable disease",
    "Non-communicable Diseases": "Non-communicable disease",
}


def projection_table_2021_2050(
    final_predictions: pd.DataFrame,
    inc_summary: pd.DataFrame,
    *,
    tau_values: Optional[Sequence[int]] = None,
    group_col: str = "cause_name_group",
    region_col: str = "region_class",
) -> pd.DataFrame:
    """Create the projection summary table across tau values.

    Mirrors the last section of the notebook that joins observed 2021 incidence
    with projected 2050 incidence by tau.
    """
    if tau_values is None:
        tau_values = sorted(final_predictions["recent_years_weight"].dropna().unique().tolist())

    # Observed 2021 incidence
    obs_2021 = (
        inc_summary
        .query("year == 2021")
        .groupby([group_col, region_col], as_index=False)
        .agg(obs_2021_incidence=("mean_val", "mean"))
    )

    # 2050 projections for incidence only
    proj_2050 = (
        final_predictions
        .query("year == 2050 and measure_name == 'Incidence'")
        .rename(
            columns={
                "predicted_mean_val": "pred_2050",
                "lower_95_ci": "pred_2050_low",
                "upper_95_ci": "pred_2050_high",
            }
        )
        [[group_col, region_col, "recent_years_weight", "pred_2050", "pred_2050_low", "pred_2050_high"]]
    )

    # Canonicalize group labels so joins always work
    obs_fixed = obs_2021.copy()
    obs_fixed[group_col] = obs_fixed[group_col].map(CANONICAL_CAUSE_MAP)

    proj_fixed = proj_2050.copy()
    proj_fixed[group_col] = proj_fixed[group_col].map(CANONICAL_CAUSE_MAP)

    proj_full = proj_fixed.merge(obs_fixed, on=[group_col, region_col], how="left", validate="many_to_one")

    proj_full["pct_change_2021_2050"] = (
        (proj_full["pred_2050"] - proj_full["obs_2021_incidence"]) / proj_full["obs_2021_incidence"]
    ) * 100

    proj_ms = proj_full.copy()

    for col in ["obs_2021_incidence", "pred_2050", "pred_2050_low", "pred_2050_high"]:
        proj_ms[col] = proj_ms[col].apply(fmt_compact_number)

    proj_ms["pct_change_2021_2050"] = proj_ms["pct_change_2021_2050"].map(fmt_pct)

    proj_ms = proj_ms.rename(
        columns={
            group_col: "Disease category",
            region_col: "Region",
            "recent_years_weight": "τ (weight)",
            "obs_2021_incidence": "Observed incidence (2021)",
            "pred_2050": "Projected incidence (2050)",
            "pred_2050_low": "2050 lower 95% PI",
            "pred_2050_high": "2050 upper 95% PI",
            "pct_change_2021_2050": "% change (2021–2050)",
        }
    )

    # Optional: overwrite % change with signed+quoted format (matches notebook's final tweak)
    proj_ms["% change (2021–2050)"] = proj_full["pct_change_2021_2050"].apply(pct_fmt_signed_quoted).astype(str)

    return proj_ms


def quadrant_table_multiwindow(
    quad_long: pd.DataFrame,
    *,
    measure_col: str = "measure",
    region_col: str = "region_class",
    window_col: str = "window",
    quadrant_col: str = "quadrant",
    n_col: str = "n_countries",
    pct_col: str = "pct",
    window_order: Sequence[str] = ("1990-2021", "1990-2000", "2001-2010", "2011-2021"),
) -> pd.DataFrame:
    """
    Wide table where each window becomes a column with 'N (pct%)'.
    Input quad_long must include: measure, region_class, window, quadrant, n_countries, pct
    """
    d = quad_long.copy()
    d["N (pct)"] = d.apply(lambda r: f"{int(r[n_col])} ({float(r[pct_col]):.1f}%)", axis=1)

    wide = (
        d.pivot_table(
            index=[measure_col, region_col, quadrant_col],
            columns=window_col,
            values="N (pct)",
            aggfunc="first",
        )
        .reindex(columns=list(window_order))
        .reset_index()
    )

    wide = wide.rename(columns={
        measure_col: "Measure",
        region_col: "Region Class",
        quadrant_col: "Quadrant",
    })
    return wide
