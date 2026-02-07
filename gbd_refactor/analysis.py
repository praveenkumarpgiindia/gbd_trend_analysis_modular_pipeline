from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import linregress


@dataclass(frozen=True)
class WeightedPredictionSettings:
    future_years: np.ndarray
    recency_weights: List[int]


def weighted_wls_predictions(
    df: pd.DataFrame,
    *,
    value_col: str = "mean_val",
    year_col: str = "year",
    current_year: Optional[int] = None,
    future_years: Optional[Sequence[int]] = None,
    recency_weights: Sequence[int] = (5, 10, 15, 20, 25),
) -> pd.DataFrame:
    """Fit weighted least squares models and return predictions.

    The notebook uses weights: exp((year - current_year) / w)
    for each w in recency_weights, and predicts 2022–2050.

    Returns a dataframe with:
        year, recent_years_weight, predicted_mean_val, lower_95_ci, upper_95_ci
    """
    if value_col not in df.columns or year_col not in df.columns:
        raise KeyError(f"Expected columns '{year_col}' and '{value_col}'")

    data = df.sort_values(year_col).copy()
    years = data[year_col].to_numpy()
    if current_year is None:
        current_year = int(np.nanmax(years))

    if future_years is None:
        future_years_arr = np.arange(current_year + 1, 2051)
    else:
        future_years_arr = np.array(list(future_years), dtype=int)

    preds: List[pd.DataFrame] = []

    for w in recency_weights:
        weights = np.exp((years - current_year) / float(w))
        X = sm.add_constant(years)
        model = sm.WLS(data[value_col].to_numpy(), X, weights=weights)
        res = model.fit()

        X_future = sm.add_constant(future_years_arr)
        pred = res.predict(X_future)
        ci = res.get_prediction(X_future).summary_frame(alpha=0.05)

        preds.append(
            pd.DataFrame(
                {
                    year_col: future_years_arr,
                    "recent_years_weight": w,
                    "predicted_mean_val": pred,
                    "lower_95_ci": ci["obs_ci_lower"].to_numpy(),
                    "upper_95_ci": ci["obs_ci_upper"].to_numpy(),
                }
            )
        )

    return pd.concat(preds, ignore_index=True)


from typing import List, Optional, Sequence, Tuple
import pandas as pd
from scipy.stats import linregress

def compute_decadal_slopes(
    df: pd.DataFrame,
    *,
    value_col: str = "mean_val",
    anchor_col: str = "cause_name_group",
    region_col: str = "region_class",
    year_col: str = "year",
    decades: Sequence[Tuple[int, int]] = ((1990, 2000), (2001, 2010), (2011, 2021)),
    decade_sep: str = "-",
    method: str = "endpoints",   # "regression" or "endpoints"
) -> pd.DataFrame:
    """
    Compute slopes per decade for each (anchor, region).

    method="regression": slope from linregress(year, value) within each decade
    method="endpoints": slope = (value_end - value_start)/(end-start)
                         (uses actual values at start/end year; falls back to first/last available)
    """

    needed = [anchor_col, region_col, year_col, value_col]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    # 1) Make sure year is numeric and collapse duplicates per year (very important)
    d = df.copy()
    d[year_col] = pd.to_numeric(d[year_col], errors="coerce")
    d = d.dropna(subset=[year_col, value_col])
    d = (
        d.groupby([anchor_col, region_col, year_col], as_index=False)
         .agg(**{value_col: (value_col, "mean")})
    )

    results: List[dict] = []

    for start, end in decades:
        seg = d[(d[year_col] >= start) & (d[year_col] <= end)]
        if seg.empty:
            continue

        for (anchor, region), g in seg.groupby([anchor_col, region_col]):
            g = g.sort_values(year_col)

            if g.shape[0] < 2:
                continue

            x = g[year_col].to_numpy()
            y = g[value_col].to_numpy()

            if method.lower() == "regression":
                slope, intercept, r, p, se = linregress(x, y)
                results.append({
                    anchor_col: anchor,
                    region_col: region,
                    "decade": f"{start}{decade_sep}{end}",
                    "rate_of_change": slope,
                    "intercept": intercept,
                    "r_value": r,
                    "p_value": p,
                    "stderr": se,
                    "n_points": len(g),
                })

            elif method.lower() == "endpoints":
                # Try to use exact start/end if present, else use first/last available in that decade
                y_start = g.loc[g[year_col] == start, value_col]
                y_end   = g.loc[g[year_col] == end, value_col]

                if len(y_start) > 0 and len(y_end) > 0:
                    y0 = float(y_start.iloc[0])
                    y1 = float(y_end.iloc[0])
                    x0 = float(start)
                    x1 = float(end)
                else:
                    y0 = float(y[0]); y1 = float(y[-1])
                    x0 = float(x[0]); x1 = float(x[-1])

                slope = (y1 - y0) / (x1 - x0)

                results.append({
                    anchor_col: anchor,
                    region_col: region,
                    "decade": f"{start}{decade_sep}{end}",
                    "rate_of_change": slope,
                    "intercept": None,
                    "r_value": None,
                    "p_value": None,
                    "stderr": None,
                    "n_points": len(g),
                })
            else:
                raise ValueError("method must be 'regression' or 'endpoints'")

    return pd.DataFrame(results)


def decadal_means(
    df: pd.DataFrame,
    *,
    decade_col: str = "decade",
    group_cols: Sequence[str] = ("cause_name_group", "region_class", "decade"),
    value_col: str = "mean_val",
    log_value_col: Optional[str] = "log_mean_val",
    value_out: str = "mean_value",
    log_value_out: str = "mean_log_value",
) -> pd.DataFrame:
    """Compute per-decade means for a prepared (summary) dataframe.

    The notebook computes both raw and log means.
    """
    for c in group_cols:
        if c not in df.columns:
            raise KeyError(f"Expected column '{c}' in dataframe.")

    agg_spec = {value_out: (value_col, "mean")}
    if log_value_col is not None and log_value_col in df.columns:
        agg_spec[log_value_out] = (log_value_col, "mean")

    return df.groupby(list(group_cols), as_index=False).agg(**agg_spec)


def pct_change(a: pd.Series, b: pd.Series) -> pd.Series:
    """Percentage change from a -> b, as 100 * (b-a)/a"""
    return ((b - a) / a) * 100


# ---------------------------------------------------------------------
# Additional hypothesis-testing analyses (country-level + panel models)
# ---------------------------------------------------------------------

from typing import Dict


def country_category_timeseries(
    df: pd.DataFrame,
    *,
    value_col: str = "val",
    year_col: str = "year",
    location_col: str = "location_name",
    region_col: str = "region_class",
    group_col: str = "cause_name_group",
    agg_func: str = "mean",
) -> pd.DataFrame:
    """
    Build per-country, per-year, per-disease-category time series.

    For each (country, year, category), we average across the diseases inside that category.
    This is the country-level analogue of your disease-class aggregation logic.

    Output columns:
      location_name, region_class, year, cause_name_group, mean_val
    """
    required = [value_col, year_col, location_col, region_col, group_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"country_category_timeseries missing columns: {missing}")

    d = df[[location_col, region_col, year_col, group_col, value_col]].copy()
    d[year_col] = pd.to_numeric(d[year_col], errors="coerce")
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna(subset=[location_col, region_col, year_col, group_col, value_col])

    # Standardize disease category labels to IMIDs / Communicable Diseases / Non-communicable Diseases
    from .transform import clean_group_labels
    d = clean_group_labels(d, group_col=group_col)

    out = (
        d.groupby([location_col, region_col, year_col, group_col], as_index=False)
         .agg(mean_val=(value_col, agg_func))
    )

    return out.sort_values([region_col, location_col, group_col, year_col]).reset_index(drop=True)


def country_pct_change_wide(
    country_ts: pd.DataFrame,
    *,
    start_year: int = 1990,
    end_year: int = 2021,
    location_col: str = "location_name",
    region_col: str = "region_class",
    year_col: str = "year",
    group_col: str = "cause_name_group",
    value_col: str = "mean_val",
) -> pd.DataFrame:
    """
    Compute country-level % change (start_year -> end_year) for each disease category.

    Returns a wide dataframe with one row per country:
      location_name, region_class, IMIDs, Communicable Diseases, Non-communicable Diseases
    where each category column is the % change (1990–2021).
    """
    required = [location_col, region_col, year_col, group_col, value_col]
    missing = [c for c in required if c not in country_ts.columns]
    if missing:
        raise KeyError(f"country_pct_change_wide missing columns: {missing}")

    d = country_ts[country_ts[year_col].isin([start_year, end_year])].copy()

    # pivot to get values at start/end per (country, group)
    two_year = (
        d.pivot_table(
            index=[location_col, region_col, group_col],
            columns=year_col,
            values=value_col,
            aggfunc="mean",
        )
        .reset_index()
    )

    if start_year not in two_year.columns or end_year not in two_year.columns:
        # If a year is missing entirely in your dataset, this avoids silent failure.
        raise ValueError(
            f"Expected both years {start_year} and {end_year} in pivot, got columns: {list(two_year.columns)}"
        )

    base = pd.to_numeric(two_year[start_year], errors="coerce")
    endv = pd.to_numeric(two_year[end_year], errors="coerce")

    # %Δ = (end-start)/start * 100 ; undefined if start==0
    two_year["pct_change"] = np.where(
        base == 0,
        np.nan,
        ((endv - base) / base) * 100.0
    )

    # pivot again to wide by category
    wide = (
        two_year.pivot_table(
            index=[location_col, region_col],
            columns=group_col,
            values="pct_change",
            aggfunc="mean",
        )
        .reset_index()
    )

    wide.columns.name = None
    return wide


def opposing_trend_quadrants(
    pct_wide: pd.DataFrame,
    *,
    imid_col: str = "IMIDs",
    cd_col: str = "Communicable Diseases",
    region_col: str = "region_class",
) -> pd.DataFrame:
    """
    Classify countries into quadrants based on IMIDs and CDs percent changes:
      - IMIDs up & CDs down (most 'hygiene-hypothesis consistent' quadrant)
      - IMIDs up & CDs up
      - IMIDs down & CDs down
      - IMIDs down & CDs up

    Returns counts + percentages by region.
    """
    needed = [region_col, imid_col, cd_col]
    missing = [c for c in needed if c not in pct_wide.columns]
    if missing:
        raise KeyError(f"opposing_trend_quadrants missing columns: {missing}")

    d = pct_wide.dropna(subset=[imid_col, cd_col]).copy()

    def _quad(im, cd):
        if im >= 0 and cd < 0:
            return "IMIDs ↑ / CDs ↓"
        if im >= 0 and cd >= 0:
            return "IMIDs ↑ / CDs ↑"
        if im < 0 and cd < 0:
            return "IMIDs ↓ / CDs ↓"
        return "IMIDs ↓ / CDs ↑"

    d["quadrant"] = [
        _quad(im, cd) for im, cd in zip(d[imid_col].astype(float), d[cd_col].astype(float))
    ]

    out = (
        d.groupby([region_col, "quadrant"], as_index=False)
         .size()
         .rename(columns={"size": "n_countries"})
    )

    totals = out.groupby(region_col, as_index=False)["n_countries"].sum().rename(columns={"n_countries": "n_total"})
    out = out.merge(totals, on=region_col, how="left")
    out["pct"] = (out["n_countries"] / out["n_total"]) * 100.0
    return out.sort_values([region_col, "quadrant"]).reset_index(drop=True)


def two_way_fe_imid_on_cd(
    country_ts: pd.DataFrame,
    *,
    region: str | None = None,
    imid_group: str = "IMIDs",
    cd_group: str = "Communicable Diseases",
    ncd_group: str = "Non-communicable Diseases",
    include_ncd_control: bool = True,
    location_col: str = "location_name",
    region_col: str = "region_class",
    year_col: str = "year",
    group_col: str = "cause_name_group",
    value_col: str = "mean_val",
) -> pd.DataFrame:
    """
    Two-way fixed effects regression (country + year FE):

      log1p(IMIDs) ~ log1p(CDs) + [log1p(NCDs)] + C(country) + C(year)

    Run separately by region if `region` is provided, else runs both regions and returns both rows.

    Returns a dataframe with coefficients/p-values for the CD term (and NCD if included).
    """
    import statsmodels.formula.api as smf

    required = [location_col, region_col, year_col, group_col, value_col]
    missing = [c for c in required if c not in country_ts.columns]
    if missing:
        raise KeyError(f"two_way_fe_imid_on_cd missing columns: {missing}")

    # Pivot to wide (IMIDs, CDs, NCDs) per country-year
    wide = (
        country_ts.pivot_table(
            index=[location_col, region_col, year_col],
            columns=group_col,
            values=value_col,
            aggfunc="mean",
        )
        .reset_index()
    )
    wide.columns.name = None

    # Must have IMIDs and CDs columns
    for col in [imid_group, cd_group]:
        if col not in wide.columns:
            raise KeyError(f"Expected '{col}' column in wide panel. Available: {list(wide.columns)}")

    if include_ncd_control and ncd_group not in wide.columns:
        include_ncd_control = False  # fail safe

    # log transforms
    wide["log_imid"] = np.log1p(pd.to_numeric(wide[imid_group], errors="coerce"))
    wide["log_cd"] = np.log1p(pd.to_numeric(wide[cd_group], errors="coerce"))
    if include_ncd_control:
        wide["log_ncd"] = np.log1p(pd.to_numeric(wide[ncd_group], errors="coerce"))

    # Drop missing rows
    keep_cols = ["log_imid", "log_cd", location_col, year_col, region_col]
    if include_ncd_control:
        keep_cols.append("log_ncd")

    wide = wide.dropna(subset=keep_cols).copy()

    regions = [region] if region is not None else sorted(wide[region_col].dropna().unique().tolist())
    rows = []

    for r in regions:
        d = wide[wide[region_col] == r].copy()
        if d.empty:
            continue

        if include_ncd_control:
            formula = f"log_imid ~ log_cd + log_ncd + C({location_col}) + C({year_col})"
        else:
            formula = f"log_imid ~ log_cd + C({location_col}) + C({year_col})"

        res = smf.ols(formula, data=d).fit(cov_type="HC1")

        rows.append({
            "region": r,
            "n_obs": int(res.nobs),
            "beta_log_cd": float(res.params.get("log_cd", np.nan)),
            "se_log_cd": float(res.bse.get("log_cd", np.nan)),
            "p_log_cd": float(res.pvalues.get("log_cd", np.nan)),
            "beta_log_ncd": float(res.params.get("log_ncd", np.nan)) if include_ncd_control else np.nan,
            "p_log_ncd": float(res.pvalues.get("log_ncd", np.nan)) if include_ncd_control else np.nan,
            "include_ncd_control": bool(include_ncd_control),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Multi-window % change utilities (country-level endpoint comparisons)
# ---------------------------------------------------------------------

from typing import Iterable, Sequence, Tuple

DEFAULT_PCT_WINDOWS: Sequence[Tuple[int, int]] = (
    (1990, 2021),
    (1990, 2000),
    (2001, 2010),
    (2011, 2021),
)

def window_label(start: int, end: int) -> str:
    return f"{start}-{end}"

def country_pct_change_wide_windows(
    country_ts: pd.DataFrame,
    *,
    windows: Sequence[Tuple[int, int]] = DEFAULT_PCT_WINDOWS,
    location_col: str = "location_name",
    region_col: str = "region_class",
    year_col: str = "year",
    group_col: str = "cause_name_group",
    value_col: str = "mean_val",
) -> pd.DataFrame:
    """
    Compute country-level % change for multiple (start_year, end_year) windows.
    Returns a long-ish wide DF with a 'window' column and category columns (IMIDs, CDs, NCDs).
    """
    frames = []
    for (start_year, end_year) in windows:
        wide = country_pct_change_wide(
            country_ts,
            start_year=start_year,
            end_year=end_year,
            location_col=location_col,
            region_col=region_col,
            year_col=year_col,
            group_col=group_col,
            value_col=value_col,
        )
        wide["window"] = window_label(start_year, end_year)
        frames.append(wide)

    out = pd.concat(frames, ignore_index=True)
    # Keep a consistent column order if present
    preferred_cols = [
        location_col, region_col, "window",
        "IMIDs", "Communicable Diseases", "Non-communicable Diseases",
    ]
    cols = [c for c in preferred_cols if c in out.columns] + [c for c in out.columns if c not in preferred_cols]
    return out[cols]

def opposing_trend_quadrants_by_window(
    pct_windows: pd.DataFrame,
    *,
    window_col: str = "window",
    imid_col: str = "IMIDs",
    cd_col: str = "Communicable Diseases",
    region_col: str = "region_class",
) -> pd.DataFrame:
    """
    Run quadrant classification per window and return a long summary:
      region_class, window, quadrant, n_countries, n_total, pct
    """
    frames = []
    for w, sub in pct_windows.groupby(window_col):
        q = opposing_trend_quadrants(
            sub,
            imid_col=imid_col,
            cd_col=cd_col,
            region_col=region_col,
        )
        q[window_col] = w
        frames.append(q)

    out = pd.concat(frames, ignore_index=True)
    # nicer ordering
    quad_order = ["IMIDs ↑ / CDs ↓", "IMIDs ↑ / CDs ↑", "IMIDs ↓ / CDs ↑", "IMIDs ↓ / CDs ↓"]
    out["quadrant"] = pd.Categorical(out["quadrant"], categories=quad_order, ordered=True)
    return out.sort_values([region_col, window_col, "quadrant"]).reset_index(drop=True)

