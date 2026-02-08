from __future__ import annotations

from itertools import cycle
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from scipy.stats import linregress
from matplotlib.patches import Rectangle


from .analysis import weighted_wls_predictions
from .io import ensure_dir
from .transform import (
    FACET_ORDER,
    REGION_ORDER,
    clean_group_labels,
    prepare_dataset_for_plots,
    summarize_by_cause,
)


def _save_figure(fig: plt.Figure, out_dir: str | Path, stem: str) -> Tuple[Path, Path]:
    """Save SVG + JPG with the same conventions as the original notebook."""
    out_p = ensure_dir(out_dir)
    svg_path = out_p / f"{stem}.svg"
    jpg_path = out_p / f"{stem}.jpg"

    fig.savefig(svg_path, format="svg", dpi=300, bbox_inches="tight")
    fig.savefig(jpg_path, format="jpg", dpi=600, bbox_inches="tight")
    return svg_path, jpg_path


def figure1_group_trends(
    incidence_summary: pd.DataFrame,
    prevalence_summary: pd.DataFrame,
    *,
    out_dir: str | Path = "publication_outputs",
    stem: str = "Figure 1_11022025",
    show: bool = True,
) -> Tuple[Path, Path]:
    """Figure 1: 2x3 grid of log-mean incidence & prevalence by disease group."""
    inc_mod = clean_group_labels(incidence_summary)
    prev_mod = clean_group_labels(prevalence_summary)

    facet_order = FACET_ORDER

    fig, axes = plt.subplots(2, len(facet_order), figsize=(18, 10), sharey=True, sharex=True)

    # Incidence (top row)
    for col, cause in enumerate(facet_order):
        subset = inc_mod[inc_mod["cause_name_group"] == cause]
        for region, group in subset.groupby("region_class"):
            axes[0, col].plot(group["year"], group["log_mean_val"], label=region)

        axes[0, col].grid(True, which="major", axis="x", color="lightgray", linestyle="--", linewidth=0.6, alpha=0.7)
        axes[0, col].set_axisbelow(True)
        axes[0, col].tick_params(axis="x", labelbottom=False)

    # Prevalence (bottom row)
    for col, cause in enumerate(facet_order):
        subset = prev_mod[prev_mod["cause_name_group"] == cause]
        for region, group in subset.groupby("region_class"):
            axes[1, col].plot(group["year"], group["log_mean_val"], label=region)

        axes[1, col].grid(True, which="major", axis="x", color="lightgray", linestyle="--", linewidth=0.6, alpha=0.7)
        axes[1, col].set_axisbelow(True)
        axes[1, col].set_xlabel("Year")

    axes[0, 0].set_ylabel("Log Mean Value")
    axes[1, 0].set_ylabel("Log Mean Value")

    # Column headers
    for col, cause in enumerate(facet_order):
        bbox = axes[0, col].get_position()
        xmid = (bbox.x0 + bbox.x1) / 2
        fig.text(xmid, 0.93, cause, ha="center", va="center", fontsize=14, weight="bold")

    # Row labels
    for i, row_label in enumerate(["Incidence", "Prevalence"]):
        bbox = axes[i, 0].get_position()
        ymid = (bbox.y0 + bbox.y1) / 2
        fig.text(
            0.08,
            ymid,
            row_label,
            rotation=90,
            va="center",
            ha="center",
            fontsize=14,
            weight="bold",
            color="#333333",
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))

    plt.suptitle(
        "Trends in log-mean incidence and prevalence by disease group (Global North vs Global South)",
        fontsize=16,
        weight="bold",
    )

    plt.subplots_adjust(bottom=0.10, hspace=0.15, top=0.88)

    svg_path, jpg_path = _save_figure(fig, out_dir, stem)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return svg_path, jpg_path


def figure2_individual_diseases(
    incidence_raw: pd.DataFrame,
    prevalence_raw: pd.DataFrame,
    *,
    out_dir: str | Path = "publication_outputs",
    stem: str = "Figure 2_11022025",
    show: bool = True,
) -> Tuple[Path, Path]:
    """Figure 2: 3x4 grid of individual diseases within groups, log-mean trends."""
    inc_sum = summarize_by_cause(clean_group_labels(incidence_raw))
    prev_sum = summarize_by_cause(clean_group_labels(prevalence_raw))

    row_groups = FACET_ORDER
    col_spec = [
        ("Incidence", "Global North", inc_sum),
        ("Incidence", "Global South", inc_sum),
        ("Prevalence", "Global North", prev_sum),
        ("Prevalence", "Global South", prev_sum),
    ]

    # consistent colors across all causes
    all_causes = pd.concat([inc_sum["cause_name"], prev_sum["cause_name"]]).dropna().unique()
    palette = cycle(plt.cm.tab20.colors)
    cause_color = {c: next(palette) for c in sorted(all_causes)}

    def plot_panel(ax, df, cg, region):
        sub = df[(df["cause_name_group"] == cg) & (df["region_class"] == region)]
        for cname, g in sub.groupby("cause_name"):
            g = g.sort_values("year")
            ax.plot(g["year"], g["log_mean_val"], label=cname, color=cause_color[cname])
        ax.tick_params(axis="x", rotation=45)

    fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(18, 12), sharex=True, sharey=False)
    plt.subplots_adjust(hspace=0.40, wspace=0.22, left=0.10, right=0.86, top=0.90, bottom=0.10)

    n_rows = len(row_groups)
    for i, cg in enumerate(row_groups):
        for j, (measure, region, df_src) in enumerate(col_spec):
            ax = axes[i, j]
            plot_panel(ax, df_src, cg, region)
            ax.grid(True, which="major", axis="x", color="lightgray", linestyle="--", linewidth=0.6, alpha=0.7)

            if j == 0:
                ax.set_ylabel("Log Mean Value")
            else:
                ax.set_yticklabels([])

            if i == n_rows - 1:
                ax.set_xlabel("Year")
            else:
                ax.set_xlabel(None)
                ax.tick_params(axis="x", labelbottom=False)

        # --- sync y-limits within row only ---
        mask_inc = inc_sum["cause_name_group"] == cg
        mask_prev = prev_sum["cause_name_group"] == cg
        vals = np.concatenate([
            inc_sum.loc[mask_inc, "log_mean_val"].to_numpy(),
            prev_sum.loc[mask_prev, "log_mean_val"].to_numpy(),
        ])
        if vals.size:
            ymin, ymax = np.nanmin(vals), np.nanmax(vals)
            pad = (ymax - ymin) * 0.05 if np.isfinite(ymax - ymin) else 0.5
            for j in range(4):
                axes[i, j].set_ylim(ymin - pad, ymax + pad)

        # per-row legend (rightmost panel)
        causes_row = sorted(set(inc_sum.loc[mask_inc, "cause_name"]).union(set(prev_sum.loc[mask_prev, "cause_name"])))
        handles = [Line2D([0], [0], color=cause_color[c], lw=2) for c in causes_row]
        axes[i, 3].legend(
            handles,
            causes_row,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.00),
            borderaxespad=0.0,
            frameon=True,
            fontsize=8,
        )

    # column super-headers
    for j, text in enumerate(
        [
            "Incidence — Global North",
            "Incidence — Global South",
            "Prevalence — Global North",
            "Prevalence — Global South",
        ]
    ):
        bbox = axes[0, j].get_position()
        xmid = (bbox.x0 + bbox.x1) / 2
        fig.text(xmid, 0.935, text, ha="center", va="center", fontsize=12, weight="bold")

    # row headers (vertical)
    for i, cg in enumerate(row_groups):
        bbox = axes[i, 0].get_position()
        ymid = (bbox.y0 + bbox.y1) / 2
        fig.text(0.06, ymid, cg, rotation=90, va="center", ha="center", fontsize=12, weight="bold", color="#333333")

    plt.suptitle(
        "Trends in log-mean incidence and prevalence by individual diseases \n within disease groups (Global North vs Global South)",
        fontsize=16,
        weight="bold",
        y=1,
    )

    svg_path, jpg_path = _save_figure(fig, out_dir, stem)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return svg_path, jpg_path


def figure3_decadal_regression(
    incidence_summary: pd.DataFrame,
    prevalence_summary: pd.DataFrame,
    *,
    out_dir: str | Path = "publication_outputs",
    stem: str = "Figure3_Decadal_FinalColored",
    show: bool = True,
) -> Tuple[Path, Path]:
    """Figure 3: decadal regression on log-mean incidence & prevalence by group."""
    # Prepare datasets
    inc_df = prepare_dataset_for_plots(incidence_summary)
    prev_df = prepare_dataset_for_plots(prevalence_summary)

    sns.set_style("whitegrid")
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True, sharey=False)
    plt.subplots_adjust(hspace=0.35, wspace=0.22, left=0.11, right=0.97, top=0.93, bottom=0.14)

    grid_kwargs = dict(color="lightgray", linestyle="--", linewidth=0.6, alpha=0.7)
    common_xticks = np.arange(1990, 2022, 5)

    decades = [(1990, 2000), (2001, 2010), (2011, 2021)]

    decade_palette = {
        "Global North": {
            (1990, 2000): "#1f77b4",
            (2001, 2010): "#17becf",
            (2011, 2021): "#2ca02c",
        },
        "Global South": {
            (1990, 2000): "#ff7f0e",
            (2001, 2010): "#d62728",
            (2011, 2021): "#9467bd",
        },
    }

    def plot_decadal(ax, df, cause):
        yvals: List[float] = []
        for region in REGION_ORDER:
            data_r = df[(df["cause_name_group"] == cause) & (df["region_class"] == region)]
            for (start, end) in decades:
                seg = data_r[(data_r["year"] >= start) & (data_r["year"] <= end)].copy()
                if len(seg) < 2:
                    continue
                slope, intercept, *_ = linregress(seg["year"], seg["log_mean_val"])
                seg["pred"] = intercept + slope * seg["year"]

                color = decade_palette[region][(start, end)]

                ax.scatter(
                    seg["year"],
                    seg["log_mean_val"],
                    s=28,
                    color=color,
                    alpha=0.6,
                    edgecolors="none",
                    label=f"{region} Actual {start}-{end}" if cause == FACET_ORDER[0] else None,
                )

                ax.plot(
                    seg["year"],
                    seg["pred"],
                    color=color,
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.9,
                    label=f"{region} Regression {start}-{end}" if cause == FACET_ORDER[0] else None,
                )

                yvals.extend(seg["log_mean_val"].tolist())

        ax.grid(True, which="major", axis="x", **grid_kwargs)
        ax.set_axisbelow(True)
        ax.set_xticks(common_xticks)
        ax.tick_params(axis="x", rotation=30)
        ax.set_xlabel("Year")
        return yvals

    for i, cause in enumerate(FACET_ORDER):
        ax_inc = axes[i, 0]
        inc_vals = plot_decadal(ax_inc, inc_df, cause)
        ax_prev = axes[i, 1]
        prev_vals = plot_decadal(ax_prev, prev_df, cause)

        ax_inc.set_ylabel("Log Mean Value", fontsize=11)
        ax_prev.set_ylabel("")

        if inc_vals:
            ymin, ymax = np.nanmin(inc_vals), np.nanmax(inc_vals)
            pad = (ymax - ymin) * 0.05
            ax_inc.set_ylim(ymin - pad, ymax + pad)
        if prev_vals:
            ymin, ymax = np.nanmin(prev_vals), np.nanmax(prev_vals)
            pad = (ymax - ymin) * 0.05
            ax_prev.set_ylim(ymin - pad, ymax + pad)

    # Row headers
    for i, cause in enumerate(FACET_ORDER):
        bbox = axes[i, 0].get_position()
        ymid = (bbox.y0 + bbox.y1) / 2
        fig.text(0.055, ymid, cause, rotation=90, va="center", ha="center", fontsize=12, weight="bold", color="#333333")

    # Column headers
    for j, header in enumerate(["Incidence", "Prevalence"]):
        bbox = axes[0, j].get_position()
        xmid = (bbox.x0 + bbox.x1) / 2
        fig.text(xmid, 0.945, header, ha="center", va="center", fontsize=13, weight="bold", color="#333333")

    # Legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for ax in axes.flat:
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.07),
        fontsize=9,
        frameon=True,
        fancybox=False,
        edgecolor="black",
        facecolor="white",
        framealpha=0.6,
        title="Region and Decade",
        title_fontsize=10,
        handletextpad=0.6,
        borderpad=0.8,
    )

    plt.suptitle(
        "Decadal regression of log-mean incidence and prevalence by disease group \n (Global North vs Global South)",
        fontsize=15,
        weight="bold",
        y=1,
    )

    svg_path, jpg_path = _save_figure(fig, out_dir, stem)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return svg_path, jpg_path


def figure4_weighted_projections(
    incidence_summary: pd.DataFrame,
    prevalence_summary: pd.DataFrame,
    *,
    future_years: Optional[Sequence[int]] = None,
    recency_weights: Sequence[int] = (5, 10, 15, 20, 25),
    out_dir: str | Path = "publication_outputs",
    stem: str = "Figure4_Weighted_Predictions_Optimized",
    show: bool = True,
) -> Tuple[pd.DataFrame, Tuple[Path, Path]]:
    """Figure 4: weighted regression projections (Incidence + Prevalence)."""
    import warnings

    warnings.simplefilter(action="ignore", category=FutureWarning)

    # Global style setup
    sns.set_style("whitegrid")
    plt.rcParams.update({"axes.titlesize": 12, "axes.labelsize": 11})

    future_years_arr = np.arange(2022, 2051) if future_years is None else np.array(list(future_years), dtype=int)

    inc_df = prepare_dataset_for_plots(incidence_summary)
    prev_df = prepare_dataset_for_plots(prevalence_summary)

    cols, rows = 4, len(FACET_ORDER)
    fig, axes = plt.subplots(rows, cols, figsize=(18, rows * 3.4), sharex=True, sharey=False)
    plt.subplots_adjust(hspace=0.35, wspace=0.25, left=0.07, right=0.97, top=0.92, bottom=0.12)

    # palette = sns.color_palette("coolwarm", n_colors=len(recency_weights))
    palette = sns.color_palette("coolwarm", n_colors=len(recency_weights))

    # --- Highlight primary tau (τ=15) ---
    PRIMARY_TAU = 15
    PRIMARY_COLOR = "tab:red"     # highlight color for τ=15
    OTHER_ALPHA = 0.50            # fade other τ lines
    OTHER_LW = 1.2
    PRIMARY_LW = 1.8
    OTHER_FILL_ALPHA = 0.06
    PRIMARY_FILL_ALPHA = 0.10

    grid_kwargs = dict(color="lightgray", linestyle="--", linewidth=0.6, alpha=0.7)

    predictions: List[pd.DataFrame] = []

    def weighted_fit_plot(ax, df, cause, region, measure_name):
        data = df[(df["cause_name_group"] == cause) & (df["region_class"] == region)].sort_values("year")
        if len(data["year"].unique()) < 5:
            return

        # Observed series
        sns.lineplot(x="year", y="mean_val", data=data, ax=ax, color="black", linewidth=1.3, label="Observed")
        sns.scatterplot(x="year", y="mean_val", data=data, ax=ax, color="black", s=25, alpha=0.6, edgecolor="none")

        pred_df = weighted_wls_predictions(
            data,
            value_col="mean_val",
            year_col="year",
            future_years=future_years_arr,
            recency_weights=recency_weights,
        )

        # for idx, w in enumerate(recency_weights):
        #     seg = pred_df[pred_df["recent_years_weight"] == w].sort_values("year")
        #     color = palette[idx]
        #     ax.plot(
        #         seg["year"],
        #         seg["predicted_mean_val"],
        #         linestyle="--",
        #         color=color,
        #         linewidth=1.4,
        #         alpha=0.9,
        #         label=f"w = {w} years",
        #     )
        #     ax.fill_between(seg["year"], seg["lower_95_ci"], seg["upper_95_ci"], color=color, alpha=0.15)

        for idx, w in enumerate(recency_weights):
            seg = pred_df[pred_df["recent_years_weight"] == w].sort_values("year")
        
            # Default styling (all taus)
            color = palette[idx]
            lw = OTHER_LW
            line_alpha = OTHER_ALPHA
            fill_alpha = OTHER_FILL_ALPHA
            label = f"τ = {w} years"
        
            # Highlight τ=15
            if w == PRIMARY_TAU:
                color = PRIMARY_COLOR
                lw = PRIMARY_LW
                line_alpha = 0.5
                fill_alpha = PRIMARY_FILL_ALPHA
                label = f"τ = {w} years (primary)"
        
            ax.plot(
                seg["year"],
                seg["predicted_mean_val"],
                linestyle="--",
                color=color,
                linewidth=lw,
                alpha=line_alpha,
                label=label,
                zorder=5 if w == PRIMARY_TAU else 2,
            )
            ax.fill_between(
                seg["year"],
                seg["lower_95_ci"],
                seg["upper_95_ci"],
                color=color,
                alpha=fill_alpha,
                zorder=4 if w == PRIMARY_TAU else 1,
            )

        ###
        pred_df = pred_df.copy()
        pred_df["cause_name_group"] = cause
        pred_df["region_class"] = region
        pred_df["measure_name"] = measure_name
        predictions.append(pred_df)

    # Populate panels
    for i, cause in enumerate(FACET_ORDER):
        for j, (measure_df, measure_name) in enumerate([(inc_df, "Incidence"), (prev_df, "Prevalence")]):
            for k, region in enumerate(REGION_ORDER):
                ax = axes[i, j * 2 + k]
                weighted_fit_plot(ax, measure_df, cause, region, measure_name)

                ax.grid(True, which="major", axis="x", **grid_kwargs)
                ax.set_axisbelow(True)
                ax.set_xlim(1990, 2050)
                ax.set_xticks(np.arange(1990, 2051, 10))
                ax.tick_params(axis="x", rotation=30)
                ax.set_xlabel("Year")
                if k == 0:
                    ax.set_ylabel("Mean Value")
                else:
                    ax.set_ylabel("")

    # Sync y-lims per row for incidence vs prevalence
    for i in range(len(FACET_ORDER)):
        inc_axes = [axes[i, 0], axes[i, 1]]
        inc_ymin = min(ax.get_ylim()[0] for ax in inc_axes)
        inc_ymax = max(ax.get_ylim()[1] for ax in inc_axes)
        for ax in inc_axes:
            ax.set_ylim(inc_ymin, inc_ymax)

        prev_axes = [axes[i, 2], axes[i, 3]]
        prev_ymin = min(ax.get_ylim()[0] for ax in prev_axes)
        prev_ymax = max(ax.get_ylim()[1] for ax in prev_axes)
        for ax in prev_axes:
            ax.set_ylim(prev_ymin, prev_ymax)

    # Row headers
    for i, cause in enumerate(FACET_ORDER):
        bbox = axes[i, 0].get_position()
        ymid = (bbox.y0 + bbox.y1) / 2
        fig.text(0.005, ymid, cause, rotation=90, va="center", ha="center", fontsize=12, weight="bold", color="#333333")

    # Column headers
    col_headers = [
        "Incidence – Global North",
        "Incidence – Global South",
        "Prevalence – Global North",
        "Prevalence – Global South",
    ]
    for j, header in enumerate(col_headers):
        bbox = axes[0, j].get_position()
        xmid = (bbox.x0 + bbox.x1) / 2
        fig.text(xmid, 0.96, header, ha="center", va="center", fontsize=13, weight="bold", color="#333333")

    # Unified legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for ax in axes.flat:
        leg = ax.get_legend()
        if leg:
            leg.remove()

    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=6,
        bbox_to_anchor=(0.5, 0.015),
        fontsize=9.5,
        frameon=True,
        fancybox=True,
        edgecolor="black",
        facecolor="white",
        framealpha=0.8,
        title=(
            "Legend — ● Black dots: Observed data; "
            "Red dashed line: primary projection (τ=15); "
            "Faded dashed lines: sensitivity τ values; "
            "Shaded areas: 95% prediction intervals"
        ),
        title_fontsize=10.5,
        handletextpad=0.8,
        borderpad=0.9,
        labelspacing=0.8,
    )
    legend._legend_box.align = "left"

    plt.suptitle(
        "Weighted regression projections of incidence and prevalence by disease group (Global North vs Global South)",
        fontsize=15,
        weight="bold",
        y=1.02,
    )

    plt.tight_layout()
    svg_path, jpg_path = _save_figure(fig, out_dir, stem)

    if show:
        plt.show()
    else:
        plt.close(fig)

    final_predictions = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()

    return final_predictions, (svg_path, jpg_path)


# New addition - Exploratory
def figure5_country_change_scatter(
    incidence_pct_wide: pd.DataFrame,
    prevalence_pct_wide: pd.DataFrame,
    *,
    imid_col: str = "IMIDs",
    cd_col: str = "Communicable Diseases",
    region_col: str = "region_class",
    out_dir: str | Path = "publication_outputs",
    stem: str = "Figure5_CountryLevel_Change_IMIDs_vs_CDs",
    show: bool = True,
) -> Tuple[Path, Path]:
    """
    Scatter of country-level % change in CDs vs % change in IMIDs (1990–2021).
    Two panels: Incidence and Prevalence.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=False, sharey=False)
    plt.subplots_adjust(wspace=0.25, top=0.88, bottom=0.20)

    panels = [
        ("Incidence", incidence_pct_wide, axes[0]),
        ("Prevalence", prevalence_pct_wide, axes[1]),
    ]

    for title, df, ax in panels:
        d = df.dropna(subset=[imid_col, cd_col, region_col]).copy()

        # zero lines to show quadrants
        ax.axhline(0, color="gray", lw=1, alpha=0.7)
        ax.axvline(0, color="gray", lw=1, alpha=0.7)

        for region in REGION_ORDER:
            sub = d[d[region_col] == region].dropna(subset=[imid_col, cd_col])
            if sub.empty:
                continue

            ax.scatter(
                sub[cd_col].astype(float),
                sub[imid_col].astype(float),
                s=28,
                alpha=0.6,
                label=f"{region} (n={len(sub)})",
            )

            # regression line + r (for descriptive association)
            if len(sub) >= 3:
                lr = linregress(sub[cd_col].astype(float), sub[imid_col].astype(float))
                xs = np.linspace(sub[cd_col].min(), sub[cd_col].max(), 50)
                ys = lr.intercept + lr.slope * xs
                ax.plot(xs, ys, linestyle="--", linewidth=1.2, alpha=0.9)
                ax.text(
                    0.02, 0.98 - 0.05 * REGION_ORDER.index(region),
                    f"{region}: r={lr.rvalue:.2f}",
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=9,
                )

        ax.set_title(f"{title}: Country-level %Δ (1990–2021)")
        ax.set_xlabel("% change CDs (1990–2021)")
        ax.set_ylabel("% change IMIDs (1990–2021)")
        ax.grid(True, axis="both", linestyle="--", linewidth=0.6, alpha=0.5)

    fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04), frameon=True)
    fig.suptitle(
        "Country-level association of changes in communicable diseases vs IMIDs",
        fontsize=14,
        weight="bold",
    )

    svg_path, jpg_path = _save_figure(fig, out_dir, stem)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return svg_path, jpg_path

def figure6_imid_cd_ratio_trends(
    incidence_summary: pd.DataFrame,
    prevalence_summary: pd.DataFrame,
    *,
    imid_label: str = "IMIDs",
    cd_label: str = "Communicable Diseases",
    out_dir: str | Path = "publication_outputs",
    stem: str = "Figure6_IMIDs_to_CDs_Ratio_Trends",
    show: bool = True,
    log_y: bool = True,
) -> Tuple[Path, Path]:
    """
    Time series of IMIDs/CDs ratio by region, for Incidence and Prevalence.
    This directly visualizes whether IMIDs are rising relative to CDs.
    """
    inc = clean_group_labels(incidence_summary)
    prev = clean_group_labels(prevalence_summary)

    def _ratio_df(df: pd.DataFrame) -> pd.DataFrame:
        piv = (
            df.pivot_table(index=["year", "region_class"], columns="cause_name_group", values="mean_val")
            .reset_index()
        )
        if imid_label not in piv.columns or cd_label not in piv.columns:
            raise KeyError(f"Need columns '{imid_label}' and '{cd_label}' in pivot. Got: {list(piv.columns)}")

        piv["ratio_imid_to_cd"] = piv[imid_label] / piv[cd_label]
        return piv[["year", "region_class", "ratio_imid_to_cd"]].dropna()

    inc_r = _ratio_df(inc)
    prev_r = _ratio_df(prev)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    plt.subplots_adjust(hspace=0.25, top=0.90, bottom=0.10)

    for ax, df, title in [
        (axes[0], inc_r, "Incidence: IMIDs / Communicable Diseases"),
        (axes[1], prev_r, "Prevalence: IMIDs / Communicable Diseases"),
    ]:
        for region in REGION_ORDER:
            sub = df[df["region_class"] == region].sort_values("year")
            ax.plot(sub["year"], sub["ratio_imid_to_cd"], label=region, linewidth=1.6)

        ax.axhline(1.0, color="gray", lw=1, linestyle="--", alpha=0.7)
        ax.set_title(title)
        ax.set_ylabel("Ratio (IMIDs / CDs)")
        ax.grid(True, axis="x", linestyle="--", linewidth=0.6, alpha=0.6)

        if log_y:
            ax.set_yscale("log")

    axes[1].set_xlabel("Year")
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.02), frameon=True)
    fig.suptitle(
        "Relative burden over time: IMIDs vs Communicable diseases (Global North vs Global South)",
        fontsize=14,
        weight="bold",
    )

    svg_path, jpg_path = _save_figure(fig, out_dir, stem)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return svg_path, jpg_path


def supp_figure_country_change_distributions(
    incidence_pct_wide: pd.DataFrame,
    prevalence_pct_wide: pd.DataFrame,
    *,
    region_col: str = "region_class",
    out_dir: str | Path = "publication_outputs",
    stem: str = "SuppFig_CountryPctChange_Distributions",
    show: bool = True,
) -> Tuple[Path, Path]:
    """
    Boxplots of country-level % change (1990–2021) by category and region.
    Two panels: incidence and prevalence.
    """
    def _melt(df: pd.DataFrame, label: str) -> pd.DataFrame:
        # Treat window as an ID column if it exists (prevents it being melted as a "Disease category")
        base_id_cols = ["location_name", region_col, "window"]
        id_cols = [c for c in base_id_cols if c in df.columns]
    
        # Only melt columns that have *string* names and are not ID columns
        value_cols = [
            c for c in df.columns
            if (c not in id_cols) and isinstance(c, (str, bytes))
        ]
    
        out = df.melt(
            id_vars=id_cols,
            value_vars=value_cols,
            var_name="Disease category",
            value_name="pct_change",
        )
        out["measure"] = label
    
        # Drop missing categories (NaN is float -> triggers your exact error)
        out = out.dropna(subset=["Disease category", "pct_change", region_col])
    
        # Force categorical columns to strings to prevent matplotlib category converter crashes
        out["Disease category"] = out["Disease category"].astype(str)
        out[region_col] = out[region_col].astype(str)
    
        # If NaNs were converted to "nan" strings somewhere, remove them too
        out = out[out["Disease category"].ne("nan")]
    
        return out


    d = pd.concat([_melt(incidence_pct_wide, "Incidence"), _melt(prevalence_pct_wide, "Prevalence")], ignore_index=True)
    d = d.dropna(subset=["pct_change", region_col])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    plt.subplots_adjust(wspace=0.25, top=0.88, bottom=0.20)

    for ax, meas in zip(axes, ["Incidence", "Prevalence"]):
        sub = d[d["measure"] == meas]
       # Use global FACET_ORDER if it exists; otherwise fall back to data-driven order
        facet_order_base = globals().get("FACET_ORDER", list(pd.unique(sub["Disease category"])))
        
        # keep only string category names
        facet_order_base = [x for x in facet_order_base if isinstance(x, (str, bytes))]
        
        present = set(sub["Disease category"].astype(str).unique())
        facet_order = [x for x in facet_order_base if x in present]
        
        # fallback if none matched
        if not facet_order:
            facet_order = list(pd.unique(sub["Disease category"].astype(str)))
        sns.boxplot(data=sub, x="Disease category", y="pct_change", hue=region_col, ax=ax,order=facet_order)
        ax.axhline(0, color="gray", lw=1, linestyle="--", alpha=0.7)
        ax.set_title(f"{meas}: Country-level % change (1990–2021)")
        ax.set_xlabel("")
        ax.set_ylabel("% change (1990–2021)")
        ax.tick_params(axis="x", rotation=20)

        # remove per-axis legend; we'll add one global
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04), frameon=True)

    fig.suptitle("Country-level distributions of change", fontsize=14, weight="bold")
    svg_path, jpg_path = _save_figure(fig, out_dir, stem)

    if show:
        plt.show()
    else:
        plt.close(fig)
    return svg_path, jpg_path


def supp_figure_epidemiologic_stage_map_both_regions(
    incidence_raw: pd.DataFrame,
    prevalence_raw: pd.DataFrame,
    *,
    regions: Sequence[str] = ("Global North", "Global South"),
    group_label: str = "IMIDs",
    exclude_causes: Sequence[str] = ("Asthma",),
    slope_window: int = 10,
    slope_eps: float = 0.005,
    use_predictions: bool = True,
    prediction_tau: int = 15,
    future_years: Optional[Sequence[int]] = None,
    out_dir: str | Path = "publication_outputs",
    stem: str = "SuppFig_Epidemiologic_StageMap_IMIDs_BothRegions",
    show: bool = True,
) -> Tuple[Path, Path]:
    """
    Combined stage-map supplementary figure for both Global North and Global South.

    Layout: 2 rows (regions) x 2 cols
      - Col 1: Indexed time series (1990 = 1): incidence + prevalence
      - Col 2: Stage-plane trajectory using rolling slopes of log incidence/prevalence
    """

    def _build_year_series(raw: pd.DataFrame, region: str) -> pd.DataFrame:
        d = clean_group_labels(raw)
        s = summarize_by_cause(d)
        s = s[(s["region_class"] == region) & (s["cause_name_group"] == group_label)].copy()
        if exclude_causes:
            s = s[~s["cause_name"].isin(list(exclude_causes))].copy()

        yr = (
            s.groupby("year", as_index=False)
             .agg(mean_val=("mean_val", "mean"))
             .sort_values("year")
             .reset_index(drop=True)
        )
        yr["mean_val"] = pd.to_numeric(yr["mean_val"], errors="coerce")
        yr = yr.dropna(subset=["year", "mean_val"])
        yr = yr[yr["mean_val"] > 0].copy()
        return yr

    def _add_predictions(yr: pd.DataFrame) -> pd.DataFrame:
        if not use_predictions:
            yr = yr.copy()
            yr["source"] = "observed"
            return yr

        last_obs_year = int(yr["year"].max())
        fut = np.arange(last_obs_year + 1, 2051) if future_years is None else np.array(list(future_years), dtype=int)

        pred = weighted_wls_predictions(
            yr,
            value_col="mean_val",
            year_col="year",
            current_year=last_obs_year,
            future_years=fut,
            recency_weights=(prediction_tau,),
        ).rename(columns={"predicted_mean_val": "mean_val"})[["year", "mean_val"]]
        pred["source"] = "predicted"

        obs = yr.copy()
        obs["source"] = "observed"

        return pd.concat([obs, pred], ignore_index=True).sort_values("year").reset_index(drop=True)

    def _index_to_base(full: pd.DataFrame, base_year: int = 1990) -> pd.DataFrame:
        out = full.copy()
        base_candidates = out[(out["year"] == base_year) & (out["source"] == "observed")]["mean_val"]
        if len(base_candidates) == 0:
            first_obs_year = int(out.loc[out["source"] == "observed", "year"].min())
            base_candidates = out[(out["year"] == first_obs_year) & (out["source"] == "observed")]["mean_val"]

        base = float(base_candidates.iloc[0])
        out["index_1990"] = out["mean_val"] / base if base != 0 else np.nan
        return out

    def _rolling_log_slope(series: pd.DataFrame) -> pd.DataFrame:
        d = series.sort_values("year").copy()
        d["log_val"] = np.log(d["mean_val"].astype(float))
        years = d["year"].to_numpy(dtype=float)
        y = d["log_val"].to_numpy(dtype=float)

        rows = []
        for i in range(len(d)):
            if i < slope_window - 1:
                continue
            xs = years[i - slope_window + 1 : i + 1]
            ys = y[i - slope_window + 1 : i + 1]
            slope, intercept, r, p, se = linregress(xs, ys)
            rows.append({"year": int(years[i]), "slope": float(slope)})
        return pd.DataFrame(rows)

    def _classify_stage(inc_s: float, prev_s: float) -> str:
        inc_up = inc_s > slope_eps
        inc_stable = abs(inc_s) <= slope_eps
        prev_up = prev_s > slope_eps
        prev_stable = abs(prev_s) <= slope_eps

        if inc_up and prev_stable:
            return "Stage 1: Emergence"
        if inc_up and prev_up:
            return "Stage 2: Acceleration"
        if inc_stable and prev_up:
            return "Stage 3: Compounding prevalence"
        if inc_stable and prev_stable:
            return "Stage 4: Equilibrium"
        return "Other / Decline"

    # ---- Create layout ----
    fig, axes = plt.subplots(len(regions), 2, figsize=(14, 5.3 * len(regions)))
    if len(regions) == 1:
        axes = np.array([axes])  # normalize to 2D

    plt.subplots_adjust(wspace=0.28, hspace=0.38, top=0.90, bottom=0.10)

    for i, region in enumerate(regions):
        inc_year = _build_year_series(incidence_raw, region)
        prev_year = _build_year_series(prevalence_raw, region)

        inc_full = _index_to_base(_add_predictions(inc_year))
        prev_full = _index_to_base(_add_predictions(prev_year))

        last_obs_year = int(inc_year["year"].max())
        current_year = 2021 if 2021 <= last_obs_year else last_obs_year

        # Panel A
        axA = axes[i, 0]
        inc_obs = inc_full[inc_full["source"] == "observed"]
        prev_obs = prev_full[prev_full["source"] == "observed"]
        inc_pred = inc_full[inc_full["source"] == "predicted"]
        prev_pred = prev_full[prev_full["source"] == "predicted"]

        axA.plot(inc_obs["year"], inc_obs["index_1990"], linewidth=2.0, label="Incidence (1990=1)")
        axA.plot(prev_obs["year"], prev_obs["index_1990"], linewidth=2.0, label="Prevalence (1990=1)")

        if use_predictions and len(inc_pred) > 0:
            axA.plot(inc_pred["year"], inc_pred["index_1990"], linestyle="--", linewidth=1.7, alpha=0.9)
            axA.plot(prev_pred["year"], prev_pred["index_1990"], linestyle="--", linewidth=1.7, alpha=0.9)
            axA.axvspan(last_obs_year, int(inc_full["year"].max()), alpha=0.08)

        axA.axhline(1.0, color="gray", linestyle=":", lw=1, alpha=0.7)
        axA.axvline(current_year, color="gray", linestyle="--", lw=1, alpha=0.7)
        axA.set_title(f"{region} — Indexed trends")
        axA.set_xlabel("Year")
        axA.set_ylabel("Index (1990=1)")
        axA.grid(True, axis="x", linestyle="--", linewidth=0.6, alpha=0.6)
        axA.legend(frameon=True, loc="upper left")

        # Panel B (stage map)
        axB = axes[i, 1]
        inc_slope = _rolling_log_slope(inc_full.rename(columns={"mean_val": "mean_val"}))
        prev_slope = _rolling_log_slope(prev_full.rename(columns={"mean_val": "mean_val"}))

        stage = inc_slope.merge(prev_slope, on="year", how="inner", suffixes=("_inc", "_prev"))
        stage = stage.rename(columns={"slope_inc": "inc_slope", "slope_prev": "prev_slope"})
        stage["is_predicted"] = stage["year"] > last_obs_year
        stage["stage_label"] = [
            _classify_stage(a, b) for a, b in zip(stage["inc_slope"], stage["prev_slope"])
        ]

        # Axis limits
        x_min, x_max = float(stage["inc_slope"].min()), float(stage["inc_slope"].max())
        y_min, y_max = float(stage["prev_slope"].min()), float(stage["prev_slope"].max())
        pad_x = (x_max - x_min) * 0.15 if np.isfinite(x_max - x_min) else 0.01
        pad_y = (y_max - y_min) * 0.15 if np.isfinite(y_max - y_min) else 0.01
        axB.set_xlim(x_min - pad_x, x_max + pad_x)
        axB.set_ylim(y_min - pad_y, y_max + pad_y)

        xmin, xmax = axB.get_xlim()
        ymin, ymax = axB.get_ylim()
        eps = slope_eps

        # Stage overlays
        axB.add_patch(Rectangle((-eps, -eps), 2*eps, 2*eps, alpha=0.10, zorder=0))
        axB.add_patch(Rectangle((-eps, eps), 2*eps, max(0.0, ymax - eps), alpha=0.07, zorder=0))
        axB.add_patch(Rectangle((eps, eps), max(0.0, xmax - eps), max(0.0, ymax - eps), alpha=0.07, zorder=0))
        axB.add_patch(Rectangle((eps, -eps), max(0.0, xmax - eps), 2*eps, alpha=0.07, zorder=0))

        axB.axvline(0, color="gray", lw=1, alpha=0.5)
        axB.axhline(0, color="gray", lw=1, alpha=0.5)
        for v in [eps, -eps]:
            axB.axvline(v, color="gray", lw=1, linestyle="--", alpha=0.5)
            axB.axhline(v, color="gray", lw=1, linestyle="--", alpha=0.5)

        obs_path = stage[~stage["is_predicted"]].sort_values("year")
        pred_path = stage[stage["is_predicted"]].sort_values("year")

        axB.plot(obs_path["inc_slope"], obs_path["prev_slope"], marker="o", linewidth=1.6, alpha=0.9, label="Observed trajectory")
        if use_predictions and len(pred_path) > 0:
            axB.plot(pred_path["inc_slope"], pred_path["prev_slope"], marker="o", linestyle="--", linewidth=1.6, alpha=0.8, label=f"Predicted (τ={prediction_tau})")

        # highlight current year point
        if current_year in stage["year"].values:
            cur = stage[stage["year"] == current_year].iloc[0]
            axB.scatter([cur["inc_slope"]], [cur["prev_slope"]], s=120, marker="*", zorder=5)
            axB.text(cur["inc_slope"], cur["prev_slope"], f"  {current_year}\n  {cur['stage_label']}", ha="left", va="center", fontsize=9)

        axB.set_title(f"{region} — Stage map ({slope_window}y rolling slopes)")
        axB.set_xlabel("Incidence trend (log-slope / year)")
        axB.set_ylabel("Prevalence trend (log-slope / year)")
        axB.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
        axB.legend(frameon=True, loc="lower left")

    fig.suptitle(
        f"Epidemiologic stage visualization for {group_label} (both regions)\n"
        f"Shaded regions are conceptual; trajectories use rolling growth rates; dashed uses projections",
        fontsize=13,
        weight="bold",
    )

    svg_path, jpg_path = _save_figure(fig, out_dir, stem)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return svg_path, jpg_path



def supp_figure_imid_stage_map_with_year_labels(
    incidence_summary: pd.DataFrame,
    prevalence_summary: pd.DataFrame,
    *,
    final_predictions: Optional[pd.DataFrame] = None,
    group_label: str = "IMIDs",
    slope_window: int = 10,            # <- this is the "10y rolling slopes"
    prediction_tau: int = 15,          # <- which τ prediction to use (optional)
    years_to_label_obs: Sequence[int] = (2000, 2010, 2021),
    years_to_label_pred: Sequence[int] = (2030, 2040, 2050),
    out_dir: str | Path = "publication_outputs",
    stem: str = "SuppFig_IMIDs_StageMap_WithYearLabels",
    show: bool = True,
) -> Tuple[Path, Path]:
    """
    NEW supplementary figure:
      Row per region (Global North / Global South)
        Left: index vs year (incidence & prevalence)
        Right: stage map (10y rolling log-slopes), NOW with year labels on the path.

    Uses observed 1990–2021, and optionally predicted 2022–2050 (from final_predictions at τ=prediction_tau).
    """

    def _build_series(
        summary_df: pd.DataFrame,
        *,
        region: str,
        measure_name: str,  # "Incidence" or "Prevalence"
    ) -> pd.DataFrame:
        """Return combined observed+predicted series for one region and one measure."""
    
        df = clean_group_labels(summary_df).copy()
    
        obs = (
            df.loc[
                (df["cause_name_group"] == group_label) &
                (df["region_class"] == region),
                ["year", "mean_val"]
            ]
            .sort_values("year")
            .copy()
        )
    
        if final_predictions is None or final_predictions.empty:
            return obs
    
        fp = final_predictions.copy()
    
        pred = (
            fp.loc[
                (fp["cause_name_group"] == group_label) &
                (fp["region_class"] == region) &
                (fp["measure_name"] == measure_name) &
                (fp["recent_years_weight"] == prediction_tau),
                ["year", "predicted_mean_val"]
            ]
            .rename(columns={"predicted_mean_val": "mean_val"})
            .sort_values("year")
            .copy()
        )
    
        if pred.empty:
            return obs
    
        combined = pd.concat([obs, pred], ignore_index=True)
        combined = combined.drop_duplicates(subset=["year"], keep="first").sort_values("year")
    
        return combined


    def _rolling_log_slope(df: pd.DataFrame, *, window: int) -> pd.DataFrame:
        """
        For each year t with enough history, fit slope of log(mean_val) vs year
        over the trailing `window` years ending at t.
        """
        d = df.sort_values("year").copy()
        d = d.dropna(subset=["year", "mean_val"])
        d = d[pd.to_numeric(d["mean_val"], errors="coerce") > 0].copy()

        yrs = d["year"].astype(int).to_numpy()
        vals = pd.to_numeric(d["mean_val"], errors="coerce").to_numpy()

        logv = np.log(vals)

        out_years = []
        out_slopes = []

        for i in range(window - 1, len(yrs)):
            x = yrs[i - window + 1 : i + 1]
            y = logv[i - window + 1 : i + 1]
            if len(np.unique(x)) < 2:
                continue
            slope, intercept, r, p, se = linregress(x, y)
            out_years.append(int(yrs[i]))
            out_slopes.append(float(slope))

        return pd.DataFrame({"year": out_years, "log_slope": out_slopes})

    def _annotate_years(ax, df_xy: pd.DataFrame, years: Sequence[int], *, color: str):
        """Label selected years along the stage-map path."""
        # small alternating offsets to reduce collisions
        offsets = [(6, 6), (6, -10), (-18, 6), (-18, -10)]
        k = 0
        for y in years:
            row = df_xy[df_xy["year"] == y]
            if row.empty:
                continue
            x = float(row["inc_slope"].iloc[0])
            yy = float(row["prev_slope"].iloc[0])
            dx, dy = offsets[k % len(offsets)]
            ax.annotate(
                str(y),
                (x, yy),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=8,
                color=color,
                alpha=0.9,
            )
            k += 1

    # -----------------------------
    # Build and plot
    # -----------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex="col")
    plt.subplots_adjust(hspace=0.25, wspace=0.18, top=0.92, bottom=0.10)

    regions = ["Global North", "Global South"]

    # Stage map thresholds (keep same feel as your current stage plot)
    eps = 0.005  # "near zero" log-slope band
    x_min, x_max = -0.015, 0.015
    y_min, y_max = -0.015, 0.015

    for i, region in enumerate(regions):
        ax_ts = axes[i, 0]
        ax_stage = axes[i, 1]

        # ---- Series: observed + predicted (if available)
        inc_series = _build_series(incidence_summary, region=region, measure_name="Incidence")
        prev_series = _build_series(prevalence_summary, region=region, measure_name="Prevalence")

        # ---- Left panel: index vs year
        # index to first observed year (usually 1990)
        inc0 = float(inc_series.loc[inc_series["year"] == inc_series["year"].min(), "mean_val"].iloc[0])
        prev0 = float(prev_series.loc[prev_series["year"] == prev_series["year"].min(), "mean_val"].iloc[0])

        inc_series = inc_series.assign(index=inc_series["mean_val"] / inc0)
        prev_series = prev_series.assign(index=prev_series["mean_val"] / prev0)

        ax_ts.plot(inc_series["year"], inc_series["index"], label="Incidence index", linewidth=1.8)
        ax_ts.plot(prev_series["year"], prev_series["index"], label="Prevalence index", linewidth=1.8)

        ax_ts.axvline(2021, linestyle="--", linewidth=1.0, alpha=0.6)
        ax_ts.set_title(f"{region} — Index vs Year")
        ax_ts.set_ylabel("Index (baseline = first year)")
        ax_ts.grid(True, axis="x", linestyle="--", linewidth=0.6, alpha=0.6)
        ax_ts.legend(loc="upper left", frameon=True)

        # ---- Right panel: stage map (rolling 10y log-slopes)
        inc_s = _rolling_log_slope(inc_series[["year", "mean_val"]], window=slope_window).rename(columns={"log_slope": "inc_slope"})
        prev_s = _rolling_log_slope(prev_series[["year", "mean_val"]], window=slope_window).rename(columns={"log_slope": "prev_slope"})

        stage = inc_s.merge(prev_s, on="year", how="inner").sort_values("year")

        # Split observed vs predicted for styling (predicted years > 2021)
        stage_obs = stage[stage["year"] <= 2021].copy()
        stage_pred = stage[stage["year"] > 2021].copy()

        # Stage guide lines + shaded "compounding prevalence" band
        ax_stage.axhline(0, color="gray", lw=1, alpha=0.7)
        ax_stage.axvline(0, color="gray", lw=1, alpha=0.7)
        ax_stage.axvline(-eps, color="gray", lw=1, ls="--", alpha=0.6)
        ax_stage.axvline(+eps, color="gray", lw=1, ls="--", alpha=0.6)
        ax_stage.axhline(+eps, color="gray", lw=1, ls="--", alpha=0.35)

        # Shade Stage 3 band: incidence ~ stable (|x|<=eps) and prevalence rising (y>0)
        ax_stage.axvspan(-eps, eps, ymin=0.5, ymax=1.0, alpha=0.08)

        # Plot observed
        if not stage_obs.empty:
            ax_stage.plot(
                stage_obs["inc_slope"], stage_obs["prev_slope"],
                marker="o", linewidth=2.0, alpha=0.9,
                label="Observed trajectory"
            )
            # mark 2021
            if (stage_obs["year"] == 2021).any():
                r2021 = stage_obs.loc[stage_obs["year"] == 2021].iloc[0]
                ax_stage.scatter([r2021["inc_slope"]], [r2021["prev_slope"]], marker="*", s=180, zorder=5)
                ax_stage.annotate("2021", (float(r2021["inc_slope"]), float(r2021["prev_slope"])),
                                  textcoords="offset points", xytext=(8, 8), fontsize=9)

            # NEW: year labels (observed)
            _annotate_years(ax_stage, stage_obs, years_to_label_obs, color="black")

        # Plot predicted
        if not stage_pred.empty:
            ax_stage.plot(
                stage_pred["inc_slope"], stage_pred["prev_slope"],
                marker="o", linestyle="--", linewidth=2.0, alpha=0.9,
                label=f"Predicted (τ={prediction_tau})"
            )

            # NEW: year labels (predicted)
            _annotate_years(ax_stage, stage_pred, years_to_label_pred, color="black")

        ax_stage.set_title(f"{region} — Stage map ({slope_window}y rolling slopes)")
        ax_stage.set_xlabel("Incidence trend (log-slope / year)")
        ax_stage.set_ylabel("Prevalence trend (log-slope / year)")
        ax_stage.set_xlim(x_min, x_max)
        ax_stage.set_ylim(y_min, y_max)
        ax_stage.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
        ax_stage.legend(loc="lower left", frameon=True)

    axes[1, 0].set_xlabel("Year")
    fig.suptitle(
        "IMIDs epidemiologic stage",
        fontsize=14,
        weight="bold",
    )

    svg_path, jpg_path = _save_figure(fig, out_dir, stem)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return svg_path, jpg_path

def figure7_country_pct_change_heatmap(
    incidence_pct_wide: pd.DataFrame,
    prevalence_pct_wide: pd.DataFrame,
    *,
    region_col: str = "region_class",
    country_col: str = "location_name",
    # requested order: IMIDs, CDs, NCDs
    category_order: Sequence[str] = ("IMIDs", "Communicable Diseases", "Non-communicable Diseases"),
    out_dir: str | Path = "publication_outputs",
    stem: str = "Figure7_CountryPctChange_Heatmap_IMIDs_CDs_NCDs",
    show: bool = True,
    percentile_clip: float = 98.0,
) -> Tuple[Path, Path]:
    """
    Microarray-style heatmap of country-level % change (1990–2021) by category.

    Panels (single figure):
      Rows: Incidence, Prevalence
      Cols: Global North, Global South
      Heatmap cell: % change (1990→2021) for IMIDs, CDs, NCDs
    """

    import matplotlib as mpl

    # --- Safety checks ---
    for df_name, df in [("incidence_pct_wide", incidence_pct_wide), ("prevalence_pct_wide", prevalence_pct_wide)]:
        missing = [c for c in [region_col, country_col, *category_order] if c not in df.columns]
        if missing:
            raise KeyError(f"[figure7_country_pct_change_heatmap] {df_name} missing columns: {missing}. "
                           f"Available: {list(df.columns)}")

    # --- Build stable country ordering per region (so Inc/Prev are directly comparable) ---
    # Sort primarily by IMIDs change (descending), then CDs, then NCDs for tie-breaks.
    region_to_order: dict[str, list[str]] = {}
    for region in REGION_ORDER:
        base = incidence_pct_wide[incidence_pct_wide[region_col] == region].copy()
        if base.empty:
            region_to_order[region] = []
            continue

        base = base.sort_values(
            by=list(category_order),
            ascending=[False] * len(category_order),
            na_position="last",
        )
        region_to_order[region] = base[country_col].astype(str).tolist()

    # --- Compute global color scaling (shared colorbar) ---
    all_vals = pd.concat(
        [
            incidence_pct_wide[list(category_order)],
            prevalence_pct_wide[list(category_order)],
        ],
        ignore_index=True,
    ).to_numpy()

    all_vals = all_vals.astype(float)
    all_vals = all_vals[np.isfinite(all_vals)]
    if all_vals.size == 0:
        raise ValueError("[figure7_country_pct_change_heatmap] No finite values to plot.")

    vmax = float(np.nanpercentile(np.abs(all_vals), percentile_clip))
    vmax = max(vmax, 1.0)  # prevent degenerate scaling
    vmin = -vmax

    # Colormap with missing values shown as light gray
    cmap = mpl.cm.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#f0f0f0")

    # Figure sizing: scale height by max number of rows in any panel
    n_north = int((incidence_pct_wide[region_col] == "Global North").sum())
    n_south = int((incidence_pct_wide[region_col] == "Global South").sum())
    max_rows = max(n_north, n_south, 1)
    fig_h = max(7.5, 0.055 * max_rows + 2.5)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, fig_h), sharex=False, sharey=False)
    plt.subplots_adjust(left=0.08, right=0.90, top=0.92, bottom=0.08, wspace=0.18, hspace=0.18)

    # Display labels (optional prettification)
    display_colnames = {
        "IMIDs": "IMIDs",
        "Communicable Diseases": "CDs",
        "Non-communicable Diseases": "NCDs",
    }

    def _panel_heatmap(ax, df: pd.DataFrame, measure: str, region: str):
        sub = df[df[region_col] == region].copy()
        if sub.empty:
            ax.set_axis_off()
            ax.set_title(f"{measure} — {region}\n(no data)")
            return None

        sub[country_col] = sub[country_col].astype(str)

        # Apply region-specific ordering (from incidence ordering)
        order = region_to_order.get(region, [])
        if order:
            sub = sub.set_index(country_col).reindex(order)
        else:
            sub = sub.set_index(country_col).sort_index()

        mat = sub[list(category_order)].astype(float)

        # Clip for stable visualization + mask NaN
        mat_clip = mat.clip(lower=vmin, upper=vmax)
        mask = mat_clip.isna()

        hm = sns.heatmap(
            mat_clip,
            ax=ax,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            center=0,
            mask=mask,
            cbar=False,
            yticklabels=False,  # microarray style
            xticklabels=[display_colnames.get(c, c) for c in category_order],
            linewidths=0.0,
        )

        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=0)

        ax.set_title(f"{measure} — {region} (n={mat.shape[0]})", fontsize=11, weight="bold")
        return hm.collections[0]  # mappable for colorbar

    # Row 0 = Incidence, Row 1 = Prevalence
    mappables = []
    m = _panel_heatmap(axes[0, 0], incidence_pct_wide, "Incidence", "Global North");  mappables.append(m)
    m = _panel_heatmap(axes[0, 1], incidence_pct_wide, "Incidence", "Global South");  mappables.append(m)
    m = _panel_heatmap(axes[1, 0], prevalence_pct_wide, "Prevalence", "Global North"); mappables.append(m)
    m = _panel_heatmap(axes[1, 1], prevalence_pct_wide, "Prevalence", "Global South"); mappables.append(m)

    # Shared colorbar
    mappable = next((mm for mm in mappables if mm is not None), None)
    if mappable is not None:
        cax = fig.add_axes([0.92, 0.20, 0.02, 0.60])  # [left, bottom, width, height]
        cb = fig.colorbar(mappable, cax=cax)
        cb.set_label("% change (1990→2021)", rotation=90)

    fig.suptitle(
        "Country-level % change (1990–2021) in IMIDs, CDs and NCDs",
        fontsize=13.5,
        weight="bold",
        y=0.98,
    )

    svg_path, jpg_path = _save_figure(fig, out_dir, stem)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return svg_path, jpg_path


def supp_figure_country_pct_change_heatmap_16panel(
    inc_pct_windows: pd.DataFrame,
    prev_pct_windows: pd.DataFrame,
    *,
    windows_order: Sequence[str] = ("1990-2021", "1990-2000", "2001-2010", "2011-2021"),
    out_dir: str | Path = "publication_outputs",
    stem: str = "SuppFig_CountryPctChange_Heatmap_16Panel",
    show: bool = True,
    region_order: Sequence[str] = ("Global North", "Global South"),
) -> Tuple[Path, Path]:
    """
    16 panels = 4 rows (Inc North, Inc South, Prev North, Prev South) x 4 windows
    Heatmap cells are country-level %Δ for [IMIDs, CDs, NCDs].
    """
    # --- unify and standardize columns ---
    def _prep(df: pd.DataFrame, measure: str) -> pd.DataFrame:
        out = df.copy()
        out["measure"] = measure
        # shorten disease headers for axes
        rename_map = {
            "Communicable Diseases": "CDs",
            "Non-communicable Diseases": "NCDs",
        }
        for k, v in rename_map.items():
            if k in out.columns:
                out = out.rename(columns={k: v})
        return out

    d = pd.concat([_prep(inc_pct_windows, "Incidence"), _prep(prev_pct_windows, "Prevalence")], ignore_index=True)

    needed_cols = ["location_name", "region_class", "window", "measure", "IMIDs", "CDs", "NCDs"]
    missing = [c for c in needed_cols if c not in d.columns]
    if missing:
        raise KeyError(f"Missing columns for heatmap: {missing}. Available: {list(d.columns)}")

    # --- global color scaling (robust to outliers) ---
    vals = d[["IMIDs", "CDs", "NCDs"]].to_numpy().ravel()
    vmax = float(np.nanpercentile(np.abs(vals), 95)) if np.isfinite(np.nanpercentile(np.abs(vals), 95)) else 100.0
    vmax = max(vmax, 10.0)  # avoid tiny scales

    # --- define a stable country order per region (using 1990-2021 IMIDs as reference) ---
    country_order = {}
    for region in region_order:
        ref = d[(d["measure"] == "Incidence") & (d["window"] == windows_order[0]) & (d["region_class"] == region)].copy()
        if ref.empty:
            country_order[region] = sorted(d[d["region_class"] == region]["location_name"].dropna().unique().tolist())
        else:
            ref["IMIDs"] = pd.to_numeric(ref["IMIDs"], errors="coerce")
            country_order[region] = (
                ref.sort_values("IMIDs", ascending=False)["location_name"].dropna().tolist()
            )

    # --- layout: 4 rows x 4 cols ---
    row_specs = [
        ("Incidence", "Global North"),
        ("Incidence", "Global South"),
        ("Prevalence", "Global North"),
        ("Prevalence", "Global South"),
    ]

    sns.set_style("white")
    fig = plt.figure(figsize=(22, 18))
    gs = fig.add_gridspec(nrows=4, ncols=4, wspace=0.10, hspace=0.18)

    cmap = sns.color_palette("coolwarm", as_cmap=True)
    try:
        cmap.set_bad(color="lightgray")
    except Exception:
        pass

    # one shared colorbar
    cbar_ax = fig.add_axes([0.93, 0.15, 0.015, 0.70])

    for r, (measure, region) in enumerate(row_specs):
        for c, win in enumerate(windows_order):
            ax = fig.add_subplot(gs[r, c])

            sub = d[(d["measure"] == measure) & (d["region_class"] == region) & (d["window"] == win)].copy()
            if sub.empty:
                ax.axis("off")
                continue

            mat = sub.set_index("location_name")[["IMIDs", "CDs", "NCDs"]]
            mat = mat.reindex(country_order[region])

            # Show y tick labels only in first column, and downsample them
            # ytick = (c == 0)
            # sns.heatmap(
            #     mat,
            #     ax=ax,
            #     cmap=cmap,
            #     center=0,
            #     vmin=-vmax,
            #     vmax=vmax,
            #     cbar=(r == 0 and c == len(windows_order) - 1),
            #     cbar_ax=cbar_ax if (r == 0 and c == len(windows_order) - 1) else None,
            #     yticklabels=ytick,
            #     xticklabels=True,
            # )

            # ax.set_xlabel("")
            # ax.set_ylabel("")
            # ax.tick_params(axis="x", rotation=0)

            # if ytick:
            #     step = 5 if region == "Global North" else 10
            #     labels = ax.get_yticklabels()
            #     for i, lab in enumerate(labels):
            #         if i % step != 0:
            #             lab.set_visible(False)
            #     ax.set_ylabel(f"{measure}\n{region}", fontsize=10, weight="bold")

            sns.heatmap(
                mat,
                ax=ax,
                cmap=cmap,
                center=0,
                vmin=-vmax,
                vmax=vmax,
                cbar=(r == 0 and c == len(windows_order) - 1),
                cbar_ax=cbar_ax if (r == 0 and c == len(windows_order) - 1) else None,
                yticklabels=False,     # <- ALWAYS OFF (no country labels)
                xticklabels=True,
            )
            
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_yticks([])         # <- removes ticks entirely (extra-safe)
            ax.tick_params(axis="x", rotation=0)
            
            # If you still want row labels (Incidence/Prevalence + Region), keep them on first column:
            if c == 0:
                ax.set_ylabel(f"{measure}\n{region}", fontsize=10, weight="bold")


            if r == 0:
                ax.set_title(win, fontsize=12, weight="bold")

    cbar_ax.set_ylabel("% change (end vs start)", rotation=90)

    fig.suptitle(
        "Country-level % change in disease burden\n"
        "by region, measure (incidence/prevalence)",
        fontsize=15,
        weight="bold",
        y=0.995,
    )

    svg_path, jpg_path = _save_figure(fig, out_dir, stem)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return svg_path, jpg_path


def supp_figure_quadrant_distribution_by_window(
    quad_inc: pd.DataFrame,
    quad_prev: pd.DataFrame,
    *,
    windows_order: Sequence[str] = ("1990-2021", "1990-2000", "2001-2010", "2011-2021"),
    out_dir: str | Path = "publication_outputs",
    stem: str = "SuppFig_QuadrantDistribution_ByWindow",
    show: bool = True,
) -> Tuple[Path, Path]:
    """
    4 panels: (Incidence/Prevalence) x (Global North/Global South)
    x-axis = window; stacked bars = quadrant percentages.
    """
    quad_order = ["IMIDs ↑ / CDs ↓", "IMIDs ↑ / CDs ↑", "IMIDs ↓ / CDs ↑", "IMIDs ↓ / CDs ↓"]

    d = pd.concat([
        quad_inc.assign(measure="Incidence"),
        quad_prev.assign(measure="Prevalence"),
    ], ignore_index=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True)
    plt.subplots_adjust(hspace=0.30, wspace=0.20, bottom=0.18)

    for i, meas in enumerate(["Incidence", "Prevalence"]):
        for j, region in enumerate(["Global North", "Global South"]):
            ax = axes[i, j]
            sub = d[(d["measure"] == meas) & (d["region_class"] == region)].copy()

            piv = (
                sub.pivot_table(index="window", columns="quadrant", values="pct", aggfunc="first")
                .reindex(index=list(windows_order), columns=quad_order)
                .fillna(0.0)
            )

            bottom = np.zeros(len(piv))
            for q in quad_order:
                vals = piv[q].to_numpy()
                ax.bar(piv.index, vals, bottom=bottom, label=q if (i == 0 and j == 0) else None)
                bottom += vals

            ax.set_title(f"{meas} — {region}", fontsize=12, weight="bold")
            ax.set_ylim(0, 100)
            ax.tick_params(axis="x", rotation=25)
            if j == 0:
                ax.set_ylabel("% of countries")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.02))

    fig.suptitle("Quadrant distribution across time windows (country-level % change sign)", fontsize=14, weight="bold")
    svg_path, jpg_path = _save_figure(fig, out_dir, stem)

    if show:
        plt.show()
    else:
        plt.close(fig)
    return svg_path, jpg_path

def supp_figure_country_corr_cds_vs_imids_by_window(
    inc_pct_windows: pd.DataFrame,
    prev_pct_windows: pd.DataFrame,
    *,
    region_col: str = "region_class",
    window_col: str = "window",
    country_col: str = "location_name",
    windows_order: Sequence[str] = ("1990-2021", "1990-2000", "2001-2010", "2011-2021"),
    region_order: Sequence[str] = ("Global North", "Global South"),
    out_dir: str | Path = "publication_outputs",
    stem: str = "SuppFig_Corr_CDs_vs_IMIDs_ByWindow",
    show: bool = True,
) -> Tuple[Path, Path]:
    """
    Supplementary figure:
      2 rows (Incidence, Prevalence) x 4 cols (time windows)
      Scatter: x=%Δ CDs, y=%Δ IMIDs, colored by region.
      Annotates Pearson r (and n) per region in each panel.
    """

    def _standardize_cols(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        # If your window tables still have long names, standardize them
        rename_map = {}
        if "Communicable Diseases" in out.columns and "CDs" not in out.columns:
            rename_map["Communicable Diseases"] = "CDs"
        if "Non-communicable Diseases" in out.columns and "NCDs" not in out.columns:
            rename_map["Non-communicable Diseases"] = "NCDs"
        if rename_map:
            out = out.rename(columns=rename_map)

        return out

    inc = _standardize_cols(inc_pct_windows)
    prev = _standardize_cols(prev_pct_windows)

    # ---- validate required columns ----
    required = [country_col, region_col, window_col, "IMIDs", "CDs"]
    for name, df in [("inc_pct_windows", inc), ("prev_pct_windows", prev)]:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise KeyError(
                f"[supp_figure_country_corr_cds_vs_imids_by_window] {name} missing columns: {missing}. "
                f"Available: {list(df.columns)}"
            )

    # ---- combine long ----
    d = pd.concat(
        [
            inc.assign(measure="Incidence"),
            prev.assign(measure="Prevalence"),
        ],
        ignore_index=True,
    )

    # numeric safety
    d["IMIDs"] = pd.to_numeric(d["IMIDs"], errors="coerce")
    d["CDs"] = pd.to_numeric(d["CDs"], errors="coerce")
    d[region_col] = d[region_col].astype(str)
    d[window_col] = d[window_col].astype(str)

    # ---- figure layout (2 x 4) ----
    fig, axes = plt.subplots(
        2, len(windows_order),
        figsize=(4.6 * len(windows_order), 8.2),
        sharex=False, sharey=False
    )
    plt.subplots_adjust(wspace=0.25, hspace=0.25, bottom=0.16, top=0.90)

    legend_handles = None
    legend_labels = None

    for r, meas in enumerate(["Incidence", "Prevalence"]):
        for c, win in enumerate(windows_order):
            ax = axes[r, c]

            sub = d[(d["measure"] == meas) & (d[window_col] == win)].copy()
            sub = sub.dropna(subset=["CDs", "IMIDs", region_col])

            if sub.empty:
                ax.set_axis_off()
                ax.set_title(f"{win}\n(no data)")
                continue

            # plot (put legend only once, then extract handles/labels)
            want_legend = (legend_handles is None)
            p = sns.scatterplot(
                data=sub,
                x="CDs",
                y="IMIDs",
                hue=region_col,
                hue_order=list(region_order),
                ax=ax,
                alpha=0.75,
                s=35,
                legend=want_legend,
            )

            # capture legend once, then remove per-axes legend
            if want_legend:
                leg = ax.get_legend()
                if leg is not None:
                    legend_handles, legend_labels = ax.get_legend_handles_labels()
                    leg.remove()
            else:
                leg = ax.get_legend()
                if leg is not None:
                    leg.remove()

            # zero lines (quadrant guides)
            ax.axvline(0, color="gray", lw=1, alpha=0.6)
            ax.axhline(0, color="gray", lw=1, alpha=0.6)

            # annotate Pearson r per region
            lines = []
            for region in region_order:
                tmp = sub[sub[region_col] == region].dropna(subset=["CDs", "IMIDs"])
                n = int(tmp.shape[0])
                if n >= 2:
                    r_val = float(tmp["CDs"].corr(tmp["IMIDs"]))
                    lines.append(f"{region}: r={r_val:.2f} (n={n})")
                else:
                    lines.append(f"{region}: r=NA (n={n})")

            ax.text(
                0.02, 0.98,
                "\n".join(lines),
                transform=ax.transAxes,
                ha="left", va="top",
                fontsize=9,
            )

            # Titles/labels
            if r == 0:
                ax.set_title(win, fontsize=12, weight="bold")
            if c == 0:
                ax.set_ylabel(f"{meas}\n%Δ IMIDs")
            else:
                ax.set_ylabel("")
            ax.set_xlabel("%Δ CDs")

            ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)

    # global legend
    if legend_handles is not None and legend_labels is not None:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="lower center",
            ncol=len(region_order),
            frameon=True,
            bbox_to_anchor=(0.5, 0.05),
        )

    fig.suptitle(
        "Country-level association: %Δ CDs vs %Δ IMIDs (Pearson r) across time windows",
        fontsize=14,
        weight="bold",
        y=0.97,
    )

    svg_path, jpg_path = _save_figure(fig, out_dir, stem)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return svg_path, jpg_path
