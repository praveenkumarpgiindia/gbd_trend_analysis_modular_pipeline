from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import pandas as pd

from . import plots, tables, transform
# from .analysis import (
#     compute_decadal_slopes,
#     country_category_timeseries,
#     country_pct_change_wide,
#     opposing_trend_quadrants,
#     two_way_fe_imid_on_cd,
# )

from .analysis import (
    compute_decadal_slopes,
    country_category_timeseries,
    country_pct_change_wide,
    country_pct_change_wide_windows,          # NEW
    opposing_trend_quadrants,
    opposing_trend_quadrants_by_window,       # NEW
    two_way_fe_imid_on_cd,
)


from .io import DEFAULT_MAPPING_SHEET_URL, Paths, build_reverse_mapping, ensure_dir, load_cause_name_mapping, read_country_region_mapping, read_csv, read_filter_config, write_csv


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the end-to-end pipeline."""

    # Inputs
    gbd_csv: str = Paths().gbd_csv
    cause_mapping_json: str = Paths().cause_mapping_json
    incidence_filter_json: str = Paths().incidence_filter_json
    prevalence_filter_json: str = Paths().prevalence_filter_json

    mapping_sheet_url: str = DEFAULT_MAPPING_SHEET_URL
    mapping_cache_csv: Optional[str] = None

    # Outputs
    temp_outputs_dir: str = Paths().temp_outputs_dir
    publication_outputs_dir: str = Paths().publication_outputs_dir

    # Modelling
    future_years: Sequence[int] = tuple(range(2022, 2051))
    recency_weights: Sequence[int] = (5, 10, 15, 20, 25)

    # Controls
    save_intermediate_csvs: bool = True
    save_table_csvs: bool = True
    show_figures: bool = True


def run_pipeline(cfg: PipelineConfig = PipelineConfig()) -> Dict[str, Any]:
    """Run the full refactored pipeline.

    Returns a dictionary of key dataframes and output file paths.
    """
    # Ensure output dirs exist
    ensure_dir(cfg.temp_outputs_dir)
    ensure_dir(cfg.publication_outputs_dir)

    # -------------------------
    # 1) Load + basic cleaning
    # -------------------------
    gbd_df = read_csv(cfg.gbd_csv)
    gbd_df = transform.drop_id_columns(gbd_df)

    cause_map = load_cause_name_mapping(cfg.cause_mapping_json)
    reverse_map = build_reverse_mapping(cause_map)
    gbd_df = transform.map_cause_name_group(gbd_df, reverse_map)
    gbd_df = transform.remove_global_location(gbd_df)

    # Country -> region mapping (Global North/South)
    mapping_df = read_country_region_mapping(
        sheet_url=cfg.mapping_sheet_url,
        local_cache_path=cfg.mapping_cache_csv,
    )
    gbd_df = transform.merge_country_region(gbd_df, mapping_df)


    # -------------------------
    # 2) Filter to incidence/prevalence
    # -------------------------
    inc_cfg = read_filter_config(cfg.incidence_filter_json)
    prev_cfg = read_filter_config(cfg.prevalence_filter_json)

    gbd_incidence_df = transform.filter_dataframe(gbd_df, config=inc_cfg)
    gbd_prevalence_df = transform.filter_dataframe(gbd_df, config=prev_cfg)

    if cfg.save_intermediate_csvs:
        write_csv(gbd_incidence_df, Path(cfg.temp_outputs_dir) / "gbd_incidence_df.csv")
        write_csv(gbd_prevalence_df, Path(cfg.temp_outputs_dir) / "gbd_prevalence_df.csv")

        # -------------------------
    # 2b) Country-level hypothesis tests (NEW)
    # -------------------------
    inc_country_ts = country_category_timeseries(gbd_incidence_df, value_col="val")
    prev_country_ts = country_category_timeseries(gbd_prevalence_df, value_col="val")

    # inc_country_pct = country_pct_change_wide(inc_country_ts, start_year=1990, end_year=2021)
    # prev_country_pct = country_pct_change_wide(prev_country_ts, start_year=1990, end_year=2021)

   


    windows = ((1990, 2021), (1990, 2000), (2001, 2010), (2011, 2021))

    inc_country_pct_windows = country_pct_change_wide_windows(inc_country_ts, windows=windows)
    prev_country_pct_windows = country_pct_change_wide_windows(prev_country_ts, windows=windows)

    # Keep your original 1990–2021 “single-window” outputs (used by existing Fig 5 scatter etc.)
    inc_country_pct = inc_country_pct_windows.query("window == '1990-2021'").copy()
    prev_country_pct = prev_country_pct_windows.query("window == '1990-2021'").copy()

     # Quadrant summary (IMIDs ↑ / CDs ↓ etc.)
    quad_inc = opposing_trend_quadrants(inc_country_pct)
    quad_prev = opposing_trend_quadrants(prev_country_pct)

    # Quadrants per window (for the new multi-window table/figures)
    quad_inc_windows = opposing_trend_quadrants_by_window(inc_country_pct_windows)
    quad_prev_windows = opposing_trend_quadrants_by_window(prev_country_pct_windows)


    # Two-way FE regressions (optional but powerful)
    fe_inc = two_way_fe_imid_on_cd(inc_country_ts, include_ncd_control=True)
    fe_prev = two_way_fe_imid_on_cd(prev_country_ts, include_ncd_control=True)

    if cfg.save_table_csvs:
        write_csv(inc_country_pct, Path(cfg.temp_outputs_dir) / "country_pct_change_incidence_1990_2021.csv")
        write_csv(prev_country_pct, Path(cfg.temp_outputs_dir) / "country_pct_change_prevalence_1990_2021.csv")
        write_csv(quad_inc, Path(cfg.temp_outputs_dir) / "country_quadrants_incidence.csv")
        write_csv(quad_prev, Path(cfg.temp_outputs_dir) / "country_quadrants_prevalence.csv")
        write_csv(fe_inc, Path(cfg.temp_outputs_dir) / "panel_fe_imid_on_cd_incidence.csv")
        write_csv(fe_prev, Path(cfg.temp_outputs_dir) / "panel_fe_imid_on_cd_prevalence.csv")

    if cfg.save_table_csvs:
        write_csv(inc_country_pct_windows, Path(cfg.temp_outputs_dir) / "country_pct_change_incidence_windows.csv")
        write_csv(prev_country_pct_windows, Path(cfg.temp_outputs_dir) / "country_pct_change_prevalence_windows.csv")
        write_csv(quad_inc_windows, Path(cfg.temp_outputs_dir) / "country_quadrants_incidence_windows.csv")
        write_csv(quad_prev_windows, Path(cfg.temp_outputs_dir) / "country_quadrants_prevalence_windows.csv")


    # -------------------------
    # 3) Aggregate to group-level summaries
    # -------------------------
    gbd_incidence_summary_df = transform.aggregate_data(
        gbd_incidence_df,
        group_col="cause_name_group",
        agg_func="mean",
        log_transform=True,
        verbose=True,
    )

    gbd_prevalence_summary_df = transform.aggregate_data(
        gbd_prevalence_df,
        group_col="cause_name_group",
        agg_func="mean",
        log_transform=True,
        verbose=True,
    )

    # -------------------------
    # 4) Figures
    # -------------------------
    fig1_paths = plots.figure1_group_trends(
        gbd_incidence_summary_df,
        gbd_prevalence_summary_df,
        out_dir=cfg.publication_outputs_dir,
        show=cfg.show_figures,
    )

    fig2_paths = plots.figure2_individual_diseases(
        gbd_incidence_df,
        gbd_prevalence_df,
        out_dir=cfg.publication_outputs_dir,
        show=cfg.show_figures,
    )

    fig3_paths = plots.figure3_decadal_regression(
        gbd_incidence_summary_df,
        gbd_prevalence_summary_df,
        out_dir=cfg.publication_outputs_dir,
        show=cfg.show_figures,
    )

    final_predictions, fig4_paths = plots.figure4_weighted_projections(
        gbd_incidence_summary_df,
        gbd_prevalence_summary_df,
        future_years=cfg.future_years,
        recency_weights=cfg.recency_weights,
        out_dir=cfg.publication_outputs_dir,
        show=cfg.show_figures,
    )

    if cfg.save_intermediate_csvs and not final_predictions.empty:
        write_csv(final_predictions, Path(cfg.temp_outputs_dir) / "final_predictions_weighted_regression.csv")

    # fig5_paths = plots.figure5_country_change_scatter(
    # inc_country_pct,
    # prev_country_pct,
    # out_dir=cfg.publication_outputs_dir,
    # show=cfg.show_figures,
    # )

    fig6_paths = plots.figure6_imid_cd_ratio_trends(
        gbd_incidence_summary_df,
        gbd_prevalence_summary_df,
        out_dir=cfg.publication_outputs_dir,
        show=cfg.show_figures,
        log_y=True,
    )

    # fig7_paths = plots.figure7_country_pct_change_heatmap(
    #     inc_country_pct,
    #     prev_country_pct,
    #     out_dir=cfg.publication_outputs_dir,
    #     show=cfg.show_figures,
    # )


    # Optional supplementary figure
    # supp_fig_paths = plots.supp_figure_country_change_distributions(
    #     inc_country_pct,
    #     prev_country_pct,
    #     out_dir=cfg.publication_outputs_dir,
    #     show=cfg.show_figures,
    # )

    supp_stage_both = plots.supp_figure_epidemiologic_stage_map_both_regions(
        gbd_incidence_df,
        gbd_prevalence_df,
        regions=("Global North", "Global South"),
        group_label="IMIDs",
        exclude_causes=(),
        slope_window=10,
        slope_eps=0.005,
        use_predictions=True,
        prediction_tau=15,
        out_dir=cfg.publication_outputs_dir,
        show=cfg.show_figures,
    )
    supp_stage_year_paths = plots.supp_figure_imid_stage_map_with_year_labels(
        gbd_incidence_summary_df,
        gbd_prevalence_summary_df,
        final_predictions=final_predictions,
        prediction_tau=15,  # keep consistent with your stage figure
        slope_window=10,    # keep consistent with your stage figure
        out_dir=cfg.publication_outputs_dir,
        show=cfg.show_figures,
    )

    # NEW: 16-panel heatmap across 4 windows
    supp_heatmap_16_paths = plots.supp_figure_country_pct_change_heatmap_16panel(
        inc_country_pct_windows,
        prev_country_pct_windows,
        out_dir=cfg.publication_outputs_dir,
        show=cfg.show_figures,
    )

    # NEW: quadrant distribution figure across windows
    supp_quad_dist_paths = plots.supp_figure_quadrant_distribution_by_window(
        quad_inc_windows,
        quad_prev_windows,
        out_dir=cfg.publication_outputs_dir,
        show=cfg.show_figures,
    )

    supp_corr_paths = plots.supp_figure_country_corr_cds_vs_imids_by_window(
    inc_country_pct_windows,
    prev_country_pct_windows,
    out_dir=cfg.publication_outputs_dir,
    show=cfg.show_figures,
    )



    # -------------------------
    # 5) Decadal means + slopes
    # -------------------------
    inc_with_decade = transform.add_decade_labels(gbd_incidence_summary_df).dropna(subset=["decade"])
    prev_with_decade = transform.add_decade_labels(gbd_prevalence_summary_df).dropna(subset=["decade"])

    inc_decade_means = (
        inc_with_decade
        .groupby(["cause_name_group", "region_class", "decade"], as_index=False)
        .agg(mean_incidence=("mean_val", "mean"), mean_log_incidence=("log_mean_val", "mean"))
    )

    prev_decade_means = (
        prev_with_decade
        .groupby(["cause_name_group", "region_class", "decade"], as_index=False)
        .agg(mean_prevalence=("mean_val", "mean"), mean_log_prevalence=("log_mean_val", "mean"))
    )

    decadal_slopes_df = compute_decadal_slopes(
        gbd_incidence_summary_df,
        value_col="mean_val",
        anchor_col="cause_name_group",
        region_col="region_class",
        year_col="year",
        decade_sep="-",
    )
    decadal_slopes_log_reg_df = compute_decadal_slopes(
    gbd_incidence_summary_df,
    value_col="log_mean_val",       # ✅ matches Figure 3
    anchor_col="cause_name_group",
    region_col="region_class",
    year_col="year",
    decade_sep="-",
    method="regression",            # ✅ regression, not endpoints
    )
    
    decadal_slopes_reg_df = compute_decadal_slopes(
    gbd_incidence_summary_df,
    value_col="mean_val",           # ✅ same scale as current Table 2
    anchor_col="cause_name_group",
    region_col="region_class",
    year_col="year",
    decade_sep="-",
    method="regression",            # ✅ regression, not endpoints
    )


    # -------------------------
    # 6) Tables
    # -------------------------
    # For individual-disease tables, build inc_sum/prev_sum at disease level
    inc_sum = transform.summarize_by_cause(transform.clean_group_labels(gbd_incidence_df))
    prev_sum = transform.summarize_by_cause(transform.clean_group_labels(gbd_prevalence_df))

    table_group_1990_2021 = tables.table_1990_2021_group(
        gbd_incidence_summary_df,
        gbd_prevalence_summary_df,
    )

    table_individual_1990_2021 = tables.table_1990_2021_individual(
        inc_sum,
        prev_sum,
    )

    table_inc_decades = tables.decade_mean_table(
        inc_decade_means,
        value_col="mean_incidence",
    )

    table_prev_decades = tables.decade_mean_table(
        prev_decade_means,
        value_col="mean_prevalence",
    )

    table_slope_diffs = tables.slope_difference_table(decadal_slopes_df)
    table_slope_diffs_regression = tables.slope_difference_table(decadal_slopes_reg_df)


    import numpy as np

    def add_apc_from_log_slope(df, slope_col="rate_of_change"):
        out = df.copy()
        out["APC_percent_per_year"] = (np.exp(out[slope_col]) - 1.0) * 100.0
        return out
    decadal_slopes_log_reg_with_apc = add_apc_from_log_slope(decadal_slopes_log_reg_df)


    table_proj_2021_2050 = (
        tables.projection_table_2021_2050(final_predictions, gbd_incidence_summary_df)
        if not final_predictions.empty
        else pd.DataFrame()
    )

    # NEW: one formatted wide quadrant table with 4 window-columns
    quad_table_long = pd.concat([
        quad_inc_windows.assign(measure="Incidence"),
        quad_prev_windows.assign(measure="Prevalence"),
    ], ignore_index=True)

    table_quadrants_multiwindow = tables.quadrant_table_multiwindow(
        quad_table_long,
        window_order=("1990-2021", "1990-2000", "2001-2010", "2011-2021"),
    )

    if cfg.save_table_csvs:
        write_csv(table_quadrants_multiwindow, Path(cfg.temp_outputs_dir) / "table_quadrants_multiwindow.csv")


    # -------------------------
    # 7) Individual-disease decadal slopes (matches notebook cell 50)
    # -------------------------
    # These are not used downstream for figures/tables, but are computed in the
    # original notebook as an additional diagnostic.
    inc_disease_log = transform.aggregate_data(
        gbd_incidence_df,
        group_col="cause_name",
        agg_func="mean",
        log_transform=True,
        verbose=False,
    )

    communicable_causes = [
        "Acute hepatitis A",
        "Diarrheal diseases",
        "HIV/AIDS",
        "Malaria",
        "Tuberculosis",
    ]
    immune_causes = [
        "Asthma",
        "Diabetes mellitus type 1",
        "Inflammatory bowel disease",
        "Multiple sclerosis",
        "Rheumatoid arthritis",
    ]
    noncommunicable_causes = [
        "Chronic respiratory diseases",
        "Diabetes mellitus type 2",
        "Ischemic heart disease",
        "Neoplasms",
        "Stroke",
    ]

    individual_disease_decadal_slopes = {
        "comm": compute_decadal_slopes(
            inc_disease_log[inc_disease_log["cause_name"].isin(communicable_causes)],
            value_col="log_mean_val",
            anchor_col="cause_name",
            region_col="region_class",
            year_col="year",
            decade_sep="-",
        ),
        "immune": compute_decadal_slopes(
            inc_disease_log[inc_disease_log["cause_name"].isin(immune_causes)],
            value_col="log_mean_val",
            anchor_col="cause_name",
            region_col="region_class",
            year_col="year",
            decade_sep="-",
        ),
        "non_comm": compute_decadal_slopes(
            inc_disease_log[inc_disease_log["cause_name"].isin(noncommunicable_causes)],
            value_col="log_mean_val",
            anchor_col="cause_name",
            region_col="region_class",
            year_col="year",
            decade_sep="-",
        ),
    }

    if cfg.save_table_csvs:
        write_csv(table_group_1990_2021, Path(cfg.temp_outputs_dir) / "table_group_1990_2021.csv")
        write_csv(table_individual_1990_2021, Path(cfg.temp_outputs_dir) / "table_individual_1990_2021.csv")
        write_csv(table_inc_decades, Path(cfg.temp_outputs_dir) / "table_incidence_decadal_means_changes.csv")
        write_csv(table_prev_decades, Path(cfg.temp_outputs_dir) / "table_prevalence_decadal_means_changes.csv")
        write_csv(table_slope_diffs, Path(cfg.temp_outputs_dir) / "table_decadal_slopes_and_deltas.csv")
        write_csv(
        table_slope_diffs_regression,
        Path(cfg.temp_outputs_dir) / "table_decadal_slopes_and_deltas_regression.csv"
        )
        write_csv(
        decadal_slopes_log_reg_with_apc,
        Path(cfg.temp_outputs_dir) / "decadal_slopes_log_regression_with_apc.csv"
        )
        if not table_proj_2021_2050.empty:
            write_csv(table_proj_2021_2050, Path(cfg.temp_outputs_dir) / "table_projection_2021_2050_by_tau.csv")
        # Optional: individual-disease decadal slopes (incidence, log-scale)
        for key, df_slopes in individual_disease_decadal_slopes.items():
            write_csv(df_slopes, Path(cfg.temp_outputs_dir) / f"table_individual_disease_decadal_slopes_{key}.csv")

    return {
        "gbd_source": gbd_df,
        "gbd_incidence": gbd_incidence_df,
        "gbd_prevalence": gbd_prevalence_df,
        "gbd_incidence_summary": gbd_incidence_summary_df,
        "gbd_prevalence_summary": gbd_prevalence_summary_df,
        "final_predictions": final_predictions,
        "inc_decade_means": inc_decade_means,
        "prev_decade_means": prev_decade_means,
        "decadal_slopes": decadal_slopes_df,
        "individual_disease_decadal_slopes": individual_disease_decadal_slopes,
        "tables": {
            "group_1990_2021": table_group_1990_2021,
            "individual_1990_2021": table_individual_1990_2021,
            "incidence_decadal": table_inc_decades,
            "prevalence_decadal": table_prev_decades,
            "slopes": table_slope_diffs,
            "projection_2021_2050": table_proj_2021_2050,
        },
        "figures": {
            "figure1": fig1_paths,
            "figure2": fig2_paths,
            "figure3": fig3_paths,
            "figure4": fig4_paths,
        },
    }


if __name__ == "__main__":
    # Allow running as a script: python -m gbd_refactor.main
    results = run_pipeline()
    print("\nPipeline complete.")
    print("Figures:")
    for k, v in results.get("figures", {}).items():
        print(f"  {k}: {v}")
