"""Postprocessing entry point: runs the calculations and the plot selected in the postprocessing YAML.

    python postprocessing/postprocessing_main.py --config config/model_parameters.yaml \
        --postprocessing-config postprocessing/postprocessing_parameters.yaml
"""
import argparse
import glob
import os
import sys
import traceback

import yaml

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from postprocessing import postprocessing_calculations as calc
from postprocessing import plots_batch, plots_single_run
from postprocessing.postprocessing_utils import read_batch_csv

# Calculation name -> runner(params, params_analysis, workers). Each walks the run subfolders of
# output_folder and writes one aggregate csv.
CALCULATIONS = {
    'cpo_utilization':         calc.run_batch_cpo_utilization,
    'parking_utilization':     calc.run_batch_parking_utilization,
    'relative_trip_time_loss': calc.run_batch_relative_trip_time_loss,
    'bet_final_activities':    calc.run_batch_bet_final_activities,
    'bet_stop_stats':          calc.run_batch_bet_stop_stats,
}

# Plot name -> plot(params, params_analysis); output_folder is one run folder.
SINGLE_RUN_PLOTS = {
    'bet_activity_plot':      plots_single_run.plot_bet_activity,
    'day_activity_plot':      plots_single_run.plot_day_activity,
    'plot_bet_tour_profiles': plots_single_run.plot_bet_tour_profiles,
    'plot_cpo_profiles':      plots_single_run.plot_cpo_profiles,
}

# Plot name -> (plot(df, params, params_analysis), aggregate csv it reads); output_folder is the batch root.
BATCH_PLOTS = {
    'plot_relative_trip_time_loss_bar':     (plots_batch.plot_relative_trip_time_loss_bar, 'relative_trip_time_loss.csv'),
    'plot_relative_trip_time_loss_boxplot': (plots_batch.plot_relative_trip_time_loss_boxplot, 'relative_trip_time_loss.csv'),
    'plot_cpo_utilization_bar':             (plots_batch.plot_cpo_utilization_bar, 'cpo_utilization.csv'),
    'plot_bet_stop_stats_bar':              (plots_batch.plot_bet_stop_stats_bar, 'bet_stop_stats.csv'),
    'plot_bet_final_activities_stacked':    (plots_batch.plot_bet_final_activities_stacked, 'bet_final_activities.csv'),
}


def find_batch_csv(output_folder, name):
    """Path of an aggregate csv: flat in output_folder or in its postprocessing/ subfolder."""
    for path in (os.path.join(output_folder, name), os.path.join(output_folder, 'postprocessing', name)):
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"{name} not found in {output_folder} or its postprocessing/ subfolder - "
                            f"run the calculation that writes it first")


def run_plot(plot, params, params_analysis):
    if plot in SINGLE_RUN_PLOTS:
        SINGLE_RUN_PLOTS[plot](params, params_analysis)
    elif plot in BATCH_PLOTS:
        plot_function, csv_name = BATCH_PLOTS[plot]
        df = read_batch_csv(find_batch_csv(params_analysis["output_folder"], csv_name))
        plot_function(df, params, params_analysis)
    else:
        print(f"ERROR: Unknown plot '{plot}'. Available: {', '.join([*SINGLE_RUN_PLOTS, *BATCH_PLOTS])}")


def run_calculations(calculations, params, params_analysis, workers):
    failed = []
    for calculation in calculations:
        if calculation not in CALCULATIONS:
            print(f"ERROR: Unknown calculation '{calculation}'. Available: {', '.join(CALCULATIONS)}")
            continue
        print(f"\n{'='*60}\nRunning calculation: {calculation}\n{'='*60}")
        try:
            CALCULATIONS[calculation](params, params_analysis, workers=workers)
        except Exception as e:
            # one broken calculation must not cost the ones after it
            traceback.print_exc()
            print(f"ERROR: calculation '{calculation}' failed, continuing with the next one.", flush=True)
            failed.append((calculation, f"{type(e).__name__}: {e}"))

    if calc.SKIPPED_RUNS:
        print(f"\nWARNING: {len(calc.SKIPPED_RUNS)} run(s) were skipped:")
        for fn_name, run, error in calc.SKIPPED_RUNS:
            print(f"  run {run} in {fn_name}: {error}")
    if failed:
        print(f"\nERROR: {len(failed)} calculation(s) failed:")
        for calculation, error in failed:
            print(f"  {calculation}: {error}")
        sys.exit(1)



if __name__ == "__main__":
    # ── Configuration ──────────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(
        prog='Analysis of ABM Simulation',
        description="Analysis of ABM Simulation of the BET charging market and generating plots.",
    )
    parser.add_argument("--config", required=True,
                        help="Path to the main model YAML config (params).")
    parser.add_argument("--postprocessing-config",
                        default="postprocessing/postprocessing_parameters.yaml",
                        help="Path to the postprocessing parameters YAML.")
    parser.add_argument("--output-folder", default=None,
                        help="Override the output_folder key in the postprocessing config.")
    parser.add_argument("--calculations", nargs="+", default=None, metavar="CALC",
                        help="Override the calculations list from the postprocessing config "
                             "(space-separated names).")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel worker processes for subfolder processing (default: 1).")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        params = yaml.safe_load(f)

    with open(args.postprocessing_config, "r") as f:
        params_analysis = yaml.safe_load(f)

    if args.output_folder is not None:
        params_analysis["output_folder"] = args.output_folder

    # ── Path detection ─────────────────────────────────────────────────────────
    output_folder = params_analysis["output_folder"]

    has_parquet = bool(
        glob.glob(os.path.join(output_folder, "cpo_state_log*.parquet")) or
        glob.glob(os.path.join(output_folder, "bet_state_log*.parquet")) or
        glob.glob(os.path.join(output_folder, "model_log*.parquet")) or
        os.path.exists(os.path.join(output_folder, "cpo_property_log.parquet")) or
        os.path.exists(os.path.join(output_folder, "bet_property_log.parquet"))
    )
    has_csv = bool(
        glob.glob(os.path.join(output_folder, "cpo_state_log*.csv")) or
        glob.glob(os.path.join(output_folder, "bet_state_log*.csv")) or
        glob.glob(os.path.join(output_folder, "model_log*.csv")) or
        os.path.exists(os.path.join(output_folder, "cpo_property_log.csv")) or
        os.path.exists(os.path.join(output_folder, "bet_property_log.csv"))
    )
    ext = "parquet" if has_parquet else ("csv" if has_csv else "parquet")

    params_analysis.update({
        "path_cpo_log":     os.path.join(output_folder, f"cpo_state_log_combined.{ext}"),
        "path_bet_log":     os.path.join(output_folder, f"bet_state_log_combined.{ext}"),
        "path_cpo_log_csv": os.path.join(output_folder, "cpo_state_log_combined.csv"),
        "path_bet_log_csv": os.path.join(output_folder, "bet_state_log_combined.csv"),
        "cpo_state_log":    os.path.join(output_folder, f"cpo_state_log*.{ext}"),
        "bet_state_log":    os.path.join(output_folder, f"bet_state_log*.{ext}"),
        "cpo_property_log": os.path.join(output_folder, f"cpo_property_log.{ext}"),
        "parking_state_log":    os.path.join(output_folder, f"parking_state_log*.{ext}"),
        "parking_property_log": os.path.join(output_folder, f"parking_property_log.{ext}"),
        "bet_property_log": os.path.join(output_folder, f"bet_property_log.{ext}"),
        "model_log":        os.path.join(output_folder, f"model_log*.{ext}"),
        "day_activity_log": os.path.join(output_folder, f"day_activity_log*.{ext}"),
    })

    plot       = params_analysis.get("plot")
    if args.calculations is not None:
        calculations = args.calculations
    else:
        # Support both a single `calculation` key and a `calculations` list.
        _calc_single = params_analysis.get("calculation")
        _calc_list   = params_analysis.get("calculations") or []
        calculations = _calc_list if _calc_list else ([_calc_single] if _calc_single else [])

    # ── Run ────────────────────────────────────────────────────────────────────
    if plot is not None:
        run_plot(plot, params, params_analysis)
    run_calculations(calculations, params, params_analysis, args.workers)
