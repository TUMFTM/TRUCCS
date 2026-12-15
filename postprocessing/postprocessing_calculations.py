"""Calculations over the runs of a batch: each run_batch_* walks the run subfolders of output_folder
and writes one aggregate csv (plus per-run csv files)."""
import os
import sys
import json
import numpy as np
import yaml
import pandas as pd
import ast
import gc
import glob
import traceback
from concurrent.futures import ProcessPoolExecutor

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.enums import BETActivity
from postprocessing.postprocessing_utils import (
    convert_json_columns,
    prepare_dataframe_columns,
    prepare_model_log_dataframe,
    read_properties_file,
    extract_index,
    get_simulation_start_time,
)


# ── Batch helpers (run subfolders, parameter rows, csv writing) ───────────────

# Runs a batch calculation could not process, as (calculation function, run folder, error) -
# postprocessing_main.py prints them as a summary at the end.
SKIPPED_RUNS = []


def _process_subfolder_safely(job):
    """Run one per-run worker; an exception becomes ('error', message) instead of propagating."""
    fn, args = job
    try:
        return ('ok', fn(args))
    except Exception as e:
        traceback.print_exc()
        return ('error', f"{type(e).__name__}: {e}")


def _map_subfolders(fn, job_args, workers=1):
    """Apply the per-run worker fn to every job (job[0] is the run folder), in parallel for
    workers > 1. A run that raises - missing or truncated log file, ... - is skipped with a
    warning and yields None, like a run without data, so the other runs still get processed.
    """
    jobs = [(fn, a) for a in job_args]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            outcomes = list(executor.map(_process_subfolder_safely, jobs))
    else:
        outcomes = [_process_subfolder_safely(j) for j in jobs]

    results = []
    for args, (status, value) in zip(job_args, outcomes):
        if status == 'ok':
            results.append(value)
            continue
        run = os.path.basename(str(args[0]).rstrip('/'))
        print(f"WARNING: skipping run {run} in {fn.__name__}: {value}", flush=True)
        SKIPPED_RUNS.append((fn.__name__, run, value))
        results.append(None)
    return results


def _get_subfolders(output_folder, params_analysis):
    """Return sorted numeric subfolders of output_folder, optionally restricted via
    the `subfolders_to_include` config key (list of run-id strings/ints)."""
    subfolders = sorted(glob.glob(os.path.join(output_folder, "*/")))
    restrict = params_analysis.get("subfolders_to_include")
    if restrict:
        allowed = {str(r) for r in restrict}
        subfolders = [sf for sf in subfolders if os.path.basename(sf.rstrip('/')) in allowed]
    return subfolders


def _to_csv_atomic(df, path, **kwargs):
    """df.to_csv(path) that never leaves a truncated file behind.

    to_csv opens the target for writing (truncating it to 0 bytes) and only then streams the
    rows out, so an interrupted write - a killed process, a full disk, a hiccup on the drvfs
    mount the outputs live on - leaves a 0-byte file that later reads blow up on
    (pandas.errors.EmptyDataError) or silently treat as "no data for this run". Writing to a
    temp file next to the target and renaming it over only once it is complete makes the
    replacement atomic: the old file survives a failed write instead of being destroyed by it.
    """
    tmp_path = f"{path}.tmp{os.getpid()}"
    try:
        df.to_csv(tmp_path, **kwargs)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _load_batch_params(params_analysis):
    """Load the parameter variation YAML and return (batch_data, varied_param_names)."""
    batch_param_file = params_analysis.get("parameter_variation")
    with open(batch_param_file, "r") as f:
        batch_data = yaml.safe_load(f)
    varied_param_names = list(dict.fromkeys(k for row in batch_data for k in row.keys())) if batch_data else []
    print(f"Identified varied parameters for naming: {varied_param_names}")
    return batch_data, varied_param_names


def _save_batch_results(results, varied_param_names, output_csv, result_columns):
    """Sort, build DataFrame, and save batch results to CSV."""
    results.sort(key=lambda x: int(x[0]))
    df_out = pd.DataFrame(results, columns=["simulation_run_name"] + varied_param_names + result_columns)
    df_out['simulation_run_name'] = pd.to_numeric(df_out['simulation_run_name'], errors='coerce')
    df_out.sort_values("simulation_run_name").to_csv(output_csv, index=False)
    print(f"SUCCESS: Results saved to: {output_csv}")


def _load_agent_powertrain_types(params_analysis):
    """Load property log; return {agent_id: powertrain_type ('ice'/'electric')}.

    Profile assignment is fixed per agent_id and reused every day (see main.py), so any
    single day's property log carries the correct value for every agent - same file/
    pattern as _load_agent_segs_raw.
    """
    prop = read_properties_file(params_analysis['bet_property_log'])
    if 'powertrain_type' not in prop.columns:
        return {}
    powertrain_by_agent = dict(zip(prop['AgentID'], prop['powertrain_type']))
    del prop
    gc.collect()
    return powertrain_by_agent


# ── Diesel baseline matching ──────────────────────────────────────────────────

def _is_diesel_run(parameter_row, subfolder=None, params=None):
    """Return True if this batch row represents a diesel (ICE/zero-consumption) baseline.

    powertrain_type now lives per vehicle profile rather than as a top-level batch parameter, so
    diesel-ness is determined by which profile(s) carry nonzero share in this run's
    vehicle_profile_shares, read from the resolved vehicle YAML the batch runner writes into the
    run's own output folder (so per-run vehicle overrides are reflected correctly).

    vehicle_profile_shares itself is read from the run's resolved config_run.yaml rather than the
    raw parameter_row: a batch row that doesn't override vehicle_profile_shares silently inherits
    the base config's default, so the raw row alone can't be trusted to reflect what actually ran.
    Falls back to the raw row only if config_run.yaml is missing (e.g. older runs predating it).

    Not every run has a per-run vehicle YAML copy in its subfolder (e.g. runs launched directly
    via main.py rather than through a batch runner). For those, falls back to the base
    truck_profiles_path - from config_run.yaml if present, else from `params` (the main model
    config passed to postprocessing via --config) - the same directory main.py itself reads
    profiles from.
    """
    shares = None
    truck_profiles_path = None
    if subfolder is not None:
        config_run_path = os.path.join(subfolder, "config_run.yaml")
        if os.path.exists(config_run_path):
            with open(config_run_path) as f:
                run_config = yaml.safe_load(f)
            shares = run_config.get('vehicle_profile_shares')
            truck_profiles_path = run_config.get('truck_profiles_path')
    if shares is None:
        shares = parameter_row.get('vehicle_profile_shares')
    if truck_profiles_path is None:
        truck_profiles_path = (params or {}).get('truck_profiles_path')
    if shares and subfolder is not None:
        active_profiles = [p for p, s in shares.items() if s and float(s) > 0]
        if not active_profiles:
            return False
        powertrain_types = []
        for profile in active_profiles:
            vehicle_yaml_path = os.path.join(subfolder, f"{profile}.yaml")
            if not os.path.exists(vehicle_yaml_path):
                if not truck_profiles_path:
                    continue
                vehicle_yaml_path = os.path.join(truck_profiles_path, f"{profile}.yaml")
                if not os.path.exists(vehicle_yaml_path):
                    continue
            with open(vehicle_yaml_path) as f:
                vehicle_data = yaml.safe_load(f)
            powertrain_types.append(vehicle_data.get('powertrain_type'))
        if powertrain_types:
            return all(pt == 'ice' for pt in powertrain_types)
    # Legacy fallback for older batch runs that predate vehicle_profile_shares overrides.
    cons = parameter_row.get('consumption_parametrization', None)
    if cons is None:
        return False
    if isinstance(cons, list) and len(cons) == 2:
        return float(cons[0]) == 0.0 and float(cons[1]) == 0.0
    return False


def batch_value_key(value):
    """Hashable, NaN-safe representation of a batch-parameter value for equality matching.

    A missing/NaN value and an explicit False are treated as equal: batch
    parameter rows sometimes omit a boolean flag (e.g. override_n_parking_spots)
    entirely instead of writing it out as False, so both spellings must
    normalize to the same key or an electric run gets spuriously unmatched
    against a diesel row that only differs in whether the flag was written
    out explicitly.
    """
    if isinstance(value, float) and pd.isna(value):
        value = None
    if value is None or value is False:
        return False
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, default=str)
    return value


def diesel_baseline_structural_keys(df_diesel, varied_param_names, params_analysis, n_bet_col, share_col):
    """Batch parameters (besides electrification share) that distinguish diesel/ICE
    baseline variants from one another - e.g. override_n_parking_spots/n_parking_spots
    or allow_reparking_after_charging in batch_parameters_man.yaml, where the parameter
    file defines several ICE baseline runs under different operating assumptions.
    An electric run must be compared against the diesel run sharing those assumptions,
    not just any diesel run. Auto-detected from whichever parameter_variation keys
    actually differ across the diesel rows in *this* batch file, so it adapts to
    whatever batch file is configured. Override explicitly via
    `diesel_baseline_match_keys` in the postprocessing parameters file if
    auto-detection picks up an unwanted key (or misses one, e.g. a structural
    parameter that happens to take the same value across all diesel rows in a batch).
    Used by relative_trip_time_loss."""
    configured_match_keys = params_analysis.get('diesel_baseline_match_keys')
    if configured_match_keys is not None:
        return list(configured_match_keys)
    non_structural = {n_bet_col, share_col}
    return [
        k for k in varied_param_names
        # nunique() drops None/NaN by default, which would hide exactly the keys we
        # care about (e.g. override_n_parking_spots is unset/NaN on most diesel rows
        # and True on only one) - compare via a plain set instead.
        if k not in non_structural and len(set(df_diesel[k].apply(batch_value_key))) > 1
    ]


# With unconstrained parking (override_n_parking_spots True and both spot counts
# set), charger power can't create a parking/queueing bottleneck to differ against,
# so these keys are dropped from the match - every electric run at that parking
# config matches the single diesel baseline regardless of its charger power.
_POWER_KEYS_IGNORED_WHEN_UNCONSTRAINED = {'mcs_power_max', 'ccs_power_max', 'lpc_power_max'}


def diesel_baseline_match_key(row, n_bet_col, share_col, structural_keys):
    """Key under which an electric batch row finds its diesel/ICE baseline row (and vice versa):
    (electrification level, tuple of structural parameter values)."""
    if n_bet_col and pd.notna(row.get(n_bet_col)):
        electrification_key = ('n_bet', float(row[n_bet_col]))
    elif share_col and pd.notna(row.get(share_col)):
        electrification_key = ('share', float(row[share_col]))
    else:
        # Electrification rate not varied - every electric run shares the same
        # baseline for this part of the key (structural_keys still disambiguates
        # between diesel variants below).
        electrification_key = '_single_baseline'
    ignore_power_keys = (
        bool(row.get('override_n_parking_spots'))
        and pd.notna(row.get('n_parking_spots'))
        and pd.notna(row.get('n_parking_spots_operating_cpo'))
    )
    structural_key = tuple(
        None if (k in _POWER_KEYS_IGNORED_WHEN_UNCONSTRAINED and ignore_power_keys) else batch_value_key(row.get(k))
        for k in structural_keys
    )
    return (electrification_key, structural_key)


# ── cpo_utilization ───────────────────────────────────────────────────────────

def calculate_cpo_utilization(df_cpo_state, params, params_analysis):
    """
    Calculates the average utilization of charge points across all CPOs over one day.

    Utilization per timestep = (charge points in use) / (total installed charge points)
    Average over all timesteps in a day, then average over all CPOs.

    Returns:
        float: average time utilization (0 to 1)
        float: average power utilization (0 to 1)
        float: average energy utilization (0 to 1)
        DataFrame: per-step detail table
    """
    cpo_properties = read_properties_file(params_analysis['cpo_property_log'])
    cpo_properties['n_cp'] = cpo_properties['n_cp'].apply(ast.literal_eval)

    def get_total_cp(n_cp):
        return sum(n_cp) if isinstance(n_cp, list) else 0

    cpo_properties['total_cp_installed'] = cpo_properties['n_cp'].apply(get_total_cp)
    total_cp_per_cpo = cpo_properties.set_index('AgentID')['total_cp_installed'].to_dict()

    power_max_grid_per_cpo = cpo_properties.set_index('AgentID')['site_power_max'].to_dict()
    power_factor = params_analysis.get('power_factor_site', 1.0)
    power_max_grid_per_cpo = {k: v * power_factor for k, v in power_max_grid_per_cpo.items()}

    first_step = df_cpo_state['Step'].min()
    power_max_installed_per_cpo = (
        df_cpo_state[df_cpo_state['Step'] == first_step]['charge_points']
        .apply(lambda cps: sum(cp[2] for cp in (ast.literal_eval(cps) if isinstance(cps, str) else cps)) if cps is not None else 0)
        .groupby(df_cpo_state['AgentID'])
        .max()
        .to_dict()
    )

    power_max_per_cpo = {
        cpo_id: min(power_max_grid_per_cpo[cpo_id], power_max_installed_per_cpo[cpo_id])
        if cpo_id in power_max_installed_per_cpo else power_max_grid_per_cpo[cpo_id]
        for cpo_id in power_max_grid_per_cpo
    }

    del cpo_properties

    start_time = get_simulation_start_time(params)
    dt = params['dt']

    df_cpo_state = df_cpo_state.copy()
    df_cpo_state["time"] = start_time + pd.to_timedelta(df_cpo_state["Step"] * dt, unit="s")
    # Anchor the 24h window to the first step present in the data (logs may start on day 2)
    data_start_time = df_cpo_state["time"].min()
    data_end_time = data_start_time + pd.Timedelta(hours=24)
    df_day = df_cpo_state[df_cpo_state["time"] <= data_end_time].copy()
    del df_cpo_state

    def get_total_available(n_cp_available):
        n_cp_available = ast.literal_eval(n_cp_available) if isinstance(n_cp_available, str) else n_cp_available
        return sum(n_cp_available) if isinstance(n_cp_available, list) else 0

    df_day['cp_available'] = df_day['n_cp_available'].apply(get_total_available)
    df_day['cp_installed'] = df_day['AgentID'].map(total_cp_per_cpo)
    df_day['cp_available'] = pd.to_numeric(df_day['cp_available'], errors='coerce').fillna(0).astype(int)
    df_day['cp_installed'] = pd.to_numeric(df_day['cp_installed'], errors='coerce').fillna(0).astype(int)
    df_day['cp_in_use'] = (df_day['cp_installed'] - df_day['cp_available']).clip(lower=0)
    df_day['utilization_time'] = df_day.apply(
        lambda r: (r['cp_in_use'] / r['cp_installed']) if r['cp_installed'] > 0 else 0.0, axis=1
    ).fillna(0.0)

    avg_time_utilization = df_day.groupby('AgentID')['utilization_time'].mean().mean()

    df_day['power_max'] = df_day['AgentID'].map(power_max_per_cpo)
    df_day["utilization_power"] = df_day.apply(
        lambda r: (r['current_charging_power'] / r['power_max']) if r['power_max'] > 0 else 0.0, axis=1
    ).fillna(0.0)
    avg_power_utilization = df_day.groupby("AgentID")["utilization_power"].mean().mean()

    df_day['energy_max'] = df_day['power_max'] * (dt / 3600)
    df_day['current_charging_energy'] = df_day['current_charging_power'] * (dt / 3600)
    df_day['energy_utilization'] = df_day.apply(
        lambda r: (r['current_charging_energy'] / r['energy_max']) if r['energy_max'] > 0 else 0.0, axis=1
    ).fillna(0.0)
    avg_energy_utilization = df_day.groupby("AgentID")["energy_utilization"].mean().mean()

    df_storing = df_day[[
        "Step", "time", "AgentID", "cp_available", "cp_installed", "cp_in_use",
        "utilization_time", "current_charging_power", "power_max", "utilization_power",
        "energy_max", "current_charging_energy", "energy_utilization",
    ]].sort_values(["AgentID", "Step"])

    print(f"Average CPO time utilization over the day: {avg_time_utilization:.4f}")
    print(f"Average CPO power utilization over the day: {avg_power_utilization:.4f}")
    print(f"Average CPO energy utilization over the day: {avg_energy_utilization:.4f}")
    del df_day, total_cp_per_cpo
    gc.collect()

    return float(avg_time_utilization), float(avg_power_utilization), float(avg_energy_utilization), df_storing


def _process_subfolder_cpo_utilization(args):
    subfolder, params, params_analysis, batch_data, varied_param_names = args
    folder_id = os.path.basename(subfolder.rstrip('/'))
    if not folder_id.isdigit():
        return None
    print(f"\n--- Processing Subfolder: {folder_id} ---")

    current_analysis = params_analysis.copy()
    current_analysis["cpo_state_log"] = os.path.join(subfolder, os.path.basename(params_analysis["cpo_state_log"]))
    current_analysis["cpo_property_log"] = os.path.join(subfolder, os.path.basename(params_analysis["cpo_property_log"]))
    if "bet_state_log" in params_analysis:
        current_analysis["bet_state_log"] = os.path.join(subfolder, os.path.basename(params_analysis["bet_state_log"]))
    parameter_row = batch_data[int(folder_id)]

    cols_needed = ["Step", "AgentID", "n_cp_available", "current_charging_power", "charge_points"]
    cpo_states, _ = prepare_dataframe_columns(params, current_analysis, columns_to_read_cpo=cols_needed)
    if cpo_states is None or cpo_states.empty:
        print(f"SKIP: No matching logs found in {subfolder}")
        return None

    cpo_states = convert_json_columns(cpo_states)
    try:
        util_time, util_power, util_energy, df_cpo = calculate_cpo_utilization(cpo_states, params, current_analysis)
        df_cpo.to_csv(os.path.join(subfolder, "cpo_utilization.csv"), index=False)
        return (
            [folder_id] +
            [parameter_row.get(p) for p in varied_param_names] +
            [util_time, util_power, util_energy]
        )
    except FileNotFoundError as e:
        print(f"ERROR in {folder_id}: {e}")
        return None


def run_batch_cpo_utilization(params, params_analysis, workers=1):
    """Iterate over all simulation subfolders and compute CPO utilization for each."""
    output_folder = params_analysis["output_folder"]
    batch_data, varied_param_names = _load_batch_params(params_analysis)

    subfolders = _get_subfolders(output_folder, params_analysis)
    job_args = [(sf, params, params_analysis, batch_data, varied_param_names) for sf in subfolders]

    raw_results = _map_subfolders(_process_subfolder_cpo_utilization, job_args, workers)

    results = [r for r in raw_results if r is not None]
    if results:
        _save_batch_results(
            results, varied_param_names,
            os.path.join(output_folder, "cpo_utilization.csv"),
            ["utilization_time", "utilization_power", "utilization_energy"],
        )
    else:
        print("FAILED: No data was successfully processed.")


# ── parking_utilization ───────────────────────────────────────────────────────

def _read_parking_state_log(pattern, columns):
    """Concatenate the parking_state_log chunk files matching `pattern` (csv or parquet) with
    Step/AgentID as columns; None when there are none (runs from before the parking log existed)."""
    files = sorted(glob.glob(pattern), key=lambda f: extract_index(f, 'parking_state_log'))
    if not files:
        return None
    dfs = []
    for file in files:
        if file.lower().endswith(".parquet"):
            df = pd.read_parquet(file, columns=columns)
        else:
            df = pd.read_csv(file, usecols=columns)
        if any(name in ('Step', 'AgentID') for name in df.index.names):
            df = df.reset_index()
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def calculate_parking_utilization(df_cpo_state, df_parking_state, params, params_analysis):
    """
    Parking-spot utilization of every infrastructure agent: the parking lot of each CPO site and
    each standalone PARKING agent, over the same 24 h window as calculate_cpo_utilization.

    Utilization per timestep = (trucks parked, n_parking) / (installed spots, n_parking_spots of
    the property log). Sites without parking spots are left out (NaN) instead of counting as 0 %.
    Queued trucks (n_queueing_parking) are reported, but do not occupy a spot.

    Either state log may be None (e.g. a run without parking agents); its averages are then NaN.

    Returns:
        dict: utilization_parking_cpo / _lot / _all (mean over sites of each site's daily mean,
              0 to 1) and utilization_parking_all_weighted (parked trucks / installed spots over
              all sites and timesteps, so large lots weigh more)
        DataFrame: per-step detail table with an agent_type column ('cpo' / 'parking')
    """
    sources = [
        ('cpo', df_cpo_state, params_analysis.get('cpo_property_log')),
        ('parking', df_parking_state, params_analysis.get('parking_property_log')),
    ]
    frames = []
    for agent_type, df_state, property_log in sources:
        if df_state is None or df_state.empty:
            continue
        properties = read_properties_file(property_log)
        spots_per_agent = properties.drop_duplicates('AgentID').set_index('AgentID')['n_parking_spots'].to_dict()
        df = df_state[['Step', 'AgentID', 'n_parking'] +
                      (['n_queueing_parking'] if 'n_queueing_parking' in df_state.columns else [])].copy()
        if 'n_queueing_parking' not in df.columns:
            df['n_queueing_parking'] = np.nan   # CPO logs from before it was reported
        df['agent_type'] = agent_type
        df['spots_installed'] = pd.to_numeric(df['AgentID'].map(spots_per_agent), errors='coerce').fillna(0).astype(int)
        frames.append(df)
    if not frames:
        raise FileNotFoundError("Neither a cpo_state_log nor a parking_state_log with n_parking was found")

    df_all = pd.concat(frames, ignore_index=True)
    del frames

    start_time = get_simulation_start_time(params)
    dt = params['dt']
    df_all['time'] = start_time + pd.to_timedelta(df_all['Step'] * dt, unit='s')
    # Anchor the 24h window to the first step present in the data (logs may start on day 2)
    data_end_time = df_all['time'].min() + pd.Timedelta(hours=24)
    df_day = df_all[df_all['time'] <= data_end_time].copy()
    del df_all

    df_day['spots_occupied'] = pd.to_numeric(df_day['n_parking'], errors='coerce').fillna(0).astype(int)
    df_day['utilization_parking'] = (
        (df_day['spots_occupied'] / df_day['spots_installed'].where(df_day['spots_installed'] > 0)).clip(upper=1.0)
    )

    per_site = df_day.groupby(['agent_type', 'AgentID'])['utilization_parking'].mean()

    def _type_mean(agent_type):
        values = per_site.xs(agent_type, level='agent_type') if agent_type in per_site.index.get_level_values(0) else pd.Series(dtype=float)
        return float(values.mean()) if values.notna().any() else np.nan

    with_spots = df_day[df_day['spots_installed'] > 0]
    weighted = (with_spots['spots_occupied'].clip(upper=with_spots['spots_installed']).sum()
                / with_spots['spots_installed'].sum()) if not with_spots.empty else np.nan
    result = {
        'utilization_parking_cpo': _type_mean('cpo'),
        'utilization_parking_lot': _type_mean('parking'),
        'utilization_parking_all': float(per_site.mean()) if per_site.notna().any() else np.nan,
        'utilization_parking_all_weighted': float(weighted),
    }

    df_storing = df_day[[
        'Step', 'time', 'agent_type', 'AgentID', 'spots_installed', 'spots_occupied',
        'n_queueing_parking', 'utilization_parking',
    ]].sort_values(['agent_type', 'AgentID', 'Step'])

    for key, value in result.items():
        print(f"Average {key} over the day: {value:.4f}")
    del df_day
    gc.collect()
    return result, df_storing


PARKING_UTILIZATION_COLUMNS = [
    "utilization_parking_cpo", "utilization_parking_lot",
    "utilization_parking_all", "utilization_parking_all_weighted",
]


def _process_subfolder_parking_utilization(args):
    subfolder, params, params_analysis, batch_data, varied_param_names = args
    folder_id = os.path.basename(subfolder.rstrip('/'))
    if not folder_id.isdigit():
        return None
    print(f"\n--- Processing Subfolder: {folder_id} ---")

    current_analysis = params_analysis.copy()
    for key in ("cpo_state_log", "cpo_property_log", "parking_state_log", "parking_property_log"):
        current_analysis[key] = os.path.join(subfolder, os.path.basename(params_analysis[key]))
    parameter_row = batch_data[int(folder_id)]

    try:
        cpo_states, _ = prepare_dataframe_columns(
            params, current_analysis, columns_to_read_cpo=["Step", "AgentID", "n_parking", "n_queueing_parking"])
    except (KeyError, ValueError):
        # CPO logs written before n_queueing_parking was added to the reporter
        cpo_states, _ = prepare_dataframe_columns(
            params, current_analysis, columns_to_read_cpo=["Step", "AgentID", "n_parking"])
    parking_states = _read_parking_state_log(
        current_analysis["parking_state_log"], ["Step", "AgentID", "n_parking", "n_queueing_parking"])
    if (cpo_states is None or cpo_states.empty) and (parking_states is None or parking_states.empty):
        print(f"SKIP: No matching logs found in {subfolder}")
        return None
    if parking_states is None:
        print(f"NOTE: no parking_state_log in {subfolder} - only CPO parking is evaluated")

    try:
        result, df_parking = calculate_parking_utilization(cpo_states, parking_states, params, current_analysis)
        df_parking.to_csv(os.path.join(subfolder, "parking_utilization.csv"), index=False)
        return (
            [folder_id] +
            [parameter_row.get(p) for p in varied_param_names] +
            [result[c] for c in PARKING_UTILIZATION_COLUMNS]
        )
    except FileNotFoundError as e:
        print(f"ERROR in {folder_id}: {e}")
        return None


def run_batch_parking_utilization(params, params_analysis, workers=1):
    """Iterate over all simulation subfolders and compute the parking-spot utilization of every
    infrastructure agent (CPO-site parking and standalone parking lots) for each."""
    output_folder = params_analysis["output_folder"]
    batch_data, varied_param_names = _load_batch_params(params_analysis)

    subfolders = _get_subfolders(output_folder, params_analysis)
    job_args = [(sf, params, params_analysis, batch_data, varied_param_names) for sf in subfolders]

    raw_results = _map_subfolders(_process_subfolder_parking_utilization, job_args, workers)

    results = [r for r in raw_results if r is not None]
    if results:
        _save_batch_results(
            results, varied_param_names,
            os.path.join(output_folder, "parking_utilization.csv"),
            PARKING_UTILIZATION_COLUMNS,
        )
    else:
        print("FAILED: No data was successfully processed.")


# ── relative_trip_time_loss ───────────────────────────────────────────────────

def _agent_trip_status(df_bet_state):
    """
    Final trip status per AgentID: 'arrived', 'stuck', or 'operating'.

    An agent is removed from the model as soon as it reaches arrived_destination or
    stuck (see _load_agent_status_counts), so that activity is necessarily its last
    logged row. Any other last-logged activity means the agent was still driving/
    charging/queueing when the simulation ended ('operating') - same three-way split
    used elsewhere for the agent status overview.
    """
    last_activity = df_bet_state.sort_values('Step').groupby('AgentID')['activity'].last()

    def _status(value):
        if value == BETActivity.arrived_destination.value:
            return 'arrived'
        if value == BETActivity.stuck.value:
            return 'stuck'
        return 'operating'

    return last_activity.map(_status)


def _compute_all_agents_trip_times(df_bet_state, params):
    """
    Compute trip duration for every BET agent in the run, not just arrivals.

    Required for diesel baseline runs where no agents charge, and for the penalized
    relative_trip_time_loss metric (see run_batch_relative_trip_time_loss), which needs
    to know about agents that never arrived.
    Returns a DataFrame with columns [AgentID, trip_status, trip_length_m,
    time_to_destination_actual, time_elapsed_at_end]. trip_length_m/time_to_destination_actual
    are only defined for agents whose trip_status is 'arrived' (NaN for 'stuck'/'operating');
    trip_length_m is the distance driven inside the simulation area (traveled_distance
    at the arrived_destination step), i.e. it excludes any driving before entering or
    after exiting the area. time_elapsed_at_end is the counterpart for the agents that did
    NOT arrive: the tour time accumulated up to their last logged step (the simulation end for
    'operating', the stuck step for 'stuck'), on the same time base as
    time_to_destination_actual. For an operating agent it is a lower bound of the tour
    duration (right-censored observation) that the censored metrics of
    run_batch_relative_trip_time_loss use instead of dropping the agent; NaN for arrived agents.
    """
    first_step_day = df_bet_state['Step'].min()
    start_time_simulation = get_simulation_start_time(params).timestamp()

    all_agents = df_bet_state['AgentID'].unique()
    if len(all_agents) == 0:
        return pd.DataFrame(columns=['AgentID', 'trip_status', 'trip_length_m', 'time_to_destination_actual',
                                     'time_elapsed_at_end'])

    trip_status = _agent_trip_status(df_bet_state)

    arrival_rows = df_bet_state[df_bet_state['activity'] == BETActivity.arrived_destination.value]
    arrival_steps = arrival_rows.groupby('AgentID')['Step'].first()
    arrival_distances = arrival_rows.groupby('AgentID')['traveled_distance'].first()
    first_steps = (
        df_bet_state[df_bet_state['activity'] != BETActivity.waiting_for_start.value]
        .groupby('AgentID')['Step'].first()
    )
    last_steps = df_bet_state.groupby('AgentID')['Step'].max()
    first_start_times = df_bet_state.groupby('AgentID')['start_time'].first()

    df_times = pd.DataFrame({'AgentID': all_agents})
    df_times['trip_status'] = df_times['AgentID'].map(trip_status)
    df_times['arrival_step'] = df_times['AgentID'].map(arrival_steps)
    df_times['trip_length_m'] = df_times['AgentID'].map(arrival_distances)
    df_times['first_step'] = df_times['AgentID'].map(first_steps)
    df_times['last_step'] = df_times['AgentID'].map(last_steps)
    df_times['original_start_time'] = df_times['AgentID'].map(first_start_times)
    df_times['time_in_simulation_at_first_step'] = (
        first_step_day * params['dt'] - (df_times['original_start_time'] - start_time_simulation)
    ).clip(lower=0)
    df_times['time_to_destination_actual'] = (
        df_times['time_in_simulation_at_first_step'] +
        (df_times['arrival_step'] - df_times['first_step']) * params['dt']
    )
    not_arrived = df_times['trip_status'] != 'arrived'
    df_times['time_elapsed_at_end'] = np.where(
        not_arrived,
        df_times['time_in_simulation_at_first_step'] + (df_times['last_step'] - df_times['first_step']) * params['dt'],
        np.nan,
    )
    return df_times[['AgentID', 'trip_status', 'trip_length_m', 'time_to_destination_actual', 'time_elapsed_at_end']]


def _process_subfolder_relative_trip_time(args):
    subfolder, params, params_analysis, batch_data, varied_param_names = args
    folder_id = os.path.basename(subfolder.rstrip('/'))
    if not folder_id.isdigit():
        return None
    print(f"\n--- Processing Subfolder: {folder_id} ---")

    current_analysis = params_analysis.copy()
    current_analysis["bet_state_log"] = os.path.join(subfolder, os.path.basename(params_analysis["bet_state_log"]))
    current_analysis["model_log"] = os.path.join(subfolder, os.path.basename(params_analysis["model_log"]))
    current_analysis["bet_property_log"] = os.path.join(subfolder, os.path.basename(params_analysis["bet_property_log"]))
    parameter_row = batch_data[int(folder_id)]
    is_diesel = _is_diesel_run(parameter_row, subfolder, params)

    cols_needed = ["Step", "AgentID", "start_time", "activity", "traveled_distance"]
    _, bet_states = prepare_dataframe_columns(params, current_analysis, columns_to_read_bet=cols_needed)
    if bet_states is None or bet_states.empty:
        print(f"SKIP: No matching logs found in {subfolder}")
        return None

    bet_states = convert_json_columns(bet_states)
    try:
        df_times = _compute_all_agents_trip_times(bet_states, params)
        n_agents = int((df_times['trip_status'] == 'arrived').sum())
        if n_agents == 0:
            print(f"SKIP: No arriving agents found in {subfolder}")
            return None

        # Absolute trip time of the run's arrived agents (NaN for stuck/operating is skipped).
        trip_times = df_times['time_to_destination_actual'].dropna()
        mean_trip_time = float(trip_times.mean())
        median_trip_time = float(trip_times.median())
        std_trip_time = float(trip_times.std())
        cv_trip_time = std_trip_time / mean_trip_time if mean_trip_time else np.nan

        # Per-agent powertrain_type, since vehicle_profile_shares assignment is per-agent
        # (see main.py) - a run can be a genuine mix of ice/electric agents, so
        # run_batch_relative_trip_time_loss needs this to exclude ice agents (which never
        # charge) from the electrified-fleet relative_trip_time_loss aggregate below.
        agent_powertrain = _load_agent_powertrain_types(current_analysis)
        df_times['powertrain_type'] = df_times['AgentID'].map(agent_powertrain)

        _to_csv_atomic(df_times, os.path.join(subfolder, "bet_trip_times_all.csv"), index=False)

        return (
            [folder_id] +
            [parameter_row.get(p) for p in varied_param_names] +
            [mean_trip_time, median_trip_time, std_trip_time, cv_trip_time, n_agents, is_diesel]
        )
    except (FileNotFoundError, KeyError) as e:
        print(f"ERROR in {folder_id}: {e}")
        return None


_LOSS_STAT_NAMES = ('mean', 'median', 'std', 'cv')


def _loss_stats(values):
    """mean, median, sample std and coefficient of variation (std / mean) of per-agent losses."""
    if values.empty:
        return dict.fromkeys(_LOSS_STAT_NAMES, np.nan)
    mean = float(values.mean())
    std = float(values.std())  # ddof=1; NaN for a single value
    return {'mean': mean, 'median': float(values.median()), 'std': std,
            'cv': std / mean if mean else np.nan}


# Per-run statistic columns of relative_trip_time_loss.csv.
_LOSS_STAT_COLS = [f'{metric}_{stat}{suffix}'
                   for metric, suffixes in (('relative_trip_time_loss', ('', '_incl_outliers')),
                                            ('absolute_trip_time_loss', ('', '_incl_outliers')),
                                            ('relative_trip_time_loss_penalized', ('', '_incl_outliers')),
                                            ('relative_trip_time_loss_censored', ('',)))
                   for suffix in suffixes for stat in _LOSS_STAT_NAMES]


def _extract_battery_netto(vehicles_val):
    if isinstance(vehicles_val, dict):
        for veh in vehicles_val.values():
            if isinstance(veh, dict) and 'battery_energy_netto' in veh:
                return veh['battery_energy_netto']
    return np.nan


def run_batch_relative_trip_time_loss(params, params_analysis, workers=1):
    """
    Compute relative trip time loss vs the diesel baseline for each electrification level.

    For each non-diesel run, finds the diesel baseline run (consumption_parametrization=[0,0])
    with the same n_bet (or bet_share_electrified) AND the same structural batch parameters
    (e.g. override_n_parking_spots/n_parking_spots, allow_reparking_after_charging - whichever
    parameter_variation keys actually differ across the diesel rows in the batch file; see
    `diesel_baseline_match_keys` to override), joins on AgentID, and computes per agent:
        relative_loss_i = (t_electric_i - t_diesel_i) / t_diesel_i
    The mean, median, sample standard deviation (_std) and coefficient of variation
    (_cv = std / mean) of those per-agent values are then written to relative_trip_time_loss.csv,
    together with the same four statistics of the absolute loss t_electric_i - t_diesel_i
    (absolute_trip_time_loss_*) and of the run's absolute trip time over its arrived agents
    (mean/median/std/cv_trip_time).
    Each subfolder also receives bet_trip_times_all.csv (trip times for every BET agent,
    including trip_length_m, the distance driven inside the simulation area, and trip_status
    - 'arrived', 'stuck', or 'operating', see _agent_trip_status);
    for electric runs matched to a diesel baseline, this file also gets
    time_to_destination_diesel (the diesel counterpart's trip time t_diesel_i, next to the
    electric time_to_destination_actual = t_electric_i), relative_trip_time_loss (per-agent
    relative trip duration delta) and absolute_trip_time_loss (per-agent absolute trip
    duration delta, in the same time unit as time_to_destination_actual) columns, computed
    only for agents that arrived on both sides.

    vehicle_profile_shares assignment is per-agent (see main.py), so a run can be a genuine
    mix of ice/electric agents. ice agents within an otherwise-electric run still get their
    own relative_trip_time_loss/absolute_trip_time_loss written to bet_trip_times_all.csv,
    but are excluded from this run's relative_trip_time_loss_mean/_median (and the penalized
    variants below) - they never charge, so including them would dilute the metric with
    trivial deltas for agents that aren't actually electrified.

    `relative_trip_time_loss_outlier_threshold` (postprocessing parameter, expressed as a
    percentage-as-fraction, e.g. 5.0 = 500%) excludes per-agent relative_trip_time_loss
    values above that threshold from the mean/median/std/cv calculation - the per-agent
    relative_trip_time_loss/absolute_trip_time_loss values written to bet_trip_times_all.csv
    keep every real measured value, outliers included, so distribution/rank/cumulative/
    compare views (and any other per-agent analysis) still show them. Omitted = no filtering,
    and the two sets of aggregate stats below are then identical.
    relative_trip_time_loss.csv carries both aggregates side by side: the base
    relative_trip_time_loss_mean/_median/_std/_cv (and absolute_trip_time_loss_*,
    relative_trip_time_loss_penalized_*) columns have the threshold applied as above, while
    the matching *_incl_outliers columns (relative_trip_time_loss_mean_incl_outliers, etc.)
    are computed over the same agent set without the threshold, so both views are always
    available without rerunning postprocessing.

    Survivorship bias: relative_trip_time_loss only ever reflects agents that actually
    reached arrived_destination on the electric side, so a run where more agents get stuck
    or never finish can show an *improved* average simply because its worst trips dropped out
    of the sample rather than because trips got faster. `relative_trip_time_loss_penalty_stuck`
    and `relative_trip_time_loss_penalty_not_arrived` (same percentage-as-fraction scale;
    either or both may be set) substitute a fixed penalty value for agents whose electric
    trip_status is 'stuck' or 'operating' respectively, instead of excluding them, and are
    written to bet_trip_times_all.csv as relative_trip_time_loss_penalized (per-agent) and
    to relative_trip_time_loss.csv as relative_trip_time_loss_penalized_mean/_median. An
    agent is only included in the penalized metric if its diesel baseline counterpart itself
    arrived - if the diesel tour is stuck or never finishes there is no valid reference trip
    time to be "worse than", so that agent is excluded from the penalized metric entirely
    (same as it already is from the plain metric). The outlier_threshold filter only ever
    applies to genuinely measured relative_loss values, never to the fixed penalty values.

    Censored variant (relative_trip_time_loss_censored per agent, _censored_mean/median/std/cv
    per run): an agent still operating when the simulation ended has a lower bound of its
    tour duration - the time it had accumulated by then (time_elapsed_at_end, see
    _compute_all_agents_trip_times) - so it enters with (elapsed - t_diesel) / t_diesel
    instead of a guessed penalty (right-censored observation); stuck agents keep
    penalty_stuck (nothing to measure, the tour is over; excluded if no penalty is set).
    The censored mean/median are lower bounds of the true fleet loss. Same diesel-arrived
    condition and outlier handling as the penalized metric.
    """
    output_folder = params_analysis["output_folder"]
    outlier_threshold = params_analysis.get('relative_trip_time_loss_outlier_threshold')
    penalty_stuck = params_analysis.get('relative_trip_time_loss_penalty_stuck')
    penalty_not_arrived = params_analysis.get('relative_trip_time_loss_penalty_not_arrived')
    compute_penalized = penalty_stuck is not None or penalty_not_arrived is not None
    batch_data, varied_param_names = _load_batch_params(params_analysis)

    subfolders = _get_subfolders(output_folder, params_analysis)
    job_args = [(sf, params, params_analysis, batch_data, varied_param_names) for sf in subfolders]

    raw_results = _map_subfolders(_process_subfolder_relative_trip_time, job_args, workers)

    results = [r for r in raw_results if r is not None]
    if not results:
        print("FAILED: No data was successfully processed.")
        return

    cols = (["simulation_run_name"] + varied_param_names +
            ["mean_trip_time", "median_trip_time", "std_trip_time", "cv_trip_time", "n_agents", "is_diesel"])
    df_all = pd.DataFrame(results, columns=cols)
    df_all['simulation_run_name'] = pd.to_numeric(df_all['simulation_run_name'], errors='coerce')
    df_all = df_all.sort_values("simulation_run_name").reset_index(drop=True)

    n_bet_col = 'n_bet' if 'n_bet' in varied_param_names else None
    share_col = 'bet_share_electrified' if 'bet_share_electrified' in varied_param_names else None

    df_diesel = df_all[df_all['is_diesel'].astype(bool)].copy()
    df_electric = df_all[~df_all['is_diesel'].astype(bool)].copy()

    if df_diesel.empty:
        print("WARNING: No diesel baseline runs found (consumption_parametrization: [0.0, 0.0]). "
              "Cannot compute relative_trip_time_loss - saving raw trip times only.")
        df_all.to_csv(os.path.join(output_folder, "relative_trip_time_loss.csv"), index=False)
        return

    structural_keys = diesel_baseline_structural_keys(df_diesel, varied_param_names, params_analysis,
                                                      n_bet_col, share_col)
    print(f"Diesel baseline structural match keys: {structural_keys}")

    def _match_val(row):
        return diesel_baseline_match_key(row, n_bet_col, share_col, structural_keys)

    # Load per-agent trip times for each diesel run, keyed by match key
    diesel_agent_lookup = {}
    for _, row in df_diesel.iterrows():
        key = _match_val(row)
        if key in diesel_agent_lookup:
            print(f"WARNING: diesel run {int(row['simulation_run_name'])} has the same structural "
                  f"match key {key} as another diesel run - it will overwrite the earlier one as the "
                  f"baseline. Set 'diesel_baseline_match_keys' in the postprocessing parameters file "
                  f"to disambiguate.")
        run_folder = os.path.join(output_folder, str(int(row['simulation_run_name'])))
        csv_path = os.path.join(run_folder, "bet_trip_times_all.csv")
        if os.path.exists(csv_path):
            df_d_run = pd.read_csv(csv_path)
            d_cols = ['AgentID', 'trip_status', 'time_to_destination_actual']
            # The ICE tour length is the reference length of the tour (no charging detours) and
            # is defined for stuck / not-arrived electric agents too - persisted per agent as
            # trip_length_m_diesel.
            if 'trip_length_m' in df_d_run.columns:
                d_cols.append('trip_length_m')
            diesel_agent_lookup[key] = df_d_run[d_cols]

    def _penalized_loss(status, relative_loss):
        if status == 'arrived':
            return relative_loss
        if status == 'stuck':
            return penalty_stuck if penalty_stuck is not None else np.nan
        return penalty_not_arrived if penalty_not_arrived is not None else np.nan

    # For each electric run, join per-agent trip times with the matched diesel run,
    # compute relative loss per agent, then aggregate those per-agent values
    # (mean, median, sample std and coefficient of variation std/mean).
    _NO_STATS = dict.fromkeys(_LOSS_STAT_COLS, np.nan)

    def _censored_loss(row):
        """Measured loss for arrived agents; for agents still operating at the end the lower
        bound (elapsed time - t_diesel) / t_diesel; the stuck penalty for stuck agents."""
        if row['trip_status'] == 'arrived':
            return row['relative_loss']
        if row['trip_status'] == 'stuck':
            return penalty_stuck if penalty_stuck is not None else np.nan
        elapsed = row.get('time_elapsed_at_end', np.nan)
        return (elapsed - row['t_diesel']) / row['t_diesel'] if pd.notna(elapsed) else np.nan

    run_stats = []
    for _, row in df_electric.iterrows():
        key = _match_val(row)
        df_d = diesel_agent_lookup.get(key)
        if df_d is None:
            print(f"WARNING: no diesel baseline found for electric run "
                  f"{int(row['simulation_run_name'])} with structural match key {key} - "
                  f"relative_trip_time_loss will be NaN for this run.")
            run_stats.append(_NO_STATS)
            continue

        run_folder = os.path.join(output_folder, str(int(row['simulation_run_name'])))
        csv_path = os.path.join(run_folder, "bet_trip_times_all.csv")
        if not os.path.exists(csv_path):
            run_stats.append(_NO_STATS)
            continue

        df_e = pd.read_csv(csv_path)
        # Inner join on AgentID: every BET agent now has a bet_trip_times_all.csv row on
        # both sides (arrived/stuck/operating, see _compute_all_agents_trip_times), so this
        # covers the whole matched fleet, not just agents that arrived on both sides.
        df_e_cols = ['AgentID', 'trip_status', 'time_to_destination_actual']
        for optional in ('powertrain_type', 'time_elapsed_at_end'):
            if optional in df_e.columns:
                df_e_cols.append(optional)
        df_joined = df_e[df_e_cols].merge(
            df_d.rename(columns={'time_to_destination_actual': 't_diesel', 'trip_status': 'trip_status_diesel',
                                 'trip_length_m': 'trip_length_m_diesel'}),
            on='AgentID', how='inner'
        )
        df_joined['relative_loss'] = (
            (df_joined['time_to_destination_actual'] - df_joined['t_diesel']) / df_joined['t_diesel']
        )
        df_joined['absolute_loss'] = df_joined['time_to_destination_actual'] - df_joined['t_diesel']

        # vehicle_profile_shares assignment is per-agent (see main.py), so a run can be a
        # genuine mix of ice/electric agents. ice agents never charge, so including them in
        # the aggregate would dilute relative_trip_time_loss with trivial deltas for agents
        # that aren't actually electrified - exclude them here, but only from the aggregate;
        # their per-agent relative_loss/absolute_loss are still computed and persisted below
        # like everyone else's.
        if 'powertrain_type' in df_joined.columns:
            df_joined_electrified = df_joined[df_joined['powertrain_type'] != 'ice']
        else:
            df_joined_electrified = df_joined

        # Plain metric: only agents that arrived on both sides (relative_loss is only defined
        # for those anyway, since t_diesel/time_to_destination_actual are NaN otherwise).
        df_arrived_both = df_joined_electrified[
            (df_joined_electrified['trip_status'] == 'arrived') & (df_joined_electrified['trip_status_diesel'] == 'arrived')
        ]

        # Outliers (relative_trip_time_loss above the configured threshold) are excluded from
        # the base mean/median/std/cv only - the *_incl_outliers stats below reuse
        # df_arrived_both instead, and relative_loss/absolute_loss themselves are left
        # untouched, so the per-agent values persisted to bet_trip_times_all.csv below keep
        # every real measured value, outliers included.
        if outlier_threshold is not None:
            df_for_stats = df_arrived_both[df_arrived_both['relative_loss'] <= outlier_threshold]
            n_excluded = len(df_arrived_both) - len(df_for_stats)
            if n_excluded:
                print(f"  Excluded {n_excluded} outlier agent(s) (relative_trip_time_loss > "
                      f"{outlier_threshold}) from run {int(row['simulation_run_name'])} mean/median")
        else:
            df_for_stats = df_arrived_both

        stats = {f'relative_trip_time_loss_{k}': v
                 for k, v in _loss_stats(df_for_stats['relative_loss']).items()}
        stats.update({f'relative_trip_time_loss_{k}_incl_outliers': v
                      for k, v in _loss_stats(df_arrived_both['relative_loss']).items()})
        # Absolute loss (t_electric - t_diesel, same time unit as time_to_destination_actual)
        # over the same agents as the relative metric, outlier filter included.
        stats.update({f'absolute_trip_time_loss_{k}': v
                      for k, v in _loss_stats(df_for_stats['absolute_loss']).items()})
        stats.update({f'absolute_trip_time_loss_{k}_incl_outliers': v
                      for k, v in _loss_stats(df_arrived_both['absolute_loss']).items()})

        # Penalized metric: covers every agent, substituting a fixed penalty for
        # electric agents that didn't arrive, but only where the diesel counterpart did
        # (no valid diesel finish time to be "worse than" otherwise - see docstring).
        df_penalized = df_joined_electrified[df_joined_electrified['trip_status_diesel'] == 'arrived'].copy()
        df_penalized['relative_loss_penalized'] = df_penalized.apply(
            lambda r: _penalized_loss(r['trip_status'], r['relative_loss']), axis=1
        )
        df_penalized = df_penalized.dropna(subset=['relative_loss_penalized'])

        if compute_penalized:
            if outlier_threshold is not None:
                # The outlier filter only makes sense for genuinely measured values —
                # the fixed penalty values are deliberate, not measurement outliers.
                is_measured = df_penalized['trip_status'] == 'arrived'
                keep = (~is_measured) | (df_penalized['relative_loss_penalized'] <= outlier_threshold)
                df_penalized_for_stats = df_penalized[keep]
            else:
                df_penalized_for_stats = df_penalized

            penalized_stats = _loss_stats(df_penalized_for_stats['relative_loss_penalized'])
            penalized_stats_incl_outliers = _loss_stats(df_penalized['relative_loss_penalized'])
        else:
            penalized_stats = dict.fromkeys(_LOSS_STAT_NAMES, np.nan)
            penalized_stats_incl_outliers = dict.fromkeys(_LOSS_STAT_NAMES, np.nan)
        stats.update({f'relative_trip_time_loss_penalized_{k}': v for k, v in penalized_stats.items()})
        stats.update({f'relative_trip_time_loss_penalized_{k}_incl_outliers': v
                      for k, v in penalized_stats_incl_outliers.items()})

        # Censored metric: like the penalized one, but an agent still operating at the end enters
        # with the lower bound of its loss from the time it had already accumulated
        # (time_elapsed_at_end), not with a guessed penalty; stuck agents keep penalty_stuck.
        # Mean/median are therefore lower bounds of the true fleet loss. Needs the
        # time_elapsed_at_end column (bet_trip_times_all.csv written by the current code).
        df_censored = df_joined_electrified[df_joined_electrified['trip_status_diesel'] == 'arrived'].copy()
        if 'time_elapsed_at_end' in df_censored.columns:
            df_censored['relative_loss_censored'] = df_censored.apply(_censored_loss, axis=1)
        else:
            df_censored['relative_loss_censored'] = np.nan
        df_censored = df_censored.dropna(subset=['relative_loss_censored'])
        if outlier_threshold is not None:
            is_measured = df_censored['trip_status'] == 'arrived'
            df_censored_for_stats = df_censored[(~is_measured) | (df_censored['relative_loss_censored'] <= outlier_threshold)]
        else:
            df_censored_for_stats = df_censored
        stats.update({f'relative_trip_time_loss_censored_{k}': v
                      for k, v in _loss_stats(df_censored_for_stats['relative_loss_censored']).items()})
        run_stats.append(stats)

        # Persist the per-agent relative and absolute trip time delta alongside the raw trip times,
        # plus the diesel counterpart's trip time itself (time_to_destination_actual is the electric
        # one) and the ICE reference tour length, when the diesel run has it.
        persist_cols = ['AgentID', 't_diesel', 'relative_loss', 'absolute_loss']
        if 'trip_length_m_diesel' in df_joined.columns:
            persist_cols.append('trip_length_m_diesel')
        df_e_out = df_e.drop(columns=['time_to_destination_diesel', 'trip_length_m_diesel',
                                      'relative_trip_time_loss_censored'], errors='ignore').merge(
            df_joined[persist_cols].rename(
                columns={'t_diesel': 'time_to_destination_diesel',
                         'relative_loss': 'relative_trip_time_loss', 'absolute_loss': 'absolute_trip_time_loss'}
            ),
            on='AgentID', how='left'
        )
        if compute_penalized:
            df_e_out = df_e_out.merge(
                df_penalized[['AgentID', 'relative_loss_penalized']].rename(
                    columns={'relative_loss_penalized': 'relative_trip_time_loss_penalized'}
                ),
                on='AgentID', how='left'
            )
        df_e_out = df_e_out.merge(
            df_censored[['AgentID', 'relative_loss_censored']].rename(
                columns={'relative_loss_censored': 'relative_trip_time_loss_censored'}
            ),
            on='AgentID', how='left'
        )
        _to_csv_atomic(df_e_out, csv_path, index=False)

    df_electric = df_electric.copy()
    for col in _NO_STATS:
        df_electric[col] = [s[col] for s in run_stats]

    # Extract battery_energy_netto from nested vehicles dict if present
    if 'vehicles' in df_electric.columns:
        df_electric['battery_energy_netto'] = df_electric['vehicles'].apply(_extract_battery_netto)

    # Compute share_electrified for x-axis (only applicable when n_bet or bet_share_electrified is varied)
    total_fleet = params_analysis.get('n_bet_total_reference', None)

    def _to_share(row):
        if share_col and pd.notna(row.get(share_col)):
            return float(row[share_col])
        if n_bet_col and pd.notna(row.get(n_bet_col)):
            ref = total_fleet or df_electric[n_bet_col].dropna().max()
            return float(row[n_bet_col]) / float(ref) if ref else np.nan
        return np.nan

    df_electric['share_electrified'] = df_electric.apply(_to_share, axis=1)

    out_path = os.path.join(output_folder, "relative_trip_time_loss.csv")
    df_electric.to_csv(out_path, index=False)
    print(f"SUCCESS: Relative trip time loss saved to: {out_path}")
    display_cols = ['simulation_run_name', 'battery_energy_netto', 'mcs_power_max',
                    'destination_charging_enabled', 'share_electrified',
                    'relative_trip_time_loss_mean', 'relative_trip_time_loss_median',
                    'relative_trip_time_loss_std', 'relative_trip_time_loss_cv',
                    'relative_trip_time_loss_penalized_mean', 'relative_trip_time_loss_penalized_median']
    print(df_electric[[c for c in display_cols if c in df_electric.columns]].to_string(index=False))


# ── bet_final_activities ──────────────────────────────────────────────────────

def _process_subfolder_bet_final_activities(args):
    subfolder, params, params_analysis, batch_data, varied_param_names = args
    folder_id = os.path.basename(subfolder.rstrip('/'))
    if not folder_id.isdigit():
        return None
    print(f"\n--- Processing Subfolder: {folder_id} ---")

    current_analysis = params_analysis.copy()
    current_analysis["model_log"] = os.path.join(subfolder, os.path.basename(params_analysis["model_log"]))
    parameter_row = batch_data[int(folder_id)]

    try:
        model_state = prepare_model_log_dataframe(current_analysis, columns_to_read_model=["Step", "bet_activity"])
        if model_state is None or model_state.empty:
            print(f"SKIP: No model log found in {subfolder}")
            return None
        model_state = convert_json_columns(model_state)
        final_counts = model_state.loc[model_state["Step"].idxmax(), "bet_activity"]

        activity_counts = {activity.name: int(final_counts[activity.value])
                           for activity in BETActivity
                           if activity.value < len(final_counts)}
        return (
            [folder_id] +
            [parameter_row.get(p) for p in varied_param_names] +
            [activity_counts.get(a.name, 0) for a in BETActivity]
        )
    except (FileNotFoundError, KeyError, IndexError) as e:
        print(f"ERROR in {folder_id}: {e}")
        return None


def run_batch_bet_final_activities(params, params_analysis, workers=1):
    """Iterate over all simulation subfolders and count BET agents per activity at the final step.

    Written to <output_folder>/postprocessing/bet_final_activities.csv rather than flat in
    output_folder like the other batch aggregates (see _save_batch_results callers above).
    """
    output_folder = params_analysis["output_folder"]
    batch_data, varied_param_names = _load_batch_params(params_analysis)

    subfolders = _get_subfolders(output_folder, params_analysis)
    job_args = [(sf, params, params_analysis, batch_data, varied_param_names) for sf in subfolders]

    raw_results = _map_subfolders(_process_subfolder_bet_final_activities, job_args, workers)

    results = [r for r in raw_results if r is not None]
    if results:
        postprocessing_dir = os.path.join(output_folder, "postprocessing")
        os.makedirs(postprocessing_dir, exist_ok=True)
        _save_batch_results(
            results, varied_param_names,
            os.path.join(postprocessing_dir, "bet_final_activities.csv"),
            [f"n_{a.name}" for a in BETActivity],
        )
    else:
        print("FAILED: No data was successfully processed.")


# ── bet_stop_stats ────────────────────────────────────────────────────────────

# Activities during which a truck stands at a charging or parking site: queueing for a charge
# point or a parking spot, plugging in / out, charging, resting and parking. The detour legs
# to and from the site (driving_to_station / driving_from_station) are driving, not stop time.
_STOP_ACTIVITIES = (
    BETActivity.charging, BETActivity.queueing, BETActivity.parking, BETActivity.arrived_cpo,
    BETActivity.arrived_parking, BETActivity.prepare_charging, BETActivity.prepare_driving,
    BETActivity.resting_after_charging, BETActivity.prepare_charging_overnight,
    BETActivity.charging_overnight, BETActivity.overnight_resting_after_charging,
    BETActivity.queueing_overnight, BETActivity.parking_after_charging,
    BETActivity.overnight_parking_after_charging, BETActivity.queueing_for_parking,
)


_QUEUE_ACTIVITIES = (BETActivity.queueing, BETActivity.queueing_overnight, BETActivity.queueing_for_parking)


_STOP_STATS_RESULT_COLS = [
    "n_agents", "energy_recharged_mean", "energy_recharged_total",
    "stop_time_mean", "stop_time_total", "queue_time_mean", "queue_time_total",
]


def _stop_stats_reduce_chunk(df):
    """Per-agent sums of one bet_state chunk: charging power, steps at a stop, steps queueing.
    Applied per log file, so the full state log is never held in memory."""
    stop_values = [a.value for a in _STOP_ACTIVITIES]
    queue_values = [a.value for a in _QUEUE_ACTIVITIES]
    out = pd.DataFrame({
        'AgentID': df['AgentID'].to_numpy(),
        'charging_power_sum': df['charging_power'].fillna(0.0).to_numpy(),
        'n_steps_stop': df['activity'].isin(stop_values).to_numpy().astype(np.int64),
        'n_steps_queue': df['activity'].isin(queue_values).to_numpy().astype(np.int64),
    })
    return out.groupby('AgentID', as_index=False).sum()


def calculate_bet_stop_stats(df_reduced, params):
    """Per-truck totals over the logged horizon from the reduced chunks of
    _stop_stats_reduce_chunk: energy_recharged_kwh (charging power into the battery, summed
    over the time steps), stop_time_h (all time standing at a charging / parking site,
    queueing included) and queue_time_h (the queueing part of it)."""
    dt = float(params['dt'])
    per_agent = df_reduced.groupby('AgentID', as_index=False).sum()
    per_agent['energy_recharged_kwh'] = per_agent['charging_power_sum'] * dt / 3.6e6   # W * s -> kWh
    per_agent['stop_time_h'] = per_agent['n_steps_stop'] * dt / 3600.0
    per_agent['queue_time_h'] = per_agent['n_steps_queue'] * dt / 3600.0
    return per_agent[['AgentID', 'energy_recharged_kwh', 'stop_time_h', 'queue_time_h']]


def _process_subfolder_bet_stop_stats(args):
    subfolder, params, params_analysis, batch_data, varied_param_names = args
    folder_id = os.path.basename(subfolder.rstrip('/'))
    if not folder_id.isdigit():
        return None
    print(f"\n--- Processing Subfolder: {folder_id} ---")

    current_analysis = params_analysis.copy()
    current_analysis["bet_state_log"] = os.path.join(subfolder, os.path.basename(params_analysis["bet_state_log"]))
    current_analysis["bet_property_log"] = os.path.join(subfolder, os.path.basename(params_analysis["bet_property_log"]))
    parameter_row = batch_data[int(folder_id)]

    _, reduced = prepare_dataframe_columns(params, current_analysis,
                                           columns_to_read_bet=["AgentID", "activity", "charging_power"],
                                           transform_bet=_stop_stats_reduce_chunk)
    if reduced is None or reduced.empty:
        print(f"SKIP: No matching logs found in {subfolder}")
        return None

    df_agents = calculate_bet_stop_stats(reduced, params)
    powertrain = _load_agent_powertrain_types(current_analysis)
    if powertrain:
        df_agents['powertrain_type'] = df_agents['AgentID'].map(powertrain)
    df_agents.to_csv(os.path.join(subfolder, "bet_stop_stats.csv"), index=False)

    # The state log only holds the trucks of the logged day (log_day_index), so every row is
    # one truck of that day's cohort. In a mixed fleet the diesel trucks are left out - they
    # never recharge and would only dilute the per-truck energy.
    fleet = df_agents
    if powertrain and (df_agents['powertrain_type'] != 'ice').any():
        fleet = df_agents[df_agents['powertrain_type'] != 'ice']
    n = len(fleet)
    result = [folder_id] + [parameter_row.get(p) for p in varied_param_names] + [
        n,
        fleet['energy_recharged_kwh'].mean(), fleet['energy_recharged_kwh'].sum() / 1000.0,   # kWh per truck, MWh
        fleet['stop_time_h'].mean(), fleet['stop_time_h'].sum(),                              # h per truck, truck-hours
        fleet['queue_time_h'].mean(), fleet['queue_time_h'].sum(),
    ]
    print(f"  {n} trucks: {fleet['energy_recharged_kwh'].mean():.1f} kWh recharged and "
          f"{fleet['stop_time_h'].mean():.2f} h at stops per truck "
          f"({fleet['queue_time_h'].mean():.2f} h of it queueing)")
    return result


def run_batch_bet_stop_stats(params, params_analysis, workers=1):
    """Energy recharged and time spent at stops (queueing included) of the logged day's trucks.
    Writes <run>/bet_stop_stats.csv (per truck) and <output_folder>/bet_stop_stats.csv (per
    run: mean per truck and fleet total)."""
    output_folder = params_analysis["output_folder"]
    batch_data, varied_param_names = _load_batch_params(params_analysis)

    subfolders = _get_subfolders(output_folder, params_analysis)
    job_args = [(sf, params, params_analysis, batch_data, varied_param_names) for sf in subfolders]

    raw_results = _map_subfolders(_process_subfolder_bet_stop_stats, job_args, workers)

    results = [r for r in raw_results if r is not None]
    if results:
        _save_batch_results(results, varied_param_names,
                            os.path.join(output_folder, "bet_stop_stats.csv"), _STOP_STATS_RESULT_COLS)
    else:
        print("FAILED: No data was successfully processed.")
