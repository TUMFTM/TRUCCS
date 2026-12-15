import sys
import os
import io
import csv
import json
import pandas as pd
import glob
import gc
import re
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def convert_json_columns(df):
    """
    Converts any column in a DataFrame from JSON strings to Python objects if applicable.
    """
    for col in df.columns:
        # Only try on object dtype columns
        if df[col].dtype == 'O' and len(df[col]) > 0:
            first_val = df[col].iloc[0]
            if isinstance(first_val, str):
                try:
                    # Try parsing as JSON
                    df[col] = df[col].map(json.loads)
                except (json.JSONDecodeError, TypeError):
                    # If not valid JSON, leave as is
                    pass
    return df


def prepare_dataframe_columns(params, params_analysis, columns_to_read_cpo=None, columns_to_read_bet=None,
                              transform_bet=None):
    """
    Load and concatenate cpo_state / bet_state files (csv or parquet), optionally selecting columns.
    Follows the same pattern as prepare_model_log_dataframe: returns None when no files found.
    transform_bet, if given, is applied to every bet_state chunk before concatenation (e.g. to
    reduce a heavy string column to compact integers so the full strings never coexist in memory).
    """
    print("Combining separated result files...")
    cpo_state_files = None
    bet_state_files = None
    
    if columns_to_read_cpo is not None:
        cpo_state_files = sorted(glob.glob(params_analysis["cpo_state_log"]), key=lambda f: extract_index(f, 'cpo_state_log'))
    
    if columns_to_read_bet is not None:
        bet_state_files = sorted(glob.glob(params_analysis["bet_state_log"]), key=lambda f: extract_index(f, 'bet_state_log'))

    def read_file_generator(file, usecols=None, chunksize=100_000):
        """Yield DataFrame chunks from a CSV or parquet file, resetting any Step/AgentID index."""
        lower = file.lower()
        if lower.endswith(".csv"):
            for chunk in pd.read_csv(file, usecols=usecols, chunksize=chunksize):
                yield chunk
        elif lower.endswith(".parquet"):
            df = pd.read_parquet(file, columns=usecols)
            # Reset index if Step/AgentID are in the index
            if df.index.name in ['Step', 'AgentID'] or any(name in ['Step', 'AgentID'] for name in (df.index.names if hasattr(df.index, 'names') else [])):
                df = df.reset_index()
            yield df
        else:
            for chunk in pd.read_csv(file, usecols=usecols, chunksize=chunksize):
                yield chunk

    def concat_files(files, usecols=None, transform=None):
        """Concatenate all chunks from a list of files into a single DataFrame."""
        # A broken upload leaves 0-byte chunk files that pyarrow refuses to open; the rest of
        # the run is incomplete too, so the whole log is unusable rather than just that chunk
        empty = [os.path.basename(f) for f in files if os.path.getsize(f) == 0]
        if empty:
            print(f"SKIP RUN: {os.path.dirname(files[0])} is not usable for this calculation - "
                  f"empty result file(s): {', '.join(empty)}")
            return None
        dfs = []
        for file in files:
            for part in read_file_generator(file, usecols=usecols):
                dfs.append(transform(part) if transform is not None else part)
        if not dfs:
            return None
        result = pd.concat(dfs, ignore_index=True)
        del dfs
        gc.collect()
        return result

    cpo_states = concat_files(cpo_state_files, usecols=columns_to_read_cpo) if cpo_state_files else None
    bet_states = concat_files(bet_state_files, usecols=columns_to_read_bet, transform=transform_bet) if bet_state_files else None

    # If neither returned data, keep consistency with prepare_model_log_dataframe (return None)
    if cpo_states is None and bet_states is None:
        return None, None

    # cleanup
    del cpo_state_files, bet_state_files
    gc.collect()

    return cpo_states, bet_states


def prepare_model_log_dataframe(params_analysis, columns_to_read_model=None, log_key="model_log"):
    """
    Loads and concatenates model_log-style files (model_log or day_activity_log), optionally
    selecting columns. Supports both .csv and .parquet files.
    """
    print(f"Combining separated {log_key} result files...")

    model_log_files = sorted(glob.glob(params_analysis[log_key]), key=lambda f: extract_index(f, log_key))
    if not model_log_files:
        return None

    def read_file_generator(file, usecols=None, chunksize=100_000):
        """Yield DataFrame chunks from a CSV or parquet model log file."""
        lower = file.lower()
        if lower.endswith(".csv"):
            for chunk in pd.read_csv(file, usecols=usecols, chunksize=chunksize):
                yield chunk
        elif lower.endswith(".parquet"):
            yield pd.read_parquet(file, columns=usecols)
        else:
            for chunk in pd.read_csv(file, usecols=usecols, chunksize=chunksize):
                yield chunk

    empty = [os.path.basename(f) for f in model_log_files if os.path.getsize(f) == 0]
    if empty:
        print(f"SKIP RUN: {os.path.dirname(model_log_files[0])} is not usable for this calculation - "
              f"empty {log_key} file(s): {', '.join(empty)}")
        return None

    dfs = []
    for file in model_log_files:
        for part in read_file_generator(file, usecols=columns_to_read_model):
            dfs.append(part)
    if not dfs:
        return None
    model_logs = pd.concat(dfs, ignore_index=True)
    del dfs
    gc.collect()

    return model_logs

def get_simulation_start_time(params):
    """Return the simulation's t=0 as a tz-aware Timestamp, matching the agent clock base
    src/main.py stamps into every log: `.tz_localize(timezone_simulation)` before `.timestamp()`.

    Parsing start_time_simulation without localizing silently treats the local wall-clock
    string as UTC, offsetting every derived time by the local UTC offset (e.g. 2h for
    Europe/Berlin in June) - add `.timestamp()` to the result for an epoch-seconds float.
    """
    return pd.to_datetime(
        params["start_time_simulation"], format="%Y-%m-%d %H:%M:%S"
    ).tz_localize(params["timezone_simulation"])


def extract_index(filepath, prefix):
    """Return the integer sort key from a numbered log filename, or 0 for the un-numbered base file."""
    filename = os.path.basename(filepath).strip()
    # accept either .csv or .parquet as combined file name
    if filename in (f"{prefix}.csv", f"{prefix}.parquet"):
        return 0
    # accept either extension when parsing numbered parts
    pattern = rf'^{re.escape(prefix)}_(\d+)\.(?:csv|parquet)$'
    match = re.match(pattern, filename)
    if match:
        return int(match.group(1))
    print(f"Warning: filename '{filename}' does not match expected pattern for prefix '{prefix}'")
    return 9999


def read_properties_file(path):
    """Read a properties file (parquet preferred). Normalize index/columns (AgentID, position)."""
    if path is None:
        raise FileNotFoundError("No path provided to read_properties_file")
    lower = str(path).lower()

    # read file (parquet or csv with encoding fallbacks)
    if lower.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        try:
            df = pd.read_csv(path)
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(path, encoding="latin1")
            except Exception:
                df = pd.read_csv(path, sep=';', encoding="latin1")
        except Exception:
            df = pd.read_table(path, encoding="latin1")

    # If Step/AgentID are index levels, reset them to columns
    if hasattr(df.index, "names") and any((name and name.lower() in ("step", "agentid", "agent_id", "agent") ) for name in df.index.names):
        df = df.reset_index()

    # Normalize AgentID column name (case/underscore variants)
    if "AgentID" not in df.columns:
        col_map = {col.lower(): col for col in df.columns}
        for candidate in ("agentid", "agent_id", "agent id", "agent", "id"):
            if candidate in col_map:
                df = df.rename(columns={col_map[candidate]: "AgentID"})
                break

    # Normalize position column name and parse it into Python list/tuple if needed
    pos_candidates = {c.lower(): c for c in df.columns}
    pos_col = None
    for candidate in ("position", "pos", "position_xy", "coords", "coordinate", "location"):
        if candidate in pos_candidates:
            pos_col = pos_candidates[candidate]
            break

    if pos_col:
        def _parse_position(v):
            """Parse a position value from string, list, or scalar into a Python list."""
            if pd.isna(v):
                return None
            if isinstance(v, (list, tuple, np.ndarray)):
                return list(v)
            if isinstance(v, (int, float)):
                return v
            s = str(v)
            # try safe literal eval / json
            try:
                parsed = ast.literal_eval(s)
                return list(parsed) if isinstance(parsed, (list, tuple, np.ndarray)) else parsed
            except Exception:
                try:
                    parsed = json.loads(s)
                    return list(parsed) if isinstance(parsed, (list, tuple, np.ndarray)) else parsed
                except Exception:
                    # fallback: extract numbers
                    s2 = re.sub(r'[^\d\-\., ]+', ' ', s).strip()
                    parts = re.split(r'[, ]+', s2)
                    nums = []
                    for p in parts:
                        if p == "":
                            continue
                        try:
                            nums.append(float(p))
                        except Exception:
                            pass
                    return nums if nums else None
        df["position"] = df[pos_col].apply(_parse_position)
    else:
        # ensure column exists for later code expectations
        if "position" not in df.columns:
            df["position"] = None

    return df


def read_batch_csv(path):
    """Read a batch result csv, tolerating files that were re-saved from Excel.

    Excel opens these files as a single column (the dict-valued columns hold commas) and
    saves every data row back as ONE quoted cell with CRLF line endings. pd.read_csv then
    puts the whole row into the first column and every other column reads as NaN, which
    silently empties the batch plots. Such rows are unwrapped here. A row that still has
    the wrong number of fields afterwards raises instead of being guessed at.
    """
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = [r for r in csv.reader(f) if r]
    header = rows[0]
    n_unwrapped = 0
    for i, row in enumerate(rows[1:], start=1):
        if len(row) == 1 and len(header) > 1:
            row = next(csv.reader(io.StringIO(row[0])))
            rows[i] = row
            n_unwrapped += 1
        if len(row) != len(header):
            raise ValueError(f"{path}: line {i + 1} has {len(row)} fields, header has {len(header)} "
                             f"(run {row[0]!r}) - fix the row by hand.")
    if n_unwrapped == 0:
        return pd.read_csv(path)
    print(f"WARNING: {os.path.basename(path)}: {n_unwrapped} rows were collapsed into one quoted cell "
          f"(file re-saved from Excel?) - unwrapped on read, file left untouched.")
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator='\n').writerows(rows)
    buffer.seek(0)
    return pd.read_csv(buffer)
