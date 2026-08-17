import sys
import os
import re
import argparse
import subprocess
import threading
from pathlib import Path
import yaml
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


def read_param_file(path: Path) -> pd.DataFrame:
    if path.suffix in (".yml", ".yaml"):
        with path.open("r") as f:
            data = yaml.safe_load(f)
        if isinstance(data, list):
            return pd.DataFrame(data)
        if isinstance(data, dict):
            try:
                return pd.DataFrame(data)
            except Exception:
                return pd.DataFrame([data])
    else:
        return pd.read_csv(path)


def prepare_outdir(root: Path, run_name: str) -> Path:
    out = root / str(run_name)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_run_config(base_config_path: Path, outdir: Path, params: dict, overrides: dict = None) -> Path:
    with open(base_config_path, "r") as f:
        cfg = yaml.safe_load(f)

    clean_params = {}
    for key, val in params.items():
        if val is None:
            continue
        if isinstance(val, float) and pd.isna(val):
            continue
        if isinstance(val, str):
            try:
                parsed = yaml.safe_load(val)
            except Exception:
                parsed = val
        else:
            parsed = val
        clean_params[key] = parsed
    deep_update(cfg, clean_params)
    cfg["truck_profiles_path"] = str(outdir)

    if overrides:
        for key, val in overrides.items():
            cfg[key] = str(val)

    log_keys = ["bet_state_log", "cpo_state_log", "parking_state_log", "bet_property_log", "cpo_property_log", "parking_property_log", "model_log", "day_activity_log"]
    for k in log_keys:
        if k in cfg:
            try:
                orig = Path(cfg[k])
                cfg[k] = str(outdir / orig.name)
            except Exception:
                cfg[k] = str(outdir / f"{k}.parquet")

    cfg_path = outdir / "config_run.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return cfg_path


def write_vehicle_config(base_config_path: Path, outdir: Path, params: dict, vehicle_profiles: set) -> Path:
    with open(base_config_path, "r") as f:
        cfg = yaml.safe_load(f)

    vehicles_params = params.get("vehicles", {})

    for profile in vehicle_profiles:
        cfg_vehicle_path = os.path.join(cfg.get("truck_profiles_path", {}), profile + ".yaml")
        with open(cfg_vehicle_path, "r") as f:
            cfg_vehicle = yaml.safe_load(f)

        if profile in vehicles_params:
            updates = vehicles_params[profile]
            clean_updates = {
                k: v for k, v in updates.items()
                if v is not None and not (isinstance(v, float) and pd.isna(v))
            }
            deep_update(cfg_vehicle, clean_updates)
        cfg_path = outdir / f"{profile}.yaml"
        with open(cfg_path, "w") as f:
            yaml.safe_dump(cfg_vehicle, f, sort_keys=False)
    return


def deep_update(base: dict, updates: dict):
    for key, val in updates.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], val)
        else:
            base[key] = val


# main.py reports its own progress via tqdm (e.g. "Running model...:  42%|..."), which writes
# each update terminated with '\r' rather than '\n'. Matched against the raw byte stream so a
# run's progress bar can be driven off main.py's own step counter instead of guessing.
_PROGRESS_RE = re.compile(rb"(\d{1,3})%\|")


def run_one(python_exe: str, main_script: Path, cfg_path: Path, outdir: Path, timeout: int = None, progress_cb=None):
    log_path = outdir / "run.log"
    repo_root = main_script.parent.parent
    proc = None
    try:
        proc = subprocess.Popen(
            [python_exe, str(main_script), "--config", str(cfg_path)],
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

        def _stream():
            buf = b""
            with open(log_path, "wb") as lf:
                while True:
                    chunk = proc.stdout.read(1024)
                    if not chunk:
                        break
                    lf.write(chunk)
                    if progress_cb is not None:
                        buf += chunk
                        *complete, buf = re.split(rb"[\r\n]", buf)
                        for piece in complete:
                            match = _PROGRESS_RE.search(piece)
                            if match:
                                progress_cb(int(match.group(1)))

        reader = threading.Thread(target=_stream, daemon=True)
        reader.start()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            reader.join(timeout=5)
            return (cfg_path, -2)
        reader.join()
        return (cfg_path, 0 if proc.returncode == 0 else proc.returncode)
    except Exception:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        return (cfg_path, -3)


class RunProgressBars:
    """Keeps one tqdm progress bar per concurrently-running simulation, in addition to the
    overall bar, by handing out a fixed pool of terminal-line "slots" (one per worker)."""

    def __init__(self, n_slots: int):
        self._lock = threading.Lock()
        self._free_slots = list(range(n_slots))
        self._bars = {}

    def acquire(self, run_name: str) -> int:
        with self._lock:
            slot = self._free_slots.pop(0)
            bar = tqdm(total=100, position=slot + 1, desc=f"[{run_name}]", leave=False,
                       bar_format="{desc}: {percentage:3.0f}%|{bar}|")
            self._bars[run_name] = bar
        return slot

    def update(self, run_name: str, percent: int) -> None:
        with self._lock:
            bar = self._bars.get(run_name)
            if bar is not None:
                bar.n = min(percent, 100)
                bar.refresh()

    def release(self, run_name: str, slot: int) -> None:
        with self._lock:
            bar = self._bars.pop(run_name, None)
            if bar is not None:
                bar.close()
            self._free_slots.append(slot)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", required=True, help="Base YAML config path")
    parser.add_argument("--param-file", required=True, help="CSV or YAML with parameter sets")
    parser.add_argument("--output-root", default=str(Path(__file__).parents[1] / "output"), help="Root output folder for runs")
    parser.add_argument("--python", default=sys.executable, help="Python executable")
    parser.add_argument("--main-script", default=str(Path(__file__).parents[1] / "src" / "main.py"), help="Path to main.py")
    parser.add_argument("--workers", type=int, default=2, help="Parallel workers (default 2)")
    parser.add_argument("--timeout", type=int, default=None, help="Optional timeout per run (seconds)")
    parser.add_argument("--input-dir", required=True, help="Local directory containing input files (cpo_list, bet_list, etc.)")
    args = parser.parse_args()

    # Resolve all path arguments to absolute paths against the invocation cwd *before* changing
    # directory below, so they stay correct regardless of where the script was launched from.
    base_config = Path(args.base_config).resolve()
    param_file = Path(args.param_file).resolve()
    main_script = Path(args.main_script).resolve()
    output_root = Path(args.output_root).resolve()
    input_dir = Path(args.input_dir).resolve()

    if not input_dir.is_dir():
        sys.exit(f"--input-dir '{input_dir}' does not exist or is not a directory.")

    # main.py's subprocess is always launched with cwd=repo_root (see run_one), so any relative
    # path inside the base config (truck_profiles_path, battery_profiles_path, ...) is resolved
    # against repo_root there. Match that here so write_vehicle_config resolves the same paths
    # the same way, regardless of the directory this script itself was invoked from.
    repo_root = main_script.parent.parent
    os.chdir(repo_root)

    df = read_param_file(param_file)
    if df.shape[1] == 0:
        sys.exit("Parameter file must contain at least one column with parameter names and values.")
    print(f"Varying parameters: {list(df.columns)}")

    with open(base_config, "r") as f:
        base_cfg_data = yaml.safe_load(f)

    input_keys = ["cpo_list", "bet_list", "parking_list"]

    local_inputs = {}
    for key in input_keys:
        filename = base_cfg_data.get(key)
        if not filename:
            sys.exit(f"Base config must specify '{key}'.")
        local_path = input_dir / Path(filename).name
        if not local_path.exists():
            sys.exit(f"Input file not found: {local_path}")
        local_inputs[key] = local_path
        print(f"Using local input '{key}': {local_path}")

    # vehicle_profile is assigned at simulation init from vehicle_profile_shares, not
    # baked into bet_list.parquet anymore, so read the profile set from the base config.
    vehicle_profiles = set(base_cfg_data.get("vehicle_profile_shares", {}).keys())

    # A per-run simulation is mostly the parent process waiting on a subprocess, so a thread
    # pool (rather than a process pool) is enough parallelism and lets every run's progress bar
    # live in the same terminal, positioned under the overall bar.
    progress_bars = RunProgressBars(args.workers)

    def run_row(idx, row):
        run_name = str(idx)
        outdir = prepare_outdir(output_root, run_name)
        cfg_path = write_run_config(base_config, outdir, row, overrides=local_inputs)
        write_vehicle_config(base_config, outdir, row, vehicle_profiles)
        slot = progress_bars.acquire(run_name)
        try:
            cfg_path, rc = run_one(
                args.python, main_script, cfg_path, outdir, args.timeout,
                progress_cb=lambda pct: progress_bars.update(run_name, pct),
            )
        finally:
            progress_bars.release(run_name, slot)
        return run_name, cfg_path, rc

    futures_map = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for idx, row in df.iterrows():
            fut = ex.submit(run_row, idx, row)
            futures_map[fut] = str(idx)

        total = len(futures_map)
        overall = tqdm(total=total, desc="Simulations", position=0)
        for fut in as_completed(futures_map):
            run_name, cfg_path, rc = fut.result()
            overall.update(1)
            if rc == 0:
                print(f"[{run_name}] finished successfully -> {cfg_path.parent}")
            elif rc == -2:
                print(f"[{run_name}] timed out -> {cfg_path.parent}")
            elif rc == -3:
                print(f"[{run_name}] unexpected error -> {cfg_path.parent}")
            else:
                print(f"[{run_name}] failed (rc={rc}) -> {cfg_path.parent}")
        overall.close()


if __name__ == "__main__":
    main()
