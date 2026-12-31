<!-- # TRUCCS: Agent-Based Truck Charging and Infrastructure Coordination Simulator -->
<h1>TRUCCS: Agent-Based Truck Charging and Infrastructure Coordination Simulator</h1>

<div align="center">
  <img src="docs/TRUCCS_Logo_New.png" width="50%" />
</div>

<h3>An agent-based framework for simulating electric truck operation and charging infrastructure coordination</h3>
An Agent-Based Model (ABM) simulating the interaction between Battery Electric Trucks (BETs), Charging Point Operators (CPOs), and standalone truck-parking facilities. The simulation models realistic truck driving, charging behavior, reservation negotiation, rest/parking logistics, and power grid constraints to analyze how electrified HDV fleets interact with emerging charging infrastructure.

<h4>Created by</h4>
Niclas Klein, M. Sc.<br>
Institute of Automotive Technology<br>
Department of Mobility Systems Engineering<br>
TUM School of Engineering and Design<br>
Technical University of Munich<br>
<a href="mailto:niclas.klein@tum.de">niclas.klein@tum.de</a><br>
May 13th, 2026

<h4>Contributors</h4>
Fabian Bussieweke, M.Sc. - Research associate 

<!-- <h4>Related Publications</h4>
tbd -->


<h4>Licencing</h4>

TRUCCS is licensed under the Apache 2.0 open source license.<br>
The full license text can be found in the LICENSE file in the root directory of the repository.

<h4>Getting started: illustrative example</h4>

The fastest way to try TRUCCS is the illustrative example of the SoftwareX paper (15 % electrified long-haul truck trips in Germany). Its [README](data/illustrative_example/README.md) in [`data/illustrative_example/`](data/illustrative_example/) explains step by step how to install TRUCCS, download the input data from Zenodo, run a single simulation or the batch of paper scenarios.

---

<details open>
<summary><h3>Overview</h3></summary>

<!-- ## Overview -->

The model places three types of autonomous agents in a shared environment:

- **BET agents** - electric trucks that plan routes including stops, manage state-of-charge (SOC), drive their preplanned tours, adapt to queue conditions and optionally request charging (and optionally parking) reservations
- **CPO agents** - charging stations that manage power allocation, handle reservations, operate queues across CCS, MCS, and LPC charger types, and also manage their own additional parking lots
- **PARKING agents** - standalone truck-parking facilities with no charging infrastructure at all, used by BETs to take a legally mandated rest break away from a charger

The simulation outputs detailed per-agent state logs (parquet) for downstream analysis of efficiency, utilization, reservation success rates, and charging economics.

The diagram below illustrates the full simulation pipeline, from raw input data through preprocessing and agent instantiation to the running simulation.

<div align="center">
  <img src="docs/figures/software_scheme.svg" width="100%" alt="Software architecture diagram showing the preprocessing pipeline (CPO and BET population data, OSM road network, GraphHopper routing) feeding into the Mesa ABM simulation with BET, CPO, and PARKING agents." />
</div>

The pipeline splits into two parallel preprocessing branches:

**CPO (+ parking) preprocessing:** Reads a charging infrastructure CSV containing site locations and grid connection capacities. The result is a `cpo_list.parquet` with one row per station, holding geometry, grid limits (`site_power_max`), `status`, and the existing charger counts from the infrastructure CSV (`ccs_min_400`/`mcs_min_1000`/`ccs_min_150`, stored in the `charge_points` column). The simulation keeps these counts only for sites with `status == 'operating'`. The facility model sizes the chargers of all other stations in `CPO.__init__` from the parameters in the general config file. This script also cross-references a DATEX II parking-lot XML file (`data_parking_lots`). Parking lots matching a CPO site are attached to the CPO's row in cpo_list, while the remainder are written out as a separate `parking_list.parquet` for standalone `PARKING` agents.

**BET preprocessing:** Two steps in sequence. First, a traffic preprocessing step (`model_initialization_bet_traffic.py`) routes each OD pair from a raw European HDV traffic matrix through GraphHopper to determine which routes cross the specified simulation area. It clips each route at the area boundary, computes `distance_before_area_entry`/`distance_after_area_exit`/`route_length_in_area`, and writes a filtered CSV containing only the routes that pass through the area. Second, `model_initialization_bet.py` consumes that filtered CSV to build a fleet: for each agent a tour sequence and an uncapped, distribution-sampled payload are drawn from the population data, a departure time-of-day is sampled, every tour leg is routed via GraphHopper, and the detour from the route to every reachable CPO (within `cpo_max_detour_time`) and, optionally, every reachable parking lot (within `parking_max_detour_time`) is pre-computed and stored. Detours are read out of two GraphHopper shortest-path trees per station rather than re-routed per (station, route) pair: a *forth* tree (reverse-flow, "leaving the route at this edge, the station is t/d away") and a *back* tree ("from the station, this route edge is t/d away"), so every station carries **two separate legs** - out and back - which are asymmetric in general (exit and re-entry ramps are different roads) and are never reconstructed by doubling one of them. If a route's selected alternative dips outside the simulation area mid-route for longer than `max_intermediate_area_excursion_km` (e.g. a detour through a neighboring country with no mapped charging infrastructure), it is truncated to its longest in-area stretch instead of kept whole - not necessarily the first or last stretch, if the boundary is crossed more than twice - and the trimmed-off distance is folded into that tour's `distance_before_entry`/`distance_after_exit` rather than discarded. Tours that are unroutable, or fall below `min_route_distance`/`min_route_distance_total` once truncated, are rejected and resampled from the same weighted OD pool (up to 5 rounds) so the final population still reaches `n_bet`. `min_route_distance` is measured against the distance actually *driven* in the area, so no-road (ferry) segments do not count towards it and pure sea crossings drop out entirely. The output is a `bet_list.parquet` with one row per agent.

**Simulation:** All three initialization files (bet_list, cpo_list, parking_list) are loaded by the Mesa orchestrator (`src/main.py`) at startup, which instantiates all agents and advances them in `dt`-second timesteps. Each step follows a fixed sequence:

1. **Charging-stop planning:** Every BET without a current plan re-solves one. A planning strategy returns an **ordered stop plan for the remaining tour** (not a ranked list of alternatives for the next stop): charging stations and/or parking lots in route order, each with its break type, charger type, dwell duration and SOC target. The agent executes the head of that list; `charge_stop_planning_tour` decides whether the tail is kept (`full_tour_planning`) or thrown away and re-solved after every stop (`next_tour_stop`). In reservation mode, request messages are sent to the target station's reservation controller ahead of arrival and the BET evaluates the returned slot alternatives and either confirms or rejects.
2. **CPO step:** Each CPO distributes available site power across its active charge points (respecting the grid connection limit), advances its charging and (optionally) parking-lot reservation schedules (if enabled), and manages separate first-come-first-served queues for CCS, MCS, LPC, and parking.
3. **PARKING step:** Each standalone parking agent advances its own reservation schedule (if enabled) and manages its ad-hoc parking queue, mirroring the parking-lot logic embedded in the CPO agent.
4. **BET step:** Each BET updates its position and velocity via the selected movement model (`basic`, `longitudinal` or `longitudinal_acc`), discharges the battery accordingly, drives the detour legs to and from a planned station as their own route legs, and handles charger/parking-spot login/logout on arrival and departure. Segments flagged as no-road driving (ferries) advance on time rather than on the vehicle model, and consume no energy.

</details>

---

<details>
<summary><h3>Framework Structure</h3></summary>

```
truccs/
├── config/                        # YAML configuration files and scenario definitions
│   ├── model_parameters.yaml      # Canonical config
│   ├── battery/                   # Battery cell specifications per vehicle type
│   ├── vehicle/                   # Vehicle profiles - electric (MAN eTGX) and its ICE diesel-baseline counterpart (MAN TGX), each tagged with its own `powertrain_type`
│   └── scenarios/                 # Batch parameter-sweep definitions (CSV or YAML), e.g. batch_parameters_software_x.yaml
├── graphhopper/                   # GraphHopper server configuration and the custom truck profile (preprocessing only)
├── data/
│   └── illustrative_example/      # Input data of the SoftwareX example (README and battery_properties/ in the repository, the rest from Zenodo)
│       ├── initialization/            # Pre-built BET, CPO, and PARKING agent rosters (parquet)
│       ├── population/                # Truck traffic matrices and the filtered truck flows
│       ├── population_characteristics/# Start-time, payload, velocity and acceleration distributions
│       ├── road_network/              # CPO/parking locations, NUTS/state borders, road grid cache
│       └── battery_properties/        # OCV curves, internal resistance, C-rate limits
├── src/                           # Core simulation engine
│   ├── main.py                    # Charging_Market orchestrator (mesa.Model)
│   ├── agents/
│   │   ├── bet_agent/
│   │   │   ├── bet_agent.py            # BET agent: construction, step() lifecycle, stuck/arrival bookkeeping, mesa hooks
│   │   │   ├── bet_config.py           # BETConfig: fleet-wide settings parsed once from the YAML, shared by every BET
│   │   │   ├── plan_supervisor.py      # When to plan, is the committed stop still viable, what to do when a station is rejected on arrival
│   │   │   ├── behavior_model/         # FSM dispatcher + per-state handlers (charging, queueing, parking, detour legs, arrival): shared base + two station-request variants
│   │   │   ├── planning_model/         # Reachability simulators + pluggable planning strategies (planning_strategies/)
│   │   │   └── reservation_model/      # Charging/parking reservation negotiation and cancellation
│   │   ├── cpo_agent/                  # CPO logic: agent, scheduling_model/ (reservation controllers), csms/ (power-distribution strategies), facility_model/ (site facility models)
│   │   └── parking_agent/              # Standalone parking-lot agent, parking_lot_logic shared with CPO-hosted parking, scheduling_model/ (parking reservation controllers)
│   ├── models/
│   │   ├── vehicle/                    # Vehicle models (registry), movement models, consumption and longitudinal (force-based) power demand
│   │   ├── battery/                    # Charging and discharging physics (3 selectable models)
│   │   └── charge_stop_planning/       # Reservation message DTOs (charging + parking)
│   └── utils/                          # Enums, dataclasses, module registry (pluggable modules found by folder), logger, routing client (incl. SPT detour maps), road grid, pre-route stats, virtual corridor, HOS break credit, config validation, misc utilities
├── preprocessing/                 # Data preparation scripts
├── postprocessing/                # KPI calculations and plots
├── scripts/                       # Batch execution wrapper
├── docs/                          # Architecture diagram, figures, logo
├── output/                        # Simulation results (auto-generated)
└── pyproject.toml
```

</details>

---

<details>
<summary><h3>Prerequisites</h3></summary>

- Python 3.12+
- A running GraphHopper instance configured with the custom HDV routing profile (preprocessing only; the simulation runs on the preprocessed agent lists)
- Dependencies listed in `pyproject.toml`

```bash
pip install -e .
```

Libraries (pinned in `pyproject.toml`): `mesa==3.1.1`, `numpy==2.1.3`, `pandas==3.0.1`, `geopandas==1.0.1`, `shapely==2.1.2`, `pyproj==3.7.0`, `PyYAML==6.0.2`, `pyarrow==22.0.0`, `matplotlib==3.10.0`, `tqdm==4.67.1`, `numba==0.62.1` (JIT-compiles the inner loops of the battery models, used both while driving and charging and by the planners' charging-time estimate), `requests==2.32.3`.

<h4>GraphHopper Setup</h4>

[GraphHopper](https://github.com/graphhopper/graphhopper) is an open-source routing engine for OpenStreetMap data. TRUCCS uses it only in the preprocessing, to route the truck trips and to find the charging sites and parking facilities within reach of each route. The simulation itself reads the preprocessed agent lists and needs no routing server. The illustrative example was preprocessed with GraphHopper 11.0.

The folder [`graphhopper/`](graphhopper/) holds the server setup used for TRUCCS:

| File | Content |
|---|---|
| [`graphhopper/config.yaml`](graphhopper/config.yaml) | Server configuration: OSM extract, elevation data, encoded values, the profiles and the port (`8989`). |
| [`graphhopper/truck_40t.json`](graphhopper/truck_40t.json) | Custom model of the profile `cp_truck_40t`, a 40 t tractor-trailer combination. It limits the speed to 80 km/h and reduces it by road class, urban density, curvature, surface and slope. It excludes roads that are closed for heavy goods vehicles or too restrictive in weight (12 t), height (3.7 m), width (2.44 m) or length (16.5 m), and it prefers motorways and trunk roads. |

To start a server (Java 17 or newer is required):

1. Create a working directory and copy `config.yaml` into it. Copy `truck_40t.json` into a subfolder `profiles/` (`custom_models.directory` in the config).
2. Download an OpenStreetMap extract in `.osm.pbf` format, e.g. from [Geofabrik](https://download.geofabrik.de/), into a subfolder `data/` and set `datareader.file` in `config.yaml` to it. The extract must cover the simulation area and every region in which trips start or end. Cross-border trips are routed from their origin to their destination, so the illustrative example uses the extract of Europe. The checked-in config points to a Bavaria extract, which is enough for a first test.
3. Download the GraphHopper web server and start it from the working directory:

   ```bash
   wget https://repo1.maven.org/maven2/com/graphhopper/graphhopper-web/11.0/graphhopper-web-11.0.jar
   java -Xmx16g -jar graphhopper-web-11.0.jar server config.yaml
   ```

   The first start imports the extract, downloads the elevation tiles and prepares the profiles. The result is stored in `graph-cache/`, so later starts are fast. Delete `graph-cache/` after every change of the extract, the encoded values or a profile. The import of a large extract takes hours and needs far more memory than a single federal state, so adapt `-Xmx` to the extract.
4. Check the server with `curl http://localhost:8989/health`, which answers `OK`. `http://localhost:8989/info` lists the available profiles and `http://localhost:8989/maps/` shows a map to test routes.

TRUCCS relies on these parts of the configuration, so keep them if you write your own:

- a profile with the name set in `routing_profile` (`cp_truck_40t`),
- `road_environment` in `graph.encoded_values`, which is requested as a path detail of every route,
- an elevation provider (`graph.elevation.provider`) if `enable_elevation_data` is `true`,
- the `/route` and `/spt` endpoints, which are both part of the standard web server.

Routing results depend on the OpenStreetMap extract and the GraphHopper version, so a repeated preprocessing can differ slightly from the published agent lists.

Set the endpoint in the TRUCCS config:

```yaml
graphhopper_url: 'http://localhost:8989'
routing_profile: 'cp_truck_40t'     # represents a tructor-trailer vehicle
enable_elevation_data: true         # include road grade in the energy model
n_workers_routing: 10               # parallel routing workers during preprocessing
routing_batch_size: 500             # requests per batch call
multiple_route_alternatives: 3      # alternative routes requested per BET init routing (0 disables)
```

Besides the routing endpoint, preprocessing also uses GraphHopper's **shortest-path-tree (SPT) endpoint** (`/spt`, columns `edge_id,time,distance`), once per station in each direction, with the tree's `time_limit` set to `cpo_max_detour_time` / `parking_max_detour_time`. A station is admitted for a route when the route has at least one edge from which the station is reachable *and* at least one edge reachable from the station, and the cheapest such edge in each direction fixes the two detour legs. Both legs are therefore bounded individually - the budget is per leg, not for the round trip - so a station on the opposite carriageway stays a candidate but carries its real (longer) cost.

During BET initialization, every truck tour is routed once via GraphHopper and the detour legs to every reachable CPO (and, if `enable_parkings` is enabled, every reachable parking lot) are read out of those trees. `calculate_detour: false` writes zero detour legs into `bet_list` **and** makes the simulation skip the `driving_to_station`/`driving_from_station` phases entirely, i.e. it models every station as if it sat directly on the route - it is a modelling switch, not a preprocessing-speed switch (the legs come out of the SPT maps at no extra routing cost). `calculate_detour_parking_lots` is the preprocessing-side equivalent for parking lots; it has no runtime counterpart, parking detours are driven or skipped according to `calculate_detour`. When `multiple_route_alternatives = n`, graphhopper is requested to return n alternative routes which are then processed, to get the alternative with the smallest largest gap between consecutive charging stations along the route (geometric criterion, independent of any per-agent SOC/battery assumption). The "best" route is then selected and committed to `bet_list`, together with **its own** length and endpoints (a row must never mix one alternative's length with another's segments - the movement model's horizon is `distance_to_destination` and the planner's is the segment list, and when they disagree a truck can never finish its route). The simulation can't switch alternatives later.

</details>

---

<details>
<summary><h3 id="workflow">Workflow</h3></summary>

The input data of the illustrative example of the SoftwareX paper is published on Zenodo; [`data/illustrative_example/README.md`](data/illustrative_example/README.md) describes how to get it, how it is used and where the results are stored.

<h4>1. Configure</h4>

Edit [`config/model_parameters.yaml`](config/model_parameters.yaml) to set:

- GraphHopper URL and routing profile
- Number of BET, CPO, and parking agents
- Electrification share, simulation duration, timestep (`dt`)
- Intelligence levels for BET, CPO, and parking agents
- Input/output file paths
- ...

See the full [Configuration Reference](#configuration-reference) below.

<h4>2. Preprocessing</h4>

Preprocess the BET traffic population. Requires a running GraphHopper instance. Routes each OD pair from the raw HDV traffic matrix through the simulation area, clips routes at the area boundary, and computes entry/exit distances. Only routes that cross the simulation area are kept. The output CSV is consumed by the BET agent initialization step and can be reused for multiple BET initializations and simulations as long as the simulation area does not change:

```bash
python preprocessing/model_initialization_bet_traffic.py --config config/model_parameters.yaml
```

Initialize CPO (and parking) agents. Must be done before initializing the bet_list. This reads the CPO location CSV (`data_charging_infrastructure`), cross-references the DATEX II parking-lot XML (`data_parking_lots`) to attach co-located parking lots to CPO sites, and writes `cpo_list.parquet` (site geometry, power, status) plus, if `enable_parkings: true`, a separate `parking_list.parquet` for standalone parking lots:

```bash
python preprocessing/model_initialization_cpo.py --config config/model_parameters.yaml
```

Initialize BET agents. Requires a finished CPO (and Parking) parquet, the traffic preprocessing output CSV, and a running GraphHopper instance. Samples start times, payloads, and average velocities from empirical distributions, routes each truck (requesting `multiple_route_alternatives` alternatives and committing the one with the smallest largest station gap), maps charging stations and parking lots onto its segments, and resolves both detour legs to every reachable station from GraphHopper's shortest-path trees. Rows that fail the distance thresholds after route truncation are resampled, so the population still reaches its target size:

```bash
python preprocessing/model_initialization_bet.py --config config/model_parameters.yaml
```

<h4>3. Run Simulation</h4>

```bash
python src/main.py --config config/model_parameters.yaml
```

For parameter sweeps (local machine):

```bash
python scripts/run_batch_simulation_local.py \
  --base-config config/model_parameters.yaml \
  --param-file config/scenarios/batch_parameters_software_x.yaml \
  --input-dir data/illustrative_example/initialization \
  --output-root output/software_x \
  --workers 4
```

`--input-dir` must point to the local directory containing the input parquet files (`cpo_list`, `bet_list`, `parking_list`, etc.) referenced in the base config. `--output-root` defaults to `output/`, `--workers` to 2; `--timeout` (seconds per run), `--python` and `--main-script` are optional. `--param-file` accepts either a flat CSV (one row per scenario, column headers are the overridden config keys) or a YAML file holding a top-level list of per-scenario override dicts (each entry can also carry a nested `vehicles:` block to override vehicle-profile YAML fields, e.g. `battery_energy_netto`, per scenario); see [`config/scenarios/`](config/scenarios/) for the checked-in sweeps. Results are written directly to `--output-root`, one numbered subfolder per scenario, each with the fully resolved `config_run.yaml` it was run with. Scenarios run in a thread pool (each thread mostly waits on its own `main.py` subprocess) with a live per-run progress bar parsed from that subprocess's own stdout.

<h4>4. Postprocessing</h4>

```bash
python postprocessing/postprocessing_main.py --config config/model_parameters.yaml --postprocessing-config postprocessing/postprocessing_parameters.yaml
```

`--postprocessing-config` defaults to `postprocessing/postprocessing_parameters.yaml`. Configure the analysis via [`postprocessing/postprocessing_parameters.yaml`](postprocessing/postprocessing_parameters.yaml) (`plot:` selects a single named plot, `calculations:` is a list of KPI computations to run). `--output-folder` and `--calculations` override the `output_folder` and `calculations` entries of that file from the command line. For a batch/scenario sweep, the calculation functions iterate every numeric subfolder of `output_folder` automatically (`--workers` parallelizes calculations across subfolders); `subfolders_to_include` optionally restricts a batch calculation run to specific subfolder(s)/run indices instead of processing all of them. If `plot:` is set, the plot is made **before** the calculations of the same call, so run the calculations first and the batch plots that read their CSVs afterwards (with `calculations: []`). The calculations:

| Calculation | What it measures | Per-run output (written into each subfolder) | Aggregate output |
|---|---|---|---|
| `cpo_utilization` | Avg. CPO charge-point utilization (time/power/energy) over 24h | `cpo_utilization.csv` (per-charge-point detail, one row per CPO) | `cpo_utilization.csv` |
| `parking_utilization` | Avg. share of occupied parking spots over the logged day, for the parking of CPO sites, the stand-alone parking lots and both together | `parking_utilization.csv` (per site) | `parking_utilization.csv` |
| `relative_trip_time_loss` | Per-agent relative trip-time loss vs. a matched internal combustion engine truck (ICET) baseline run (matched on `diesel_baseline_match_keys`), as plain, penalized and censored mean/median | `bet_trip_times_all.csv` (trip status/length/time for every BET agent in that run, extended with the per-agent plain/penalized/censored loss) | `relative_trip_time_loss.csv` |
| `bet_final_activities` | Counts of BET agents per final activity state (arrived / stuck / still in operation) | *(none - aggregate only)* | `postprocessing/bet_final_activities.csv` |
| `bet_stop_stats` | Energy recharged and time spent at stops (queueing, charging, breaks and rests) per truck of the logged day, as mean per truck and fleet total | `bet_stop_stats.csv` (per agent) | `bet_stop_stats.csv` (per run) |

Plots (selected via the `plot:` key, one per call); the settings of every plot are in the section of the same name in `postprocessing_parameters.yaml`:

- **Single run** (`output_folder` points at one run folder):
  - `bet_activity_plot`: number of trucks per activity over time for the log-day cohort, optionally overlaid with all trucks active on that day.
  - `day_activity_plot`: the same plot sourced from `day_activity_log`, covering every live BET agent during the log day's window rather than just the log-day cohort.
  - `plot_bet_tour_profiles`: SOC, power, velocity, driving clocks or elevation of selected trucks over time or distance.
  - `plot_cpo_profiles`: utilization, chargers and parking spots in use, and charging power of selected sites over the time of day.
- **Batch comparison** (`output_folder` points at the batch root; each plot reads the CSV of the calculation of the same name, one bar or box per scenario selected in `groups_to_include`):
  - `plot_relative_trip_time_loss_bar`: mean, median, std or cv of the relative trip time loss per scenario.
  - `plot_relative_trip_time_loss_boxplot`: per-truck distribution of the relative trip time loss per scenario.
  - `plot_cpo_utilization_bar`: charger utilization in terms of time or power.
  - `plot_bet_stop_stats_bar`: energy recharged or time spent at stops.
  - `plot_bet_final_activities_stacked`: share of trucks arrived, still in operation and stuck at the end of the simulation.

`relative_trip_time_loss_metric` picks the plain, penalized or censored loss for both loss plots. A batch that does not vary the electrification share needs `share_electrified_constant`.

Code layout: `postprocessing_main.py` (entry point, lists of calculations and plots), `postprocessing_calculations.py`, `plots_single_run.py`, `plots_batch.py`, `plot_style.py` (fonts, figure size, saving), `postprocessing_utils.py` (log reading).

</details>

---

<details>
<summary><h3 id="simulation-architecture">Simulation Architecture</h3></summary>

<h4>Orchestrator - [`src/main.py`](src/main.py)</h4>

`Charging_Market(mesa.Model)`. Each timestep (`dt`) it:

1. (Multi-day only) At every 24h boundary reached since the last spawn, reloads the `bet_list` and spawns that day's BET cohort with start times shifted to the new date
2. Runs charging-stop planning for every BET agent that currently has no plan and is driving, or is still waiting for its start with `bet_charging_planning_during_disposition` on and its start less than `planning_time_before_start_threshold` ahead (`charging_stop_planning_step`; a failed solve is retried at most once per `charging_stop_replanning_frequency`)
3. Steps all CPO agents (power distribution, queue management, reservation scheduling, ...)
4. Steps all PARKING agents (reservation scheduling and ad-hoc queue management, ...)
5. Steps all BET agents (movement, charging, resting, SOC update, charger/parking-spot login/logout, ...)
6. Periodically flushes state logs to parquet and resets the in-memory datacollector - BET/CPO/PARKING per-agent state logs flush once (steps since the last flush × logged agents) reaches `data_storing_frequency`. The step interval is derived from the largest *logged* agent population still in the simulation (for BET the log-day cohort's live trucks, not the total live population), so flushes get rarer as trucks leave and the parquet files stay about the same size, while the model-level logs (`model_log`, `day_activity_log`) flush independently on `storing_frequency_model`

<h5>Multi-day simulation &amp; logging</h5>

`simulate_number_of_days` sets how many 24h cohorts are simulated in sequence. Day 1's cohort is created synchronously at startup, later cohorts are spawned by `step()` as each day end is crossed, all sampled from the same `bet_list` init file with per-agent start times shifted to the new day (original time-of-day kept). Because cohorts overlap (a day's stragglers can still be driving once the next day's cohort spawns) every BET agent is tagged with the (1-based) day index of its own cohort (`bet_cohort_ids`) so logging and early-stop can key off cohort membership rather than wall-clock time.

Only one cohort, selected by `log_day_index`, gets its BET state/property rows written out. State/model logging for BET/CPO/PARKING doesn't start until that day's own 24h window begins (`log_day_start`), so a `log_day_index > 1` run skips writing detailed logs for the earlier warm-up day(s) while still simulating them. `run_model` polls every 1000 steps and stops the run early once every BET agent from the log-day cohort has left the simulation (`_log_day_cohort_finished`), instead of always running out to `max_steps`. At the end of a run it also prints a console-only summary of stuck/arrived agent counts broken down by cause (SOC, continuous-driving-time limit, daily-driving-time limit) with the average distance traveled before getting stuck.

Independently, `enable_day_activity_logging` collects a second, coarser model-level log (`day_activity_log`) for just the log day's own 24h window: unlike the main `bet_activity` model-log column (restricted to the log-day cohort), `bet_activity_all` in this log counts every currently live BET agent, including stragglers from other cohorts - plotted via `day_activity_plot` in postprocessing (see [Workflow](#workflow) step 4).

`model_seed` (optional) seeds the model: it fixes the agent activation order (`shuffle_do`) and every `model.random` draw, which makes a run reproducible. Unset, every run draws a fresh seed. Before any agent is built, `validate_module_selection` ([`src/utils/module_selection.py`](src/utils/module_selection.py)) checks the selected modules and the reservation timers and raises on an unknown module or an inconsistent combination, see [Reservation Framework](#reservation-framework).

Agents are created in a fixed order at startup - CPO, then PARKING (only if `enable_parkings: true`), then BET - because BET initialization pre-computes detour times against the already-instantiated CPO/PARKING rosters. State and property logging is split into three parallel reporter sets (BET/CPO/PARKING), each written to its own parquet file with auto-incremented filenames (`utils.find_free_filename`) so repeated runs never overwrite previous output. A shared set of model-level helper methods (`_login_charge_point`, `_login_cpo_queue`, `_login_reserved_queue`, `_login_parking_lot`, `_login_parking_lot_queue`, `_login_parking_lot_reserved_queue`, and their `_logout_*` counterparts) mediate all charger/queue/parking-spot state changes. The parking-related helpers transparently dispatch between `model.cpo_by_id` and `model.parking_by_id`, which is what lets a BET treat a CPO's own parking spots and a standalone `PARKING` agent's spots identically.

<h4 id="adding-your-own-module">Adding your own module</h4>

Planners, behavior models, reservation controllers, vehicle and battery models, facility models and power-distribution strategies are pluggable. Each kind has a base class and a folder. To add one, put a Python file with a subclass of the base class into the folder, give the class a `name`, and select that name in `config/model_parameters.yaml`:

```python
# src/agents/bet_agent/planning_model/planning_strategies/my_planner.py
from agents.bet_agent.planning_model.bet_planning_base import BETPlanningBase


class MyPlanner(BETPlanningBase):
    name = 'my_planner'

    def calc_charging_stops(self, planning_start_route_state=None, planning_start_soc=None, planning_time_horizon=None,
                            battery_energy=None, *, reservation_pricing, **kwargs):
        ...
```

```yaml
bet_planning_logic: 'my_planner'
```

No other file has to be edited. The first time a module of a kind is needed, every file of its folder is imported and each subclass with a `name` becomes selectable ([`src/utils/registry.py`](src/utils/registry.py)). At startup, `validate_module_selection` ([`src/utils/module_selection.py`](src/utils/module_selection.py)) checks every key below and names the available modules if a value matches none.

| Config key | Base class | Folder | Implement | Built-in names |
|---|---|---|---|---|
| `bet_planning_logic` | [`BETPlanningBase`](src/agents/bet_agent/planning_model/bet_planning_base.py) | `src/agents/bet_agent/planning_model/planning_strategies/` | `calc_charging_stops`; optionally `parse_config`, `default_behavior_model_class`, `supports_virtual_corridor` | `farthest_reachable`, `heuristic` |
| `bet_behavior_model` | [`BehaviorModelBase`](src/agents/bet_agent/behavior_model/behavior_model_base.py) | `src/agents/bet_agent/behavior_model/` | the station-request methods the two built-in models override | `planned_charger`, `choose_on_arrival` (`planner_default` takes the planner's own) |
| `bet_booking_logic` | [`BETReservationBase`](src/agents/bet_agent/reservation_model/bet_reservation_base.py) | `src/agents/bet_agent/reservation_model/` | the abstract methods of the base class | `no_reservation`, `reservation_simple`, `reservation_cost_aware` |
| `bet_vehicle_model` | [`VehicleModel`](src/models/vehicle/vehicle_model.py) | `src/models/vehicle/` | `movement_class`, `reachability_class`, `power_demand_class` (existing classes can be combined with new ones); optionally `needs_acceleration_distribution` | `basic`, `longitudinal`, `longitudinal_acc` (not validated) |
| `battery_model` | [`BatteryModelBase`](src/models/battery/battery_model.py) | `src/models/battery/` | the abstract methods of the base class | `battery_model_nominal_voltage`, `battery_model_c_rate`, `battery_model_ocv` (unset = no battery model attached) |
| `cpo_facility_model` | [`FacilityModel`](src/agents/cpo_agent/facility_model/facility_model.py) | `src/agents/cpo_agent/facility_model/` | `build` | `power_share` |
| `cpo_booking_logic` | [`CPOReservationController`](src/agents/cpo_agent/scheduling_model/cpo_reservation_base.py) | `src/agents/cpo_agent/scheduling_model/` | `manage_reservation` and the methods the built-in controllers override; `schedules_in_batches` with `process_batch_if_ready` if it answers in batches | `reservation_basic_time`, `reservation_basic_power`, `reservation_optimized` (`no_reservation` = no controller) |
| `cpo_energy_management` | [`CSMS`](src/agents/cpo_agent/csms/csms.py) | `src/agents/cpo_agent/csms/` | `allocate` | `csms_simple` |
| `parking_booking_logic`, `parking_lot_booking_logic` | [`ParkingReservationController`](src/agents/parking_agent/scheduling_model/parking_reservation_controller.py) | `src/agents/parking_agent/scheduling_model/` | override the methods to change | `reservation_time` (`no_reservation` = no controller) |

- A module reads its own settings from the raw configuration (`agent.config`), so a new configuration key needs no change elsewhere. A planner can instead parse its keys once per run in `parse_config`.
- Subclassing a built-in module and overriding one method is enough for a variant; the subclass needs its own `name`. A class without a `name` of its own is not selectable.
- Every file of a folder is imported, so a file that fails to import stops the run and the error names the file. Files whose name starts with an underscore are skipped.
- Two modules of one kind with the same `name` are an error.

<h4>BET Agent - [`src/agents/bet_agent/`](src/agents/bet_agent/)</h4>

The BET agent class itself ([`bet_agent.py`](src/agents/bet_agent/bet_agent.py)) is deliberately thin: construction, the per-tick `step()` lifecycle (start gating, stuck/arrival detection, removal), and the two methods mesa schedules on it (`charging_stop_planning_step`, `step`). Everything the truck *decides* or *does* lives in modules it composes at construction time and stores on a `BETBehavior` dataclass:

| Module | Config key | Package |
|---|---|---|
| Behavior FSM (dispatcher + state handlers) | `bet_behavior_model` (picks which of the two station-request variants is attached; by default the planner's own) | [`behavior_model/`](src/agents/bet_agent/behavior_model/) |
| Plan supervision | - (always present) | [`plan_supervisor.py`](src/agents/bet_agent/plan_supervisor.py) |
| Charging-stop planning | `bet_planning_logic` | [`planning_model/planning_strategies/`](src/agents/bet_agent/planning_model/planning_strategies/) |
| Reservation negotiation | `bet_booking_logic` (adds a reservation system on top of planning) | [`reservation_model/`](src/agents/bet_agent/reservation_model/) |
| Movement / physics | `bet_vehicle_model` | [`src/models/vehicle/`](src/models/vehicle/) |

`BET.__init__` looks each module up by its name in the registry of the module's base class, see [Adding your own module](#adding-your-own-module). A name that no module carries is rejected at startup with the list of the available ones. A planner declares what the agent wires up around it as class attributes on [`BETPlanningBase`](src/agents/bet_agent/planning_model/bet_planning_base.py): `default_behavior_model_class`, used when `bet_behavior_model` is `planner_default` (`BehaviorModelPlannedCharger`; `farthest_reachable` sets `BehaviorModelChooseOnArrival`), `supports_virtual_corridor` (default `False`), and the class method `parse_config(config)`, which parses the planner's own configuration keys once per run into `agent.planner_config` (the heuristic's cost weights; `None` for a planner without settings of its own). Whether a corridor is used at all is set in the config with `virtual_corridor_after_exit` / `virtual_corridor_before_entry`; `supports_virtual_corridor` only states whether the planner can plan over it. Both built-in planners can.

Fleet-wide settings (buffers, thresholds, HOS limits, SOC limits, cost weights - everything that is the same for every truck) are parsed and unit-converted **once** into a frozen [`BETConfig`](src/agents/bet_agent/bet_config.py) in `main.py` and handed to every agent; per-truck data (route, payload, start time, vehicle profile) arrives as separate `create_agents` columns. Per-truck overrides would be built there as `BETConfig.from_dict({**config, **overrides})`, one instance per distinct override set, with no change to the agent or its modules.

Dependency direction: `step()` → behavior model → (movement model | plan supervisor | the model's `_login_*`/`_logout_*` helpers); plan supervisor → planning strategy / reservation controller. Neither the planner nor the reservation controller calls back into the behavior model.

**Behavior FSM** - the state machine itself lives in [`behavior_model/behavior_model_base.py`](src/agents/bet_agent/behavior_model/behavior_model_base.py) and is shared by every configuration. It transitions the agent through `waiting_for_start → driving → driving_to_station → arrived_cpo/arrived_parking → prepare_charging(_overnight) → charging(_overnight) → resting_after_charging/overnight_resting_after_charging or parking_after_charging/overnight_parking_after_charging → prepare_driving → driving_from_station → driving`, plus `queueing(_overnight)`, `queueing_for_parking`, `parking`, `idle`, and the terminal `arrived_depot`/`arrived_destination`/`stuck` states (see the full 23-value `BETActivity` enum in [`src/utils/enums.py`](src/utils/enums.py)). Two subclasses differ only in **what happens on arrival at a station**:

- [`BehaviorModelChooseOnArrival`](src/agents/bet_agent/behavior_model/behavior_model_choose_on_arrival.py) (used by `farthest_reachable`) re-compares charger types on arrival: it estimates a waiting time per acceptable type, logs into the cheapest acceptable one, queues, or gives up on the station (`continue_no_cp_available`) if wait or price exceed `waiting_duration_max`/`charge_price_accept`.
- [`BehaviorModelPlannedCharger`](src/agents/bet_agent/behavior_model/behavior_model_planned_charger.py) (used by `heuristic`) takes the charger type the plan already chose: if it is not free, it queues for *that* type rather than re-deciding, because the plan already priced this station's wait and price for that charger when it selected it.

The base class holds both halves of the FSM: `step_behavior_model` dispatches on `(activity, activity_goal)`, and the per-state handlers it dispatches to (`charging`, `queueing`, `parking`, `idle`/`resting`, `drive_to_station`/`drive_from_station`, `register_reserved_cp`/`register_reserved_parking_lot`) sit in the same file, so one state's logic is readable in one place. Handlers reach truck state through `self.agent`.

**Plan supervision** - [`plan_supervisor.py`](src/agents/bet_agent/plan_supervisor.py) is the layer between executing a plan and producing one. It owns the per-tick planning trigger (`charging_stop_planning_step`, scheduled from `main.py` through mesa's `shuffle_do` on the agent hook of the same name; `_plan_charging_stop` runs the reservation controller's `manage_reservation`, waits out an open batch quote round, falls back to an ad-hoc solve if a negotiation found nothing and commits the first stop), the pre-arrival rechecks of the committed stop (`replanning_step` → SOC/time reachability, checked only below `soc_recharging_threshold`; published waiting time and price drift, skipped for a stop with a confirmed reservation; viability of a held reservation) and the arrival-rejection logic (`continue_no_cp_available` / `continue_no_parking_available`: queue here or redirect). It calls the planning strategy and the reservation controller; the behavior model calls it.

**Charging-stop planning** - [`planning_model/bet_planning_base.py`](src/agents/bet_agent/planning_model/bet_planning_base.py) defines the shared contract: `calc_charging_stops` (the one abstract method - an ordered list of `StopAction`s for the remaining tour), plus `select_charger`, `update_planned_charging_stop`, `_stop_has_reachable_followup` and `_state_after_stop`. A planner knows nothing about the reservation controller: every `calc_charging_stops` call states how the wait at a charging stop is to be priced (`ReservationPricing.none` / `always` / `cost_aware`, the controller's `pricing` for plans it will book, `none` for ad-hoc and feasibility solves), which keeps a solve a pure function of its inputs. The base also holds the one stop-cost function the strategies share (`single_stop_cost`, `_get_charging_price`): energy at the effective price plus driver time for dwell, detour and expected wait, where a rest-only stop queues for a parking spot at a parking lot and at a CPO alike. Reachability lookahead is computed by one of three "tour simulators" in [`planning_model/bet_charging_reachability.py`](src/agents/bet_agent/planning_model/bet_charging_reachability.py) (matched 1:1 to the three `bet_vehicle_model` values), which walk the agent's pre-routed segments up to `planning_time_horizon` and return one row per CPO/parking/depot/exit encountered: `[station_id, seg_idx, distance_to_route_exit, time_to_route_exit, soc_at_route_exit, detour_time, detour_distance, delta_soc_detour, station_type, detour_time_back, detour_distance_back, delta_soc_detour_back]` - i.e. both detour legs and the SOC each of them costs, separately. A `stop_predicate` can be passed so the scan stops as soon as a satisfying station is found instead of always simulating to the horizon. `bet_planning_logic` selects the planning strategy - see [Charging Behavior](#charging-behavior-rule-based-vs-reservation) below.

**Reservation negotiation** - [`reservation_model/bet_reservation_controller.py`](src/agents/bet_agent/reservation_model/bet_reservation_controller.py) wraps the selected planning strategy with a resumable, generator-based negotiation loop that can suspend mid-tick while waiting on a CPO's (batch-scheduling) response - see [Reservation Framework](#reservation-framework). The BET-side contract it implements is [`BETReservationBase`](src/agents/bet_agent/reservation_model/bet_reservation_base.py): `manage_reservation` (produce the stop list, booking as it sees fit), the station-protocol cancels, and the shared cancel helpers (`cancel_planned_reservation`, `cancel_pending_route_reservations`, `cancel_stop_reservation`), so a slot is released the same way whether the truck replans, gets stuck, arrives, or reparks. A truck with `bet_booking_logic: no_reservation` carries a `NoReservationController` rather than `None`: its `manage_reservation` is just the planner's solve, and it has nothing to cancel. Code that needs to know whether reservations *change the meaning of a plan* (duration buffers, reservation prices in the ranking, how an arrival at a booked plug is handled) tests `reservation_system.enabled`; code that merely needs the controller to act calls it unconditionally.

**Movement models** (selectable via `bet_vehicle_model`, each pairing a real-time driving function with a matching reachability simulator):
- `basic` → [`BETMovementBasicModel`](src/models/vehicle/bet_movement.py) - constant velocity per route segment, velocity-bucketed (urban/highway) consumption ([`PowerDemandConsumption`](src/models/vehicle/power_demand_model.py)), no force model
- `longitudinal` → [`BETMovementLongitudinalModel`](src/models/vehicle/bet_movement.py) - longitudinal force model ([`PowerDemandLongitudinal`](src/models/vehicle/power_demand_longitudinal.py)) at constant cruise speed per segment (drag, rolling resistance, grade, auxiliary consumers)
- `longitudinal_acc` → [`BETMovementAccelerationModel`](src/models/vehicle/bet_movement.py) - the longitudinal force model with acceleration phases between segment speeds, integrated at `vehicle_model_simulation_stepsize` and using the acceleration distribution `data_bet_acceleration_distribution`. Implemented and selectable, but **not validated** yet.

All three share the same handling of the two special cases: a segment flagged `no_road_driving` (ferry / sea crossing) advances on elapsed time with no energy consumed and no vehicle model involved, and the detour legs to and from a planned station are driven as their own legs (`drive_to_station`/`drive_from_station`), each billed for only the time actually remaining on that leg in the current tick, and each charged to the HOS clocks and the battery - the outbound and return legs being different roads with different lengths. A detour leg is known only by its distance and duration, so it is driven at constant speed on flat terrain with the selected vehicle model (`delta_soc_constant_speed`), the same call the planner uses to estimate the leg.

Vehicle and battery models are coupled by one quantity: the vehicle model ([`PowerDemandModelBase`](src/models/vehicle/power_demand_model.py)) turns the driving state into a power demand in W, and the battery model turns that power into a change of SOC (`battery_discharging`). Neither reads the other's parameters, so any `bet_vehicle_model` runs with any `battery_model`.

<p align="center">
  <img src="docs/figures/driving_segments.svg" width="80%" alt="Segment-based driving over three time steps: speed, elevation and SOC over the route segments, the split of each time step into sub-steps at the segment boundaries, and a planned stop reached via separate detour legs." />
</p>

*Segment-based driving.* Every route segment has a constant speed and gradient. A time step is split into sub-steps at the segment boundaries, in which distance, driving time and SOC change are accumulated. A step ends early at a planned stop, which is reached and left via separate detour legs, and the rest of the step is carried over to the following activity ([SVG](docs/figures/driving_segments.svg)).

Each route segment $i$ has a length $\Delta s_i$, a driving time $\Delta \tau_i$ and an elevation difference $\Delta h_i$ from preprocessing, which give the segment speed and the road gradient:

$$v_i = \frac{\Delta s_i}{\Delta \tau_i}, \qquad \alpha_i = \arctan\left(\frac{\Delta h_i}{\Delta s_i}\right)$$

A segment can be shorter than the distance driven in one time step $\Delta t$, so a truck may pass several segments within a step. In sub-step $k$ the truck drives on its current segment towards the target position $s_\mathrm{target}$, which is the end of the segment, the planned stop or the destination, whichever comes first:

$$\Delta t_k = \min\left(\Delta t - \sum_{j \lt k} \Delta t_j,\ \frac{s_\mathrm{target} - s}{v_i}\right), \qquad \Delta s_k = v_i \, \Delta t_k$$

Position, the driving time for the HOS clocks and the SOC are updated after every sub-step, so each segment contributes with its own speed and gradient, and events inside a step (segment change, arrival at the stop) are resolved at their exact time.

<h4>CPO Agent - [`src/agents/cpo_agent/cpo_agent.py`](src/agents/cpo_agent/cpo_agent.py)</h4>

Manages charging infrastructure per station:

- Fleet-wide settings (booking logic, energy management, reservation limits, prices, charger powers, waiting-time settings) are parsed and unit-converted **once** into a frozen [`CPOConfig`](src/agents/cpo_agent/cpo_config.py) that `main.py` builds and hands to every CPO; per-site values (position, grid connection power, parking spots, existing chargers) stay separate constructor arguments. The pluggable modules (facility models, reservation controllers, `parking_lot_logic`) read their own keys from the raw config, so adding one does not mean extending `CPOConfig`. The standalone `PARKING` agent has the same arrangement with [`ParkingConfig`](src/agents/parking_agent/parking_config.py).
- At `__init__` (i.e. fresh every simulation run, not baked in by preprocessing) the site layout - charge points and parking spots - is built by a pluggable facility model ([`src/agents/cpo_agent/facility_model/`](src/agents/cpo_agent/facility_model/)) selected from `cpo_facility_model`, see [CPO facility model](#configuration-reference). The default, [`FacilityModelPowerShare`](src/agents/cpo_agent/facility_model/facility_model_power_share.py) (`power_share`), works as follows: for any site not already `status == 'operating'`, derives its CCS/MCS/LPC charge-point counts from `site_power_max` (loaded from `cpo_list`) against `ccs_power_max`/`mcs_power_max`/`lpc_power_max`, `share_ccs_cp`/`share_mcs_cp`/`share_lpc_cp`, and `share_charger_oversupply_ccs/mcs/lpc`. All power budgets are scaled with `power_factor_ccs/mcs/lpc`. If `enable_fill_power_with_chargers` is on (as in the checked-in config; the code falls back to `False`), `size_chargers_fill_power` sizes each type by first fitting whole chargers within its own power-share budget, then pools every type's unspent fractional remainder (including a 0%-share type's whole budget) and spends it on additional whole chargers, highest-rated charger type first (MCS, CCS, LPC with the default powers) - so the site's grid connection power is used as fully as possible instead of leaving fractional shares idle. If `False`, each type's charger count is `ceil`'d independently from its own share budget instead, which can leave power idle or jointly overshoot the site limit. `'operating'` sites instead reuse the existing charger counts stored on the roster. Each charge point's reservability is then independently rolled from `share_hpc_with_reservability`/`share_lpc_with_reservability`, and the parking spots are sized from the roster count or the fallbacks (`override_n_parking_spots`, `n_parking_spots`, `n_parking_spots_operating_cpo`), scaled by `parking_expansion_factor` and reduced by the LPC chargers if `lpc_chargers_at_parking_spots` is on. `transform_cp_to_parking` (fleet-wide ICE check, see [Configuration Reference](#configuration-reference)) is applied at this same step, before any of the above counts are used to build charge-point objects, and applies to `'operating'` and newly-built sites alike - so an all-diesel run gets the same number of stop opportunities everywhere, not only at the planned sites.
- Distributes available site power (grid-constrained) across active charge points via `self.csms`, a pluggable power-distribution abstraction ([`src/agents/cpo_agent/csms/csms.py`](src/agents/cpo_agent/csms/csms.py)) selected in `CPO.__init__` from `cpo_energy_management`; the only wired implementation, [`CSMSSimple`](src/agents/cpo_agent/csms/csms_simple.py) (`csms_simple`), first serves the power guaranteed to trucks holding an active reservation and then water-fills the remainder across all occupied charge points weighted by `power_share_ccs/mcs/lpc` - see [Physics Models](#physics-models) for details
- Handles CCS, MCS, and LPC charger queues independently, plus its own co-located parking-spot queue
- Operates a `reservation_controller` (a [`CPOReservationController`](src/agents/cpo_agent/scheduling_model/cpo_reservation_base.py) subclass) for charging-reservation scheduling. Two are implemented: `reservation_basic_time` books a charge point for an interval and quotes back the power the truck asked for, `reservation_basic_power` quotes the site's real headroom over the window and has the CSMS honour it as a floor - see [Behavioral Intelligence Levels](#behavioral-intelligence-levels)
- Optionally also operates a `parking_reservation_controller` for its own parking spots (`parking_lot_booking_logic`). It is the same [`ParkingReservationController`](src/agents/parking_agent/scheduling_model/parking_reservation_controller.py) the standalone `PARKING` agent uses, and both agents run their parking spots through the shared functions in [`parking_lot_logic.py`](src/agents/parking_agent/parking_lot_logic.py). Charge-point and parking schedules share one slot-schedule base class ([`SlotSchedule`](src/agents/cpo_agent/scheduling_model/slot_schedule.py))
- Supports configurable reservation-misuse (`reservation_misuse_policy`) and reservation-assignment (`reservation_assignment_policy`) policies for overstaying/queued reserved BETs, see [Reservation Framework](#reservation-framework)
- Lets an unreserved truck onto a reservable charge point only if that charge point is free of bookings for the truck's whole planned stop (or for `reservation_duration_min` when no duration is known), and serves its ad-hoc queue with the tightest gap that covers each truck's stop
- Estimates ad-hoc waiting time (`waiting_time_approx`/`waiting_time_approx_parking`, exposed to planning BETs if `waiting_time_approximation` is on) by combining current queue occupancy with each charge point's/parking spot's next reservation-free window (`next_reservation_free_time`, defined once on the shared `SlotSchedule`), so a physically idle but soon-to-be-reserved CP or spot isn't estimated as instantly available. For the parking-lot estimate, `cpo_informed_stops` decides whether each resting/queued BET's actual planned stop duration is read (`True`) or `pausing_time_full` is assumed for all of them (`False`)

<h4>PARKING Agent - [`src/agents/parking_agent/parking_agent.py`](src/agents/parking_agent/parking_agent.py)</h4>

A lightweight, standalone agent representing a truck-parking facility with **no charging infrastructure** - e.g. a public rest area used purely to satisfy EU driving-time rest requirements. Instantiated from its own roster (`config['parking_list']`; the agent uses `agent_id`, `location` and `n_parking_spots`), gated by `config['enable_parkings']`. Each tick it:

- Assigns free spots to its ad-hoc queue (FCFS), or, if `parking_booking_logic: 'reservation_time'`, first honors its own reservation schedule via a [`ParkingReservationController`](src/agents/parking_agent/scheduling_model/parking_reservation_controller.py) before filling any remaining ad-hoc queue. An ad-hoc truck only gets a spot that is reservation-free for its whole planned stay
- Optionally approximates and exposes an expected waiting time to BETs planning a stop there

From a BET's perspective, `model.parking_by_id` (standalone `PARKING` agents) and `model.cpo_by_id` (CPO-hosted parking spots) are interchangeable lookup targets for parking logic - the same `_login_parking_lot`/`_login_parking_lot_queue`/`_login_parking_lot_reserved_queue` model helpers serve both. Note the config key naming is **not** parallel between the two: standalone parking lots use `parking_booking_logic`, while a CPO's own parking spots use `parking_lot_booking_logic`.

</details>

---

<details>
<summary><h3 id="charging-behavior-rule-based-vs-reservation">Charging Behavior: Rule-Based vs. Reservation</h3></summary>

The `bet_booking_logic` config key selects whether the BET's charging-stop plan is executed ad-hoc (walk-up) or pre-negotiated via a reservation. Independently, `bet_planning_logic` selects **how the plan itself is built**.

<h4>Charging-stop planning strategies - `bet_planning_logic`</h4>

Every wired strategy implements the same contract: `calc_charging_stops` returns an **ordered stop plan for the remaining tour** - stops in route order, each already carrying its break type, charger type, dwell duration, SOC target and both detour legs. `update_planned_charging_stop` executes the head and keeps the tail.

| Value | Class | Status | Approach |
|---|---|---|---|
| `farthest_reachable` | [`BETPlanningControllerFarthestReachable`](src/agents/bet_agent/planning_model/planning_strategies/bet_planning_farthest_reachable.py) | Baseline | Greedy skip-or-stop walk over the reachable stations - see below. |
| `heuristic` | [`BETPlanningControllerHeuristic`](src/agents/bet_agent/planning_model/planning_strategies/bet_planning_heuristic.py) | **Checked-in value** (`config/model_parameters.yaml`) | Weighted-cost heuristic over candidate stops, scored with the `w_*` weights (see [Heuristic planner weights](#experimental-planner-parameters)). |

<p align="center">
  <img src="docs/figures/planning_route.svg" width="80%" alt="Stop planning and driving along the predefined route: stop options along the route, the reachable range from SOC and driving time, the stop choice of the farthest reachable and the heuristic strategy, and the simulated and planned SOC along the route." />
</p>

*Stop planning and driving along the predefined route (schematic).* The route of a truck carries the charging sites and parking lots along it as stop options, each with its position and two detour legs. At the planning position, the SOC range and the driving time until the next break is due limit the reachable stop options. `farthest_reachable` skips a stop option as long as the next one is reachable; `heuristic` rates every feasible combination of stop option and break type (bars) and takes the cheapest one. Each plan holds the stops with their SOC targets and predicts the SOC up to the destination (dashed). The truck then drives the route in time steps (solid) and rechecks its plan every `charging_stop_replanning_frequency` ([SVG](docs/figures/planning_route.svg)).

<h5>Common notation and stop cost</h5>

All strategies plan over the reachable stations $i = 0, \dots, n$ in route order. The truck carries two HOS clocks, the driving time since the last break $c$ and since the last daily rest $d$, with the limits $C^\mathrm{max} = 4.5$ h and $D^\mathrm{max} = 9$ h. `farthest_reachable` prices a stop in money:

$$g = \pi \, \Delta b \, E_\mathrm{bat} + w \left( t_\mathrm{stop} + \delta^\mathrm{in} + \delta^\mathrm{out} + \hat t_\mathrm{wait} \right)$$

with the charging price $\pi$, the recharged SOC share $\Delta b$, the battery energy $E_\mathrm{bat}$, the driver's value of time $w$, the stop duration $t_\mathrm{stop}$, the two detour legs $\delta^\mathrm{in}$, $\delta^\mathrm{out}$ and the published waiting time $\hat t_\mathrm{wait}$. For a reserved stop, the reservation price replaces the waiting cost. The `heuristic` strategy uses its own dimensionless penalty cost instead.

<h5>Farthest reachable</h5>

[`calc_charging_stops`](src/agents/bet_agent/planning_model/planning_strategies/bet_planning_farthest_reachable.py) runs **one** reachability scan and then walks the stations in route order, deciding skip-or-stop at each. The rule is: skip station *i* for exactly as long as station *i+1* is still reachable without stopping - so the truck commits to the last station from which the next one is out of reach, and never drives past the last thing it can still get to. Charging stations get a second, SOC-based skip test (`_charger_reachable`): a skip is only granted if another charger is still reachable *above* `soc_recharging_threshold`, not merely above `soc_min`. Without that, a full battery is driven past every charger and the break lands wherever the HOS clock happens to run out - typically at a parking lot with no charger.

Driving on to station $j$, with the mainline driving time $\tau_j$ and the arrival SOC $b_j$, counts as reachable if

$$c + \tau_j + \delta_j^\mathrm{in} \le C^\mathrm{max} - m, \qquad d + \tau_j + \delta_j^\mathrm{in} \le D^\mathrm{max} - m, \qquad b_j \ge b_\mathrm{min}$$

with the HOS reserve $m$ (`time_threshold_hos_risk`). At the first station that is not skipped, the feasible way of stopping with the lowest cost $g$ is taken.

At a station that is not skipped, `set_stop_activity` enumerates the ways of stopping there - `full_rest` and `onroute_full_break`, each as charge-and-rest or (only where charging is not on offer) rest-only - and `_best_action_at` keeps the feasible ones. Feasible means three things at once: `feasibility_check` passes (HOS clocks inside their limits on arrival with `time_threshold_hos_risk` held back as a reserve, arrival SOC above `soc_min`, and above `soc_exit`/`soc_destination` at an exit or depot), the action still leaves the next station reachable (`_action_reaches_next`), and - for an action that charges nothing - a charging opportunity or a legal terminal is still reachable afterwards (`_action_leaves_charger_reachable`). The survivors are ranked by `single_stop_cost`, a plain money cost: energy bought at the station's price, plus the value of driver time (`labor_cost_driver_per_hour`) for the dwell, the round-trip detour and any estimated queueing. If nothing is feasible, the cheapest candidate still clearing `soc_min` is taken anyway - a disliked stop beats driving on with no plan.

Two deliberate asymmetries: the split breaks are **not** offered (an unpaired first split resets neither HOS clock and only pays off inside a search that can plan the second half), and resting at a station whose charger the truck could have used is not offered either (`single_stop_cost` has no SOC term, so a rest that buys no energy would always undercut the same break spent charging). Once the daily budget left on arrival drops below `time_threshold_overnight_break`, only `full_rest` is offered at all. ICE trucks never get the charging variant. Set `enable_extended_stops: True` so a stop may run past the regulatory break duration to reach its SOC target instead of leaving as soon as the break is over.

<h5>Heuristic</h5>

[`calc_charging_stops`](src/agents/bet_agent/planning_model/planning_strategies/bet_planning_heuristic.py) builds the plan one stop at a time: it ranks the candidates for the next stop, takes the cheapest one, advances the truck's state (position, SOC, HOS clocks, time) past that stop and asks again, until the destination or exit is reached. A candidate is a combination of a reachable station and a way of stopping there (`set_stop_activity`: break type including the split breaks, charger type, duration, SOC target). `feasibility_check` discards candidates that violate the SOC or HOS limits, and `compute_costs` rates the remaining ones as a sum of weighted penalty terms. Unlike `farthest_reachable`, it can therefore split the 45-minute break and trade a later stop against waiting time, detour or price.

For the next stop, the candidate set $\mathcal{A}$ holds every feasible combination of station and way of stopping, and the strategy takes

$$a^* = \arg\min_{a \in \mathcal{A}} J(a), \qquad J(a) = \sum_{m=1}^{12} w_m \, \phi_m(a)$$

with the weights $w_m$ and the penalty terms $\phi_m$ of the table below.

| Weight | Applies to | Penalty term |
|---|---|---|
| `w_detour_time` | every stop | $(t_\mathrm{detour} / t_\mathrm{detour,max})^2$ |
| `w_soc_deficit` | every stop | $\max(0,\ 1 - \mathrm{SOC}_\mathrm{after} / \mathrm{SOC}_\mathrm{goal})^2$ - too little recharged |
| `w_soc_risk` | every stop | $\max(0,\ 1 - \mathrm{SOC}_\mathrm{arrival} / \mathrm{SOC}_\mathrm{recharge})^2$ - arriving below `soc_recharging_threshold` |
| `w_soc_early` | charging stops | $\max(0,\ 1 - \mathrm{SOC}_\mathrm{recharge} / \mathrm{SOC}_\mathrm{arrival})^2$ - charging with a still full battery |
| `w_hos_early` | stops other than a daily rest | $\max(0,\ 1 - t_\mathrm{drive} / t_\mathrm{break,max})^2$ - break long before the 4.5 h limit |
| `w_rest_early` | daily rest | $\max(0,\ 1 - t_\mathrm{drive,day} / t_\mathrm{rest,max})^2$ - rest long before the 9 h limit |
| `w_rest_risk` | stops other than a daily rest | $(t_\mathrm{drive,day} / t_\mathrm{rest,max})^2$ - en-route stop although the daily rest is getting due |
| `w_stop_no_break` | stops without a break | constant, unless the first part of a split break is already done |
| `w_no_split` | stops that are not a split break | constant |
| `w_no_destination` | stops that are not the destination, depot or exit | constant |
| `w_queue_time` | charging and rest-only stops | $r^2 / (1 + r^2)$ with $r$ = estimated waiting time / accepted waiting time |
| `w_charging_price` | charging stops | $r^2 / (1 + r^2)$ with $r$ = charging price / accepted price |

$t_\mathrm{drive}$ and $t_\mathrm{drive,day}$ are the driving time since the last break and the daily driving time on arrival at the station. With a reservation controller, the waiting-time term drops out for reserved stops and the reservation price enters the price term (`ReservationPricing`). The weights are set in the configuration, see [Heuristic planner weights](#experimental-planner-parameters).

<h5>Virtual corridor beyond the border</h5>

Cross-border tours are cut at the simulation-area boundary. Without further measures the exit node is the planner's terminal: a truck only has to arrive there above `soc_exit` with legal driving clocks, and the rest or charge it would have needed shortly after leaving never exists, so border stations see mostly short top-ups and are utilized far less than inland ones. [`src/utils/virtual_corridor.py`](src/utils/virtual_corridor.py) replaces that hard cut: uncapacitated virtual stations are assumed abroad at a fixed spacing (`virtual_corridor_spacing_km`, the first one a full spacing beyond the border), and the tour is planned up to the foreign destination or to a driving-time cut (`virtual_corridor_max_driving_time_h`), whichever comes first. Only the *plan* changes - a virtual stop is never executed, the truck still leaves the simulation at the border. On corridor tours `soc_exit` is not applied; what the truck holds at the border is whatever gets it to its next stop abroad.

`virtual_corridor_after_exit` switches the corridor on for leaving tours. `virtual_corridor_before_entry` plans the last pre-entry driving day of an entering truck over the same corridor (one planner solve at agent creation) and takes the state at the border from it, instead of the modulo-cycle model (`calc_pre_route_stats`), which stays the fallback. Price and expected wait at a virtual station come from `virtual_corridor_charging_price` and `virtual_corridor_waiting_time`. Both `farthest_reachable` and `heuristic` plan over the corridor.

<h4>Rule-Based Charging (no reservation) - `bet_booking_logic: no_reservation`</h4>

Arrival at a CPO is first-come-first-served, and what happens on arrival depends on which behavior-FSM variant the planning strategy attached (see [Simulation Architecture](#simulation-architecture)):

- **`farthest_reachable` / `BehaviorModelChooseOnArrival`:** a free charge point of the (preference-ordered) target type is used immediately. Otherwise the BET estimates the queue wait per charger type via `cpo_agent.waiting_time_approx` (if enabled) or a blocking-time approximation, and logs into or queues for the cheapest type whose wait and price are within `waiting_duration_max`/`charge_price_accept`; if none qualifies it continues driving (`continue_no_cp_available`, which re-plans if `allow_charging_stop_replanning` is on).
- **`heuristic` / `BehaviorModelPlannedCharger`:** the charger type the plan chose is used, or queued for. The plan already priced this station's wait and price for that charger when it selected the stop, so re-deciding here would only second-guess it - and would leave the energy actually delivered inconsistent with the dwell and SOC target the rest of the plan was built on.

With `enable_replanning_during_queueing: True`, a BET that has been queueing longer than `waiting_duration_max` gets one replanning attempt: it re-solves its plan and either queues on or drives to a better station. With `False` (the checked-in value) it queues until served. After charging to its stop's SOC goal, the BET rests until `pausing_goal` is fulfilled. If `allow_reparking_after_charging` is enabled, the charger type it used is allowed in `reparking_allowed_charger_types`, and more than `remaining_rest_time_threshold_reparking` of rest remains, it vacates the charge point for a parking spot at the same site that is free for the remaining rest (releasing the unused remainder of a reservation, if it holds one).

<h4 id="reservation-framework">Reservation Framework - <code>bet_booking_logic: reservation_simple</code></h4>

→ [`BETReservationController`](src/agents/bet_agent/reservation_model/bet_reservation_controller.py) (BET side) / [`ReservationControllerBasicTime`](src/agents/cpo_agent/scheduling_model/cpo_reservation_controller_time.py) or [`ReservationControllerBasicPower`](src/agents/cpo_agent/scheduling_model/cpo_reservation_controller_power.py) &amp; [`ParkingReservationController`](src/agents/parking_agent/scheduling_model/parking_reservation_controller.py) (station side)

The reservation negotiation is implemented as a **resumable Python generator** (`_manage_reservation_impl`), because a batch-scheduling CPO may not answer within the same tick. `manage_reservation` either resumes a pending generator (once the open quote round can be closed) or starts a fresh one:

1. Solve a stop plan for the remaining tour (`calc_charging_stops`). Any stops left over from an abandoned earlier attempt are released first (`cancel_pending_route_reservations`), so no CPO is left holding a slot nobody will use.
2. Walk the plan's stops in route order. A parking-only stop (`public_parking`, or a CPO stop with `stop_type == rest_only`) is negotiated via the **parking** reservation protocol (only if `bet_parking_lot_reservation: true` - otherwise the stop is recorded and driven to ad-hoc). A depot/exit row is simply recorded and ends planning.
3. For a charging stop, **quote up to `reservation_max_alternative_stops + 1` stations**, not just the planned one. Each additional candidate is a *full re-solve* with the previous candidates' stations excluded (`excluded_station_ids`), so it is a genuinely different tour - different stops, chargers and SOC targets - not the same tour with one station swapped. Each quote is a `ReservationRequestMessage` listing every acceptable charger type with its estimated duration/energy/power (from `charging_time_from_power_curve`, a step-by-step CC-CV simulation). Quoting is non-binding: the CPO only computes free windows, `make_reservation` is what books. The budget counts plans **tried**, not quotes that came back with an offer, so `k` means exactly `k+1` plan solves per charging stop and `0` means "execute the plan as costed". All candidate stations of a stop are asked **in the same tick** (`_quote_candidates`).
4. A CPO that answers immediately contributes its quote right away. A CPO that responds `confirmed=False` (i.e. it needs time to batch-process) pushes its real answer into the BET's `reservation_inbox` later. All such CPOs are waited for together: the generator **suspends** (`yield`) once per stop, not once per candidate, and the truck drives on without a plan meanwhile. The round closes as soon as every pending CPO has answered or `reservation_yield_timer` minutes have passed. CPOs still silent then count as "no offer" and whatever did arrive is ranked; only if none of them answered is planning restarted from scratch, with those CPOs excluded from the immediate retry. Answers that arrive after the round closed are declined.
5. Every offer from every quoted station - all offered windows of all quoted stations, pooled - is priced as the stop exactly as offered: its energy cost, reservation price, and the driver's value of time for the dwell, the start delay and the round-trip detour (`_best_offer`). Mainline driving needs no term because the route is fixed, so the totals are directly comparable across stations.
6. The cheapest offer is confirmed (`ReservationConfirmationMessage`) and every other held quote is declined.
7. If the confirmed start time differs from the requested ETA, `agent.start_time` is shifted within `start_time_flexibility` bounds.
8. In `full_tour_planning` mode (config `charge_stop_planning_tour`) the loop advances past the confirmed stop - route position, SOC, HOS clocks and departure time (`_advance_past_stop`) - and keeps planning the rest of the tour in the same pass, re-solving from that post-stop state. The station just booked is excluded from that re-solve, or it would be re-offered at zero distance and zero detour and the loop would propose it for ever. In `next_tour_stop` mode it returns after securing the next stop. Two guards bound the loop: it stops if a pass fails to move the truck along the route, and after at most `max_tour_stops` passes - in both cases keeping what has already been booked.
9. On arrival, the BET enters the CPO's *reserved* queue and bypasses the ad-hoc queue (`register_reserved_cp`). If it arrives after its window has closed, it falls back to the ad-hoc queue instead.

A failed negotiation for one stop never removes that stop from the tour: if nothing was offered, nothing was acceptable, or the confirmation is refused because the slots were taken between quote and confirmation, the stop is kept *unreserved* (`_book_unreserved`) and the truck queues on arrival. If the negotiation produces no stop list at all, `PlanSupervisor._plan_charging_stop` falls back to a plain `calc_charging_stops` with `ReservationPricing.none`, so the truck still drives to a reachable station and queues there, rather than driving on until its SOC is gone. Whenever a plan with confirmed reservations is discarded (a replan, an abandoned generator, arrival at the destination with stops still queued), `cancel_pending_route_reservations` releases those slots - there is no CPO-side no-show sweep that would do it later.

**Offer protocol:** the BET names one duration per charger type and the station answers only with windows of exactly that length. A charge point whose gap is a few minutes short of the request contributes nothing. Parking spots are reserved the same way.

**CPO scheduling - [`ReservationControllerBasicTime`](src/agents/cpo_agent/scheduling_model/cpo_reservation_controller_time.py):** each charge point has a `reservation_schedule` - a structured NumPy array of time slots (width `time_split_reservation_schedule` minutes), each holding `reserved` (0/1), `vehicle_id`, `power`, `energy`. On a request, [`check_availability`](src/agents/cpo_agent/scheduling_model/cpo_reservation_controller_time.py) discretizes the required duration into slot counts and runs a vectorized cumulative-sum sliding-window scan (`find_free_blocks`, on the shared [`SlotSchedule`](src/agents/cpo_agent/scheduling_model/slot_schedule.py)) per candidate charge point, within the requested `start_time_flexibility` window (both after and before the ETA if negative flexibility is allowed), masking charger types the site does not allow for that break type (`allow_hpc_overnight_chargers_cpo`, `allow_lpc_onroute_charger_cpo`). Up to `max_free_blocks_to_check_per_cp` candidates per CP are collected, priced (`calculate_alternative_price`, static config-driven pricing only), ranked by `(end_time, |start_time − ETA|, price)`, and up to `max_reservable_candidates` per charger type are returned.

**Power-guaranteeing reservations - [`ReservationControllerBasicPower`](src/agents/cpo_agent/scheduling_model/cpo_reservation_controller_power.py) (`cpo_booking_logic: reservation_basic_power`):** same scheduling, different promise. `ReservationControllerBasicTime` quotes back the truck's own nameplate power, which on an oversubscribed site is unreachable (114 of the 420 stations in the current infrastructure have more installed nameplate than site power; a 4×400 kW CCS station behind a 315 kW grid connection gives two simultaneous trucks ~147 kW each). A truck sizing its stop against 400 kW then books a window far too short for the charge it needs and leaves at the SOC the window really delivered. This controller overrides `offer_power` to quote the site's own headroom over the window instead (`available_power`), withdrawing a window entirely when the charge point is free but the site's power is already promised elsewhere. Capacity is booked against each reservation's expected **average** draw, not its peak, so simultaneous peaks can still oversubscribe the site - which the CSMS resolves by scaling guarantees down proportionally. The promise is enforced in operation by [`CSMSSimple`](src/agents/cpo_agent/csms/csms_simple.py), which serves reserved trucks' guaranteed power first and water-fills only the surplus (see [Physics Models](#physics-models)); the guarantee is a floor, not a cap, so reserving is never slower than not reserving.

**Cost-aware reservation (`bet_booking_logic: reservation_cost_aware`):** `BETReservationController` takes an instance flag `cost_aware_reservation` (`False` - always reserve - for `reservation_simple`); `BETReservationControllerCostAware` is the same controller with the flag set. When set, the planner prices each charging-stop candidate twice - once as if unreserved (queueing cost, no reservation price) and once as if reserved (reservation price, no queueing cost) - and keeps the cheaper, recording the decision on `StopAction.reservation_requested`. `_manage_reservation_impl` then skips the CPO handshake entirely for stops where the unreserved branch won. Only the `heuristic` planner makes this per-stop decision; with `farthest_reachable` the option behaves like `reservation_simple`. Independent of this flag, a queueing cost is only charged where queueing can actually still happen: it is dropped for charger stops whenever a reservation system is active, and for parking-only stops only when `bet_parking_lot_reservation` is also enabled.

**CPO misuse handling** (`reservation_misuse_policy`): `no_action` (never evict), `remove_immediately` (evict as soon as an overstaying mismatch is detected), `remove_on_time` (evict once `cpo_time_delay_reserved_bet_removal` grace period has elapsed). The parking-side equivalent (`reset_spot_reservation`, both on `CPO` and `PARKING`) is a **no-op by design**: a resting truck cannot be moved on without breaking its HOS rest. Conflicts are prevented instead - an ad-hoc truck only gets a spot that is reservation-free for its whole planned stay.

**Assignment of arriving reserved BETs to a specific charge point** (`reservation_assignment_policy`): `stick_to_schedule` (assign exactly the vehicle the slot was booked for) or `longest_waiting` (assign whichever reserved BET has been queued longest for that charge point, regardless of whose slot it technically is).

<h4>Reservation message protocol - [`src/models/charge_stop_planning/model_reservation_methods.py`](src/models/charge_stop_planning/model_reservation_methods.py)</h4>

Charging-side DTOs (plain dataclasses, bound onto the model instance so agent code can reference e.g. `model.reservationrequestmessage`):

```
BET → ReservationRequestMessage
       sender, recipient
       type_of_stop, break_type
       battery_energy, time_start, soc_start
       charger_type[]            - acceptable types in preference order
       duration_min[]            - required slot length per charger type [s]
       energy_reserved[]         - energy to charge per charger type [kWh]
       power_avg[], power_max[]  - expected charging power per type [kW]
       start_time_flexibility[]  - [negative, positive] window per type [s]
       additional_info[]         - [max_reservable_candidates, max_free_blocks_to_check_per_cp]

CPO → ReservationResponseMessage
       sender, recipient, type_of_stop
       confirmed: bool           - False if the CPO needs more time (batch scheduling)
       alternatives[]            - up to max_reservable_candidates per charger type:
                                   [cp_id, charger_type, start_time, duration, available_window,
                                    energy, power_avg, power_max, price_kwh, reservation_price]

BET → ReservationConfirmationMessage
       confirmed, cp_id, charger_type, start_time, soc_start, duration, energy_reserved, power_avg, power_max
   (or ReservationRejectionMessage: confirmed, reason)

(later, optional)
BET → ReservationCancellationMessage
       cp_id, charger_type, start_time, duration
```

`ReservationDirectMessage`, `BETConfirmationMessage` and `BETDeclineMessage` are defined in the same file for direct (non-round-trip) reservations and BET-side accept/decline signaling, but are not bound to the model or used yet.

A parallel, simpler parking-side family (no charger type, no power/energy, no price - parking is unpriced in this model) mirrors the same round trip: `ParkingReservationRequestMessage` (`time_start`, `duration_min`, `start_time_flexibility`, `max_candidates`) → `ParkingReservationResponseMessage` (`confirmed`, `alternatives[]` of `[spot_id, start_time, duration, available_window]`) → `ParkingReservationConfirmationMessage`/`ParkingReservationCancellationMessage`.

</details>

---

<details>
<summary><h3 id="physics-models">Physics Models</h3></summary>

<h4>Vehicle longitudinal model - [`src/models/vehicle/power_demand_longitudinal.py`](src/models/vehicle/power_demand_longitudinal.py)</h4>

Computes total tractive force from aerodynamic drag (`c_w`, frontal area), rolling resistance (`c_rr`, grade-adjusted) and road-grade/gravity, then derives power demand (`force × velocity / efficiency_drivetrain` plus the auxiliary consumers `power_aux_consumers`) and hands it to the battery model for a power-limited discharge; if the battery cannot deliver the requested power, the traction power is reduced accordingly. Includes regenerative braking: a negative tractive force (downhill) feeds power back to the battery, scaled down near a full battery and near-zero speed. Parametrized per vehicle profile from [`config/vehicle/`](config/vehicle/) and the global constants `g_force`/`rho_air` (top of `config/model_parameters.yaml`).

<h4>Battery model - [`src/models/battery/battery_model.py`](src/models/battery/battery_model.py)</h4>

Three selectable implementations (`config['battery_model']`). All of them convert a power into a battery current $I$ (positive for discharging) and count the SOC change per sub-step $\Delta t_k$ with the battery capacity $Q$:

$$\Delta \mathrm{SOC} = -\frac{I \, \Delta t_k}{Q}$$

**Discharging.** The vehicle model returns the power $P_\mathrm{req}$ the battery has to deliver. `battery_model_nominal_voltage` divides it by the nominal pack voltage $U_\mathrm{nom}$; the two voltage-based models solve the OCV/internal-resistance quadratic with the open-circuit voltage $OCV$ and the internal resistance $R$ of the pack, both depending on the SOC:

$$I = \frac{P_\mathrm{req}}{U_\mathrm{nom}} \qquad \text{or} \qquad I = \frac{OCV - \sqrt{OCV^2 - 4 P_\mathrm{req} R}}{2R}$$

Where the discriminant would go negative (requested power exceeds what the cell can deliver), the model clamps to the max deliverable power:

$$P_{max} = \frac{OCV^2}{4R}$$

**Charging.** The CPO assigns a power $P_\mathrm{cp}$ to the charge point in every time step, of which $P_\mathrm{ch} = \eta_\mathrm{ch} P_\mathrm{cp}$ reaches the battery. The charging current $I_\mathrm{ch} = -I$ is limited by the vehicle and by the station. The vehicle limit is the C-rate hull curve over the SOC, capped by the maximum charging power of the vehicle for the charger type $P_\mathrm{veh}$ and the battery energy $E_\mathrm{bat}$:

$$I_\mathrm{C} = Q \, \min\left(\frac{P_\mathrm{veh}}{E_\mathrm{bat}},\ c_\mathrm{max}(\mathrm{SOC})\right)$$

The station limit of the voltage-based models follows from $P_\mathrm{ch}$ and is capped by the maximum pack voltage $U_\mathrm{max}$, which reduces the power towards a full battery:

$$I_\mathrm{U} = \min\left(\frac{-OCV + \sqrt{OCV^2 + 4 P_\mathrm{ch} R}}{2R},\ \frac{U_\mathrm{max} - OCV}{R}\right)$$

The three models combine these limits differently:

| Model | Charging current |
|---|---|
| `battery_model_nominal_voltage` | $I_\mathrm{ch} = \min(I_\mathrm{C},\ P_\mathrm{ch} / U_\mathrm{nom})$ |
| `battery_model_c_rate` | $I_\mathrm{ch} = \min(I_\mathrm{C},\ I_\mathrm{U})$ |
| `battery_model_ocv` | $I_\mathrm{ch} = I_\mathrm{U}$, with $P_\mathrm{cp}$ limited to $P_\mathrm{veh}$ |

Charging stops exactly at the SOC target of the stop. The planning strategies use the same models to predict the SOC along the route and the charging duration (`charging_time_from_power_curve`), so planned and simulated values are consistent.

| Value | Class | Physics |
|---|---|---|
| `battery_model_nominal_voltage` | `BatteryModelNominalVoltage` | **Checked-in value.** Flat nominal-voltage model (no OCV/R). Charging capped only by the C-rate hull curve and station power; discharging divides the requested power by the nominal pack voltage. |
| `battery_model_c_rate` | `BatteryModelCRate` | Full OCV/R quadratic solve for both charging and discharging, still additionally capped by the C-rate hull curve on charge. |
| `battery_model_ocv` | `BatteryModelOCV` | Full OCV/R solve without the C-rate hull: the charging power is capped by the vehicle's own per-charger-type max power and the station power, and the current by the pack voltage ceiling. |

SOC is tracked via straightforward Coulomb counting, substepped at `battery_model_substeps` per tick with early-exit once the target SOC is reached. State-of-health (`soh_initial`) is tracked as a static field but not yet dynamically degraded within a run. Cell-level OCV/resistance curves are loaded from CSV files referenced in [`config/battery/`](config/battery/) and rescaled to pack level (`n_cell_serial`/`n_cell_parallel`/`n_battery_packs`) once at model startup. Note the discharge OCV curve currently reuses the charge OCV curve as a placeholder (no separate discharge-OCV measurement is applied).

<h4>Site power management - [`src/agents/cpo_agent/csms/`](src/agents/cpo_agent/csms/)</h4>

`CPO.__init__` picks a pluggable power-distribution strategy for `self.csms` based on `cpo_energy_management`, and each CPO step calls `self.csms.allocate()`. Only `csms_simple` is wired, to [`CSMSSimple`](src/agents/cpo_agent/csms/csms_simple.py). It enforces the grid connection limit (`site_power_max`, expanded by `CIS_expansion_factor`, net of `current_eigenconsumtion` base load) in **two passes**:

1. Every truck holding a reservation that is active right now gets its guaranteed power first (only under a controller that promises power - `guarantees_power`, i.e. `reservation_basic_power`; under the time-based controller the schedule's power column is the echoed request, not a promise, so there is nothing to honour). Without this pass the allocation is blind to reservations and a truck that booked a window sized for 400 kW can find itself on 147 kW because two ad-hoc trucks arrived, leaving far short of the SOC its plan depends on.
2. Whatever is left is water-filled across *all* occupied charge points, weighted by `power_share_ccs/mcs/lpc` and capped by each charge point's own rating - leftover power that a capped/saturated charger type cannot absorb is progressively redistributed to the remaining types. The guarantee is a floor on top of this, not a cap, so a reserved truck alone at a large site still charges at nameplate.

With no reservations in play the floors are all zero and this reduces exactly to a plain weighted water-fill. `csms_simple` is the only strategy; any other `cpo_energy_management` value is rejected at startup unless a module of that name exists (see [Adding your own module](#adding-your-own-module)).

</details>

---

<details>
<summary><h3>Outputs</h3></summary>

All outputs are written to `output/` as zstd-compressed parquet files:

| File | Content |
|---|---|
| `bet_state_log_*.parquet` | Per BET, per timestep: activity, SOC, route state, velocity, charging power, HOS clocks, break/planned-stop state, and the planning diagnostics `plan_n_stops`/`plan_next_station`/`plan_next_break`/`plan_next_time`, … |
| `cpo_state_log_*.parquet` | Per CPO, per timestep: charge-point states, queue counts, parking-spot state, site power, … |
| `parking_state_log_*.parquet` | Per standalone parking agent, per timestep: spot occupancy, queue length, … |
| `bet_property_log.parquet` | Static BET properties: vehicle type, battery capacity, route distance, … |
| `cpo_property_log.parquet` | Static CPO properties: location, site power, charger counts, pricing, … |
| `parking_property_log.parquet` | Static parking-agent properties: location, spot count |
| `model_log.parquet` | Global aggregates: cumulative arrivals, stuck counts, activity distribution (`bet_activity`, restricted to the log-day cohort), … |
| `day_activity_log.parquet` | Only if `enable_day_activity_logging`: model-level `bet_activity_all` activity distribution across *every* currently live BET agent (not just the log-day cohort), collected only during the log day's own 24h window |

Files are auto-incremented (`_1`, `_2`, …) on repeated runs so previous output is never overwritten. In multi-day simulations, BET/CPO/PARKING state and BET property logging don't begin until the `log_day_index` cohort's own 24h window starts. BET rows are restricted to that cohort at *collection* time (`CohortFilteredDataCollector`), not just at flush, so stragglers from other days are never held in memory only to be discarded again.

List-valued columns (`route_state`, `break_stats`, `planned_charging_stop`, `charge_points`, queues, …) are serialized through `serialize_memo`, which reuses the agent's previous string object when the value has not changed since the last collect - state-log values are 75-100 % unchanged between consecutive steps, and returning the same object instead of a fresh `json.dumps` result is what keeps a day-long run's retained strings in the MB rather than the GB range. `bet_state_log_columns` (optional, in the config) restricts the BET state log to a named subset of columns, skipping the collection and serialization of the rest entirely.

Beyond the parquet files, `run_model` prints a console-only end-of-run summary: stuck/arrived counts broken down by cause (SOC, continuous driving time, daily driving time) with the average distance travelled before getting stuck.

</details>

---

<details>
<summary><h3>Input File Reference</h3></summary>

<h4>CPO (+ Parking) Preprocessing - <a href="preprocessing/model_initialization_cpo.py"><code>preprocessing/model_initialization_cpo.py</code></a></h4>

| File | Format | Config key | Notes |
|---|---|---|---|
| Charging infrastructure | CSV | `data_charging_infrastructure` | Columns incl. `lon`, `lat`, `station_id`, `status`, `netzanschlussleistung_2035_kva`, `ccs_min_400`, `mcs_min_1000`, `ccs_min_150` |
| Parking lots | DATEX II XML | `data_parking_lots` | Matched to CPO sites by id where possible. Unmatched lots become standalone `parking_list` rows |
| State borders | GeoJSON | `state_borders` | `ISO3166-2` |

**Outputs**: `cpo_list` (parquet), and - if `enable_parkings: true` - `parking_list` (parquet).

<h4>BET Traffic Preprocessing - <a href="preprocessing/model_initialization_bet_traffic.py"><code>preprocessing/model_initialization_bet_traffic.py</code></a></h4>

Produces the filtered truck-flow CSV consumed by the BET initialization step. Must run before BET initialization.

| File | Format | Config key | Required columns |
|---|---|---|---|
| Raw HDV traffic matrix | CSV | `truck_traffic_simarea_input_file` | configurable via `traffic_flow_origin_region_col`/`..._destination_region_col`/`..._num_tours_total_col`/`..._num_tours_loaded_col`/`..._num_tours_unloaded_col` |
| NUTS3 regions | GeoJSON | `nuts_regions` | `LEVL_CODE` |
| State borders | GeoJSON | `state_borders` | `ISO3166-2` |
| Road grid cache | Pickle | `road_grid_cache` (cell size `road_grid_size_m`) | Built on the first run if missing, used to sample routable origin/destination coordinates in each NUTS3 region |

**Output** (`truck_traffic_simarea_output_file`): CSV with one row per OD pair that crosses the simulation area, enriched with `passes_simarea`, origin/destination coordinates, `distance_before_area_entry`, `distance_after_area_exit`, `route_length_in_area`.

<h4>BET Preprocessing - <a href="preprocessing/model_initialization_bet.py"><code>preprocessing/model_initialization_bet.py</code></a></h4>

Requires the CPO parquet produced by CPO preprocessing (`cpo_list`) and the traffic CSV produced by BET traffic preprocessing. Both must run first.

| File | Format | Config key | Notes |
|---|---|---|---|
| CPO roster | Parquet | `cpo_list` | |
| Parking-lot roster | Parquet | `parking_list` | Only if `enable_parkings: true` |
| Truck traffic / tour data | CSV | `data_bet_population_initialization` | Output of the traffic preprocessing step |
| Departure time distribution | CSV | `data_bet_start_time_distribution` | |
| Payload distribution | CSV | `data_bet_payload_distribution` | |
| Average velocity distribution | CSV | `data_bet_velocity_avg_distribution` | |
| Acceleration distribution | CSV | `data_bet_acceleration_distribution` | |
| Charging infrastructure | CSV | `data_charging_infrastructure` | |
| State borders / NUTS3 regions | GeoJSON | `state_borders` / `nuts_regions` | |

**Outputs**: `bet_list` (parquet), one row per agent with the columns `agent_id`, `start_time`, `origin_location`, `destination_location`, `distance_before_entry`, `distance_after_exit`, `route_segments`, `distance_to_destination`, `velocity_avg`, `payload`. It is reused as-is for every additional day in multi-day runs, with start times reshuffled per day at simulation time rather than via a separate preprocessed file. It does *not* include a vehicle profile, start SOC, driving time already accrued, or a battery-capacity-capped payload - those are all computed at simulation init (see below). `distance_before_entry`/`distance_after_exit` here can differ from the `distance_before_area_entry`/`distance_after_area_exit` produced by the traffic preprocessing step above: when a route's mid-route excursion triggers truncation (`max_intermediate_area_excursion_km`), the trimmed-off stretch is added on top of those upstream values instead of discarded. `distance_to_destination` is derived from the selected alternative's own segment list, so it always equals `route_segments[-1][5]`.

`route_segments` is the routed tour with its stations already mapped onto it. Each segment is `[seg_idx, edge_id, cum_time_in, cum_time_out, cum_dist_in, cum_dist_out, elevation_in, elevation_out, no_road_driving, stations]`, and each entry of the trailing `stations` list is `[id, lat, lon, dist_along_route, time_along_route_s, fraction_on_segment, detour_time, detour_distance, type, detour_time_back, detour_distance_back]` - i.e. the outbound leg at 6/7 and the return leg at 9/10, kept separate because exit and re-entry ramps are different roads. Charging stations and parking lots are mapped in two passes onto the same segments, and each segment's station list is left **sorted by `dist_along_route`** across both: the planners read consecutive entries as consecutive stops along the route, so an unmerged list would make a leg's time and SOC deltas negative wherever a parking lot sits just behind a charging station.

<h4>Simulation - <a href="src/main.py"><code>src/main.py</code></a></h4>

Agents receive all data through the orchestrator and do not read files directly. `src/main.py` loads the following roster files at startup:

| File | Format | Config key |
|---|---|---|
| CPO roster | Parquet | `cpo_list` |
| Parking-lot roster (only if `enable_parkings`) | Parquet | `parking_list` |
| BET roster (all days) | Parquet | `bet_list` - reloaded and re-sampled/shifted for each additional day in multi-day runs, no separate next-day file needed |

Vehicle YAML profiles (`truck_profiles_path`) and battery YAML profiles (`battery_profiles_path`) are also loaded at startup, keyed by the profile names in the `vehicle_profile_shares` config that have a **nonzero share** (e.g. `{man_etgx: 1.0, man_tgx: 0.0}` loads only `man_etgx`) - not by anything in `bet_list`, which no longer carries a `vehicle_profile` column. Each tour's vehicle profile is assigned once per `agent_id` (seeded via `vehicle_profile_assignment_seed`) the first time `bet_list` is loaded, and reapplied identically on every multi-day reload, so a given agent always drives the same truck across the days it appears in. Because vehicle/battery YAMLs are read fresh for the *simulation* run (and can differ from whatever was active when `bet_list` was preprocessed - e.g. a batch sweep overriding `battery_energy_netto`), `initialize_bet_agents` computes every vehicle-profile-dependent quantity itself rather than trusting anything baked into `bet_list` at preprocessing time: it recomputes each agent's start SOC, driving time already accrued before simulation-area entry, and the resulting start-time offset ([`src/utils/pre_route_stats.py::calc_pre_route_stats`](src/utils/pre_route_stats.py)). It also caps the preprocessed (uncapped) `payload` against the truck's live `payload_max` (max gross weight minus empty mass minus the battery pack's own mass), and derives `consumption_parametrization` (urban/highway kWh) from the assigned profile's consumption coefficients and the capped payload.

Each vehicle profile carries its own `powertrain_type` field (`'electric'` or `'ice'`, e.g. `man_tgx` is the diesel counterpart of `man_etgx`) - there is no separate global diesel-baseline switch, so `vehicle_profile_shares` can mix real electric and diesel trucks in one run, each agent's powertrain following whichever profile it was assigned. `BET.__init__` derives `self.powertrain_type` from the assigned `vehicle_class`. ICE agents start at `soc = 1.0` and never charge, and their `consumption_parametrization` is forced to `[0.0, 0.0]` whenever a non-null override is configured (an unconfigured/`null` override still derives consumption from the profile's own coefficients either way, which are themselves zeroed for ICE profiles). `transform_cp_to_parking` on the CPO side checks this per-profile field across the whole active fleet (`self.model.vehicle_profile_shares`), not a single flag - see [Configuration Reference](#configuration-reference).

`calc_pre_route_stats` computes each agent's pre-entry state in two fully independent halves rather than one joint break-vs-charging-limited calculation: **timing** (`td_before`/`td_total`/`time_global`) is purely HOS-regulation-based - distance/velocity split by `driving_time_max_without_break` (reduced by `hos_margin_pre_route`) and `driving_time_max_day` (reduced by `hos_margin_pre_route_overnight`), with an overnight rest inserted where needed (also at the area border, if less than `time_threshold_overnight_break` of the daily driving time is left) - and never touches battery, consumption, or powertrain, so it's identical for every vehicle profile and battery capacity. Full days are stripped from the pre-entry distance using the unmargined day length, since only the final partial day before simulation entry needs the overnight-margin slack reserved. Every earlier day is driven and rested normally. The break-cycle margin, by contrast, is applied to every break cycle within that final day. **SOC** is a separate, pure distance/battery modulo-cycle calculation against `soc_min_pre_route`: the true trip origin starts from `soc_goal_charging_overnight` if `destination_charging_enabled` is on (or `soc_initial` otherwise), any day reached after a stripped full day always starts from `soc_goal_charging_overnight` regardless of that setting (its overnight rest happened somewhere along the route, not at the depot), every subsequent on-route recharge cycle tops up to `soc_goal_charging`, and `np.mod` handles the cycle-length wraparound - including for ICE agents, whose zeroed consumption divides out to an infinite cycle length (`np.mod(x, inf) == x`), vectorized with no ICE-specific branching, landing them at `soc = 1.0` regardless of distance. This decoupling replaced an earlier model where ICE agents needed to borrow an `electric_reference_profile`'s battery/consumption values just to keep their pre-entry timing (and thus `start_time`) aligned with their electric counterpart - since timing no longer depends on battery/consumption at all, that reference mechanism is gone.

</details>

---

<details>
<summary><h3 id="configuration-reference">Configuration Reference</h3></summary>

All parameters live in [`config/model_parameters.yaml`](config/model_parameters.yaml) (216 top-level keys). Defaults below are the values currently checked in there.

<h4>Simulation control</h4>

| Parameter | Default | Description |
|---|---|---|
| `dt` | `30` | Timestep in seconds. Must divide 60 evenly. |
| `simulate_number_of_days` | `3` | Number of 24h BET cohorts to simulate in sequence (multi-day mode spawns a new cohort from the same `bet_list` roster, start times shifted, at each 24h boundary). `1` disables multi-day mode. |
| `log_day_index` | `2` | 1-based index of the simulated day whose BET cohort gets its state/property log written. CPO/PARKING logging and the run itself both start counting from this day's beginning. Only used if `simulate_number_of_days > 1` (otherwise forced to `1`). |
| `enable_day_activity_logging` | `True` | Collect the coarser, all-agent `day_activity_log` (`bet_activity_all`) for just the log day's 24h window - see [Multi-day simulation & logging](#simulation-architecture). |
| `working_days` | `252` | Number of working days per year, used by the BET preprocessing to convert annual OD flows into daily tours. |
| `data_storing_frequency` | `3500000` | Flush BET/CPO/PARKING state logs to disk once (steps since the last flush × currently active logged agents) reaches N, i.e. roughly the number of rows per log file. Flushes get rarer as trucks leave the simulation. Tune to stay within RAM budget. |
| `storing_frequency_model` | `1000` | Flush the model-level logs (`model_log`, `day_activity_log`) to disk every N steps, independent of `data_storing_frequency`. |
| `battery_model_substeps` | `1` | Sub-steps per timestep for the battery electrochemical model. |
| `start_time_simulation` | `'2026-10-07 00:00:00'` | Wall-clock start of the simulated period (must match preprocessing). |
| `timezone_simulation` | `'Europe/Berlin'` | Timezone used for all timestamp conversions. |
| `model_seed` | `~` (null) | Seed of the model: fixes the agent activation order and every `model.random` draw, making a run reproducible. Null draws a fresh seed per run. |
| `g_force` | `9.81` | m/s², used by the vehicle longitudinal model. |
| `rho_air` | `1.225` | kg/m³, used by the aerodynamic drag calculation. |
| `enable_agent_logging` | `True` | Master switch for agent-specific BET/CPO/PARKING logging. If `False`, no per-type log is written regardless of the flags below. |
| `enable_bet_logging` / `enable_cpo_logging` / `enable_parking_logging` | `True` each | Independently gate the BET / CPO / PARKING property and state logs. Each also requires `enable_agent_logging: True`. |
| `bet_state_log_columns` | *(commented out)* | Optional list restricting the BET state log to named columns, skipping collection/serialization of the rest. An unknown name raises at startup. |

<h4>Fleet sizing (BET / CPO / Parking)</h4>

| Parameter | Default | Description |
|---|---|---|
| `bet_share_electrified` | `0.15` | Electrified share of truck traffic, applied against `n_total_trucks` and capped at the number of rows available in `bet_list`. In the simulation it is used when `n_bet` is null or not smaller than the `bet_list`; in the BET preprocessing it takes precedence over `n_bet` whenever it is set. |
| `n_total_trucks` | `133835` | Total truck population size (pre-preprocessing) used as the reference for `bet_share_electrified`. |
| `n_bet` | `~` (null) | Absolute number of BET agents. In the simulation it takes precedence over `bet_share_electrified` if it is smaller than the number of rows in `bet_list` (a random subset is drawn with `bet_list_sample_seed`). |
| `bet_list_sample_seed` | `42` | Seed for downsampling `bet_list` to `n_bet`. Null draws a fresh unseeded sample each run. |
| `seed_day_offset` | `0` | Added to `bet_list_sample_seed`, multiplied by the day's 0-based offset from day 1, so each day of a multi-day run draws a different (still reproducible) `bet_list` subset instead of repeating day 1's. `0` reuses the same subset every day. No effect if `bet_list_sample_seed` is null. |
| `n_cpo` | `420` | Max. number of charging sites sampled by the CPO preprocessing. The simulation creates one CPO agent per row of `cpo_list`. |
| `enable_parking_lots_cpo` | `True` | Enable parking lots co-located at CPO sites. |
| `enable_parkings` | `True` | Master switch for standalone `PARKING` agents. |
| `parking_booking_logic` | `'no_reservation'` | Booking mode for standalone parking lots: `'no_reservation'`, `'reservation_time'`. |
| `parking_expansion_factor` | `1.0` | Scales parking-spot counts (both CPO-hosted and standalone) relative to input data. |
| `lpc_chargers_at_parking_spots` | `True` | If true, LPC chargers physically occupy CPO parking spots, reducing the non-charging spot count. |
| `min_route_distance` | `50` | Minimum in-area route distance [km] for a BET tour to be included, counting only segments actually driven on roads (no-road/ferry segments excluded, so pure sea crossings are dropped). |
| `min_route_distance_total` | `320` | Minimum total tour distance [km], including the parts outside the simulation area and any ferry crossing. |
| `max_intermediate_area_excursion_km` | `200` | Max length [km] of a mid-route stretch outside the simulation area before the route is truncated to its longest in-area stretch instead of kept whole. The route's actual origin/destination may still legitimately lie outside the area, this only guards against re-entering after a long intermediate excursion. |
| `payload_std_factor` | `0.5` | Payload sampling std-dev factor (× mean payload). Preprocessing only floors the sample at 0 - it is *not* capped against a vehicle's `payload_max` here, since that depends on battery mass. The cap is applied at simulation init instead, against the truck's live `payload_max`. |

<h4>Simulation area &amp; routing</h4>

| Parameter | Default | Description |
|---|---|---|
| `simulation_area_name` | 16 NUTS1 codes (all German states) | Simulation world area. Must be a list even for one region. |
| `lon_min_world`/`lon_max_world`/`lat_min_world`/`lat_max_world` | `5.0`/`16.0`/`47.0`/`56.0` | World bounding box, EPSG:4326. |
| `graphhopper_url` | `'http://xxx.xxx.xxx.xx:8989'` (placeholder) | GraphHopper API base URL, e.g. `'http://localhost:8989'`. Only needed for preprocessing. |
| `routing_profile` | `'cp_truck_40t'` | GraphHopper profile name (or `'cp_truck_3_5t'`). |
| `multiple_route_alternatives` | `3` | Alternative routes requested per BET-init routing call (0 disables). Raising it also raises preprocessing memory use, so lower `routing_batch_size` alongside it. |
| `n_workers_routing` | `10` | Parallel routing workers during preprocessing. |
| `routing_batch_size` | `500` | Routing requests per batch call. |
| `enable_elevation_data` | `True` | Include road grade in the vehicle energy model. |
| `boundary_offset_before_entry_m` / `boundary_offset_after_exit_m` | `3000` / `1000` | Distance before/after the area boundary where a crossing route may start/end. |
| `road_grid_cache` / `road_grid_size_m` | `'data/illustrative_example/road_network/nuts3_road_grids_europe.pkl'` / `800` | Cached road-presence grid (avoids sampling non-routable coordinates), cell size [m]. |
| `cpo_max_detour_time` | `300` | Max one-way detour [s] for a CPO to count as reachable - the `time_limit` of the shortest-path trees, applied to each leg separately (not to the round trip). |
| `parking_max_detour_time` | `300` | Same, for standalone parking lots. |
| `calculate_detour` | `True` | Whether stations carry their detour at all. `False` writes zero detour legs into `bet_list` **and** makes the agent skip the `driving_to_station`/`driving_from_station` phases at runtime, i.e. every station is modelled as sitting directly on the route (no time, no SOC for the detour). Not a performance setting - the legs come out of the SPT maps for free. |
| `calculate_detour_parking_lots` | `True` | Same for parking lots, preprocessing side only; at runtime parking detours follow `calculate_detour`. |
| `bet_initialization_enable_route_processing` | `True` | Enable route post-processing (detour/reachability precompute) during BET init. |

<h4>Vehicle modeling &amp; SOC thresholds</h4>

| Parameter | Default | Description |
|---|---|---|
| *(per vehicle profile)* `powertrain_type` | `'electric'` | Not a top-level config key - lives on each vehicle-profile YAML in [`config/vehicle/`](config/vehicle/) (`'electric'` or `'ice'`), so a run's fleet mix (and thus its electric/diesel split) is driven entirely by `vehicle_profile_shares`. ICE trucks never charge - every planner offers them the rest-only variant of a stop, so they never occupy a charge point. |
| `transform_cp_to_parking` | `False` | Only applies when the *entire active fleet* is ICE (every profile with nonzero `vehicle_profile_shares` has `powertrain_type: 'ice'` - mixed fleets keep their real charge points): repurpose a CPO site's charge points into extra parking spots instead, at `'operating'` and newly-built sites alike, so an all-diesel run has the same number of stop opportunities as the electrified case. |
| `battery_model` | `'battery_model_nominal_voltage'` | `'battery_model_nominal_voltage'`, `'battery_model_c_rate'`, `'battery_model_ocv'` - see [Physics Models](#physics-models). |
| `c_rate_derating` | `'c_rate_is'` | Selects which C-rate-hull-curve column is used (alt: `'c_rate_2035'`). |
| `soc_initial` | `0.5` | SOC assumed at a tour's true origin (only used when `destination_charging_enabled: False` - otherwise the origin is assumed to start from `soc_goal_charging_overnight` instead). `calc_pre_route_stats` recomputes each agent's actual simulation-area-entry SOC from this at simulation init. |
| `soc_min` | `0.025` | SOC floor every planner holds at a station (`feasibility_check`). |
| `soc_stuck` | `0.0` | SOC at/below which a BET is marked `stuck`. Also the floor a candidate stop's arrival SOC is clamped to before running charging-duration math - planning feasibility gates on `soc_min`, not this value. |
| `soc_recharging_threshold` | `0.25` | SOC below which recharging is considered necessary. `farthest_reachable` also uses it as the floor a *charger* must still be reachable above for a skip to be granted. |
| `soc_threshold_after_charging` | `0.5` | Parsed into `BETConfig`, but currently not used by any planner. |
| `soc_destination` / `soc_exit` | `0.5` / `0.5` | Min SOC required at depot arrival / simulation-area exit. |
| `soc_goal_charging` / `soc_goal_charging_overnight` | `0.9` / `0.98` | Target SOC for on-route vs. overnight charging sessions. |
| `soc_planning` | `0.95` | Planning-trigger reference SOC. |
| `soc_min_pre_route` | `0.20` | Floor for the pre-entry SOC modulo-cycle calc (`calc_pre_route_stats`, run at simulation init - not during preprocessing) - kept above `soc_min` so an entering BET still has margin left before the planner's feasibility floor. |
| `destination_charging_enabled` | `True` | Enable charging at the destination/depot. Also selects the pre-entry SOC calc's true-origin assumption (`soc_goal_charging_overnight` if `True`, else `soc_initial`) - see [Simulation Architecture](#simulation-architecture). |
| `enable_extended_stops` | `True` | Allow a stop to run past the regulatory break duration to reach its SOC target. Recommended for `farthest_reachable`. |
| `soh_initial` | `1.0` | Initial state-of-health (not dynamically degraded during a run). |
| `charge_price_accept` | `[0.4, 0.5, 0.4]` | `[CCS, MCS, LPC]` max accepted price [€/kWh]. Also the fallback price a planner assumes when a station publishes none. |
| `waiting_duration_max` | `[0.5, 0.5, 1.0]` | `[CCS, MCS, LPC]` max accepted queue wait [h]. |
| `waiting_duration_max_parking` | `0.5` | Max accepted wait for a parking spot [h]. |
| `start_time_flexibility` | `[0.0, 0.0]` | `[negative_h, positive_h]` tour-start-time flexibility. |
| `consumption_parametrization` | `~` (null) | Override for consumption parametrization - null = derive from vehicle-profile fields and payload. |
| `labor_cost_driver_per_hour` | `27.0` | [€/h] Driver cost. Divided by 3600 it is the agent's value of time, which is what every wired planner prices dwell, detour and queueing with. |

<h4>EU driving-time regulations</h4>

| Parameter | Default | Description |
|---|---|---|
| `driving_time_max_day` | `9` | Max driving time per day [h]. |
| `driving_time_max_without_break` | `4.5` | Max continuous driving before a mandatory break [h]. |
| `pausing_time_full` | `0.75` | Full compulsory break duration [h] (45 min). |
| `pausing_time_split_first` / `pausing_time_split_second` | `0.25` / `0.5` | Split-break parts [h] (15 min / 30 min). |
| `overnight_time_break_min` | `11` | Min overnight rest period [h] (reducible to 9h up to 3×/week). |
| `hos_margin_pre_route` | `0.25` (15 min) | [h] margin the pre-entry timing estimate (`calc_pre_route_stats`) subtracts from `driving_time_max_without_break` before using it as its own break-cycle length, applied every break cycle within the final partial day before simulation entry. |
| `hos_margin_pre_route_overnight` | `0.1667` (10 min) | [h] margin subtracted from `driving_time_max_day`, reserved only on the final partial day before simulation entry so an entering BET still has slack before the in-sim overnight-stuck threshold. Earlier full days in the pre-route calc are stripped using the unmargined day length. |

<h4>Time thresholds for the <code>farthest_reachable</code> planner and the pre-route timing model</h4>

These are model settings, not part of the EU driving-time regulations.

| Parameter | Default | Description |
|---|---|---|
| `time_threshold_hos_risk` | `0.33333` | Reserve [h] `farthest_reachable`'s `feasibility_check` holds back from both HOS budgets when testing a stop, because the planner's drive-time estimate runs optimistic against what `drive()` actually consumes (~0.8-2.3 min per leg) and the simulation trips the truck at `>=` while the check uses `>`. Without it a stop projected to arrive exactly at the limit is accepted and then missed. Only used by `farthest_reachable`. |
| `time_threshold_overnight_break` | `1.0` | Remaining daily driving time [h] below which only an overnight rest is offered at a stop (`farthest_reachable.set_stop_activity`) - a 45-minute break resets `time_driving` but never `time_driving_total`, so once the day is nearly spent it cannot fix anything, and offering it just hands the cost function a cheap option it will always prefer. Also the threshold at which the pre-entry timing estimate (`calc_pre_route_stats`) inserts an overnight rest, unless `virtual_corridor_before_entry` replaces that estimate. |

<h4>Planning &amp; reservation timing</h4>

| Parameter | Default | Description |
|---|---|---|
| `planning_time_horizon` | `500.0` | [h] look-ahead window for stop planning. Large values let a planner solve the whole remaining tour in one pass. |
| `planning_time_before_start_threshold` | `1.0` | [h] before tour start at which the BET begins planning. |
| `bet_charging_planning_during_disposition` | `True` | Whether planning may run before the tour has even started. |
| `allow_charging_stop_replanning` | `True` | Allow replanning while driving (planned station no longer reachable in time, queue wait exceeded on arrival, …). |
| `charging_stop_replanning_frequency` | `0.1667` (~10 min) | Replanning-check cadence [h]. Also throttles retries after a solve that found no feasible stop. |
| `enable_replanning_during_queueing` | `False` | Allow a queueing BET to re-decide once its accepted wait (`waiting_duration_max` / `waiting_duration_max_parking`) is used up: it re-solves its plan and either queues on or drives to a better station. `False`: it queues until served. |
| `virtual_corridor_after_exit` | `True` | Plan past the exit node over virtual stations abroad, replacing the `soc_exit` floor for those tours - see [Virtual corridor](#charging-behavior-rule-based-vs-reservation). Used by `farthest_reachable` and `heuristic`. |
| `virtual_corridor_before_entry` | `True` | Plan the last pre-entry driving day over the same corridor (one planner solve per entering truck at agent creation) and take the state at the border from it, instead of the modulo-cycle model (`calc_pre_route_stats`), which stays the fallback. |
| `virtual_corridor_spacing_km` | `60.0` | [km] Spacing of the virtual stations. The first one lies a full spacing beyond the border. |
| `virtual_corridor_max_driving_time_h` | `~` (null) | [h] Cut the corridor after this much driving beyond the border. Null = `driving_time_max_without_break`. |
| `virtual_corridor_charging_price` | `[0.4, 0.4, 0.4]` | [€/kWh] Price at a virtual station, one value or `[CCS, MCS, LPC]`. Null = mean of the run's CPO prices per charger type. |
| `virtual_corridor_waiting_time` | `'mean'` | Expected wait at a virtual station per charger type: minutes (one value or `[CCS, MCS, LPC]`), `'mean'` (the real network's mean currently published wait) or `'p<0-100>'` (that percentile of the published waits). Null = `p75`. |
| `charge_stop_planning_tour` | `'next_tour_stop'` | `'next_tour_stop'` executes the plan's first stop and throws the tail away, re-solving after every stop; `'full_tour_planning'` keeps the tail and consumes it stop by stop (and, under a reservation system, negotiates the whole tour in one pass). |
| `max_tour_stops` | `64` *(not in the YAML; `config.get` default)* | Hard cap on how many stops one plan may contain, and on how many continuation passes the reservation loop may run. |
| `charger_plugging_in_time` / `charger_plugging_out_time` | `180` / `120` | Seconds to plug in / unplug. |
| `reservation_start_buffer` / `reservation_duration_buffer` | `0.0` / `0.0` | Safety-margin minutes added to ETA / reservation duration. |
| `reservation_yield_timer` | `10.0` | [min] Max time the BET waits for the quotes of batch-scheduling CPOs. All candidate stations of a stop are asked in the same tick and waited for together. The round closes when every pending CPO has answered or the timer has run out; silent CPOs count as "no offer", and only if none answered is planning restarted with those CPOs excluded from the immediate retry. Must be at least `time_collect_reservations` when the selected `cpo_booking_logic` schedules in batches (`schedules_in_batches`; of the built-in controllers `'reservation_optimized'`). |
| `reservation_max_alternative_stops` | `2` | How many **additional** candidate plans to build and quote alongside the planned one before booking (see [Reservation Framework](#reservation-framework)). Counts plans tried, so `k` costs exactly `k+1` plan solves per charging stop; `0` considers only the planned plan. |
| `velocity_prediction_time_horizon` | `10.0` | [s] prediction horizon for upcoming segment velocities. |

<h4 id="experimental-planner-parameters">Heuristic planner weights</h4>

The 12 `w_*` weights (`w_soc_deficit`, `w_soc_risk`, `w_soc_early`, `w_queue_time`, `w_detour_time`, `w_hos_early`, `w_stop_no_break`, `w_rest_early`, `w_rest_risk`, `w_charging_price`, `w_no_split`, `w_no_destination`) are read only by the `heuristic` planner (see [Charging Behavior](#charging-behavior-rule-based-vs-reservation)); `farthest_reachable` ignores them.

<h4>Charger-usage policy</h4>

| Parameter | Default | Description |
|---|---|---|
| `allow_low_power_chargers` | `True` | Allow BETs to use LPC/overnight chargers on-route when HP-charger queues are large. |
| `allow_hpc_overnight_chargers_bet` | `True` | Allow BET to use HPC chargers overnight if LPC is unavailable. |
| `allow_reparking_after_charging` | `False` | Allow BET to vacate the charge point for a parking slot after charging (also under an active reservation, releasing the unused remainder of the booked window). |
| `reparking_allowed_charger_types` | `[True, True, False]` | `[CCS, MCS, LPC]`, only read when `allow_reparking_after_charging` is `True`: whether a truck that charged on this type may move to a parking spot for the rest of its stop. |
| `remaining_rest_time_threshold_reparking` | `0.0833` (5 min) | [h] min remaining rest time required to trigger reparking. |
| `bet_vehicle_model` | `'basic'` | `'basic'`, `'longitudinal'`, `'longitudinal_acc'` (not validated) - see [Simulation Architecture](#simulation-architecture). |
| `vehicle_model_simulation_stepsize` | `1.0` | [s] Integration step of `longitudinal_acc` within a time step. |
| `bet_booking_logic` | `'no_reservation'` | `'no_reservation'`, `'reservation_simple'`, `'reservation_cost_aware'`. |
| `bet_planning_logic` | `'heuristic'` | `'farthest_reachable'`, `'heuristic'` - see [Charging Behavior](#charging-behavior-rule-based-vs-reservation). |
| `bet_behavior_model` | `'planner_default'` | `'planner_default'`, `'planned_charger'`, `'choose_on_arrival'` - see [Behavioral Intelligence Levels](#behavioral-intelligence-levels). |
| `reservation_policy` | `'reservation_aligned'` | `'reservation_aligned'`, `'misuse_reserved_time'`. |
| `charging_contract` | `'contract_constant'` | Charging-price contract type. Currently only logged in the BET property log; no logic depends on it. |
| `bet_parking_lot_reservation` | `False` | Whether the BET reserves parking lots for rest breaks (vs. ad-hoc). |

<h4>Charger type, power &amp; grid</h4>

| Parameter | Default | Description |
|---|---|---|
| `ccs_power_max` / `mcs_power_max` / `lpc_power_max` | `400.0` / `1000.0` / `100.0` | Max charger power per type [kW]. |
| `power_factor_ccs/mcs/lpc/site` | `0.99` each | Power factors used when deriving CP counts and site power. |
| `share_mcs_cp` / `share_ccs_cp` / `share_lpc_cp` | `0.80` / `0.05` / `0.15` | Charge-point type mix per site (used unless `status == 'operating'`). |
| `share_charger_oversupply_ccs/mcs/lpc` | `1.0` each | Oversupply factor: # CPs relative to `site_power / power_max`. |
| `enable_fill_power_with_chargers` | `True` | Sizes newly-planned (non-`'operating'`) site chargers by fitting whole chargers per type within its own power-share budget, then cascading the pooled leftover power to additional whole chargers of the next largest charger type first (MCS then CCS then LPC), instead of `ceil`-ing each type's count independently. |
| `CIS_expansion_factor` | `1.0` | Multiplier for future grid-connection headroom. |
| `power_share_ccs` / `power_share_mcs` / `power_share_lpc` | `1.0` / `2.0` / `0.5` | Weights for the water-filling site-power allocation (pass 2 of the CSMS - reservation guarantees are served before it). |
| `allow_hpc_overnight_chargers_cpo` | `True` | Site-level: allow HPC chargers overnight if LPC unavailable. |
| `allow_lpc_onroute_charger_cpo` | `True` | Site-level: allow LPC as an on-route charger. Both site-level flags also mask charger types when a reservation request is evaluated. |

<h4>Reservation &amp; queueing (CPO)</h4>

| Parameter | Default | Description |
|---|---|---|
| `share_hpc_with_reservability` / `share_lpc_with_reservability` | `1.0` / `1.0` | Fraction of CCS+MCS / LPC charge points flagged reservable. |
| `n_queue_spots` | `100000` | Effectively-unlimited ad-hoc queue capacity. |
| `n_parking_spots` / `n_parking_spots_operating_cpo` | `50` / `2` | CPO-hosted parking-spot fallback counts (no matching parking-lot data / existing site). Also used as the standalone-`PARKING` spot count when `override_n_parking_spots` is set. |
| `override_n_parking_spots` | `False` | If `True`, always use `n_parking_spots`/`n_parking_spots_operating_cpo` for every station's parking-spot count (CPO and standalone) instead of the count from the `cpo_list`/`parking_list` input files. |
| `reservation_duration_min` | `[15.0, 10.0, 30.0]` | [min] per charger type (CCS/MCS/LPC): the reservation-free time a reservable CP must have before an ad-hoc BET without a planned stop duration is assigned to it (a BET with a planned duration needs its whole stop free). |
| `time_collect_reservations` | `5.0` *(not in the YAML; `config.get` default)* | [min] batch-collection window for the optimized CPO controller. Read by that controller at construction, but it is still a stub and does not collect batches yet - see [Behavioral Intelligence Levels](#behavioral-intelligence-levels). |
| `cpo_booking_logic` | `'no_reservation'` | `'no_reservation'`, `'reservation_basic_time'`, `'reservation_basic_power'` (implemented); `'reservation_optimized'` (stub) - see [Behavioral Intelligence Levels](#behavioral-intelligence-levels). |
| `parking_lot_booking_logic` | `'no_reservation'` | CPO-hosted parking reservation mode: `'no_reservation'`, `'reservation_time'` (distinct key from the standalone-parking `parking_booking_logic`). Parking spots are reserved with the same protocol as charge points. |
| `cpo_energy_management` | `'csms_simple'` | `'csms_simple'` (only built-in strategy) - see [Physics Models](#physics-models). |
| `cpo_facility_model` | `'power_share'` | Model that decides what is built at each CPO site: number, type, power and reservability of the charge points and the number of parking spots. `'power_share'` is the only implemented value; an unknown value raises `NotImplementedError` at construction and lists the registered ones. |
| `reservation_misuse_policy` | `'remove_immediately'` | `'no_action'`, `'remove_on_time'`, `'remove_immediately'`. |
| `reservation_assignment_policy` | `'stick_to_schedule'` | `'stick_to_schedule'`, `'longest_waiting'`. |
| `cpo_reservation_type` | `'adhoc_and_reservation'` | `'adhoc_only'`, `'reservation_only'`, `'adhoc_and_reservation'`. |
| `time_split_reservation_schedule` | `1.0` | [min] reservation-schedule slot resolution (shared by CPO and parking schedules). |
| `cpo_allowed_max_time_before_reservation` / `..._min_time_before_reservation` | `6000.0` / `0.0` | [min] booking-window bounds (stored on the CPO, not currently enforced in code). |
| `cpo_time_delay_reserved_bet_removal` | `0.0` | [min] grace period before evicting an overstaying reserved BET (`remove_on_time`). |
| `max_reservable_candidates` | `5` | Max alternative slots returned per charger type. |
| `max_free_blocks_to_check_per_cp` | `2` | Max candidate free blocks checked per charge point. |

<h4>Pricing &amp; waiting-time approximation</h4>

| Parameter | Default | Description |
|---|---|---|
| `charging_price_info_flag` | `True` | Whether the CPO exposes its current price to planning BETs. |
| `charging_price_ccs` / `charging_price_mcs` / `charging_price_lpc` | `0.399` / `0.399` / `0.3` | €/kWh. A `[min, max]` list instead of a scalar makes each CPO draw its own price from that range at init; dynamic (time-varying) pricing is still a stub. |
| `reservation_price_logic` | `['per_use','per_use','per_use']` | Per type: `'per_use'`, `'per_time'`, `'per_energy'`, `'per_power'`. |
| `reservation_price_ccs/mcs/lpc` | `1.0` each | Reservation price, unit per `reservation_price_logic`. |
| `waiting_time_approximation` | `True` | Enable CPO/parking waiting-time estimation exposed to BETs. |
| `max_cp_blocking_time_approximation` | `[0.5, 0.5, 11]` | `[ccs, mcs, lpc]` [h] max CP-blocking-time approximation. |
| `cpo_informed_stops` | `True` | Parking-lot waiting-time estimate: if `True`, the CPO/PARKING agent reads each resting/queued BET's actual planned stop duration. If `False`, assumes `pausing_time_full` for every one of them. |

<h4>Input / output file paths</h4>

| Key | Description |
|---|---|
| `cpo_list` / `bet_list` / `parking_list` | Preprocessed agent rosters (parquet); the defaults are the `_015` (15 % electrification) set of the illustrative example in [`data/illustrative_example/initialization/`](data/illustrative_example/README.md). `bet_list` is reused for every day in a multi-day run. The three must come from the same preprocessing run - a `bet_list` carries station ids resolved against its own `cpo_list`. |
| `truck_traffic_simarea_input_file` / `truck_traffic_simarea_output_file` | Raw HDV traffic matrix read by the traffic preprocessing / filtered truck-flow CSV it writes. `traffic_flow_origin_region_col`, `..._destination_region_col`, `..._num_tours_total_col`, `..._num_tours_loaded_col`, `..._num_tours_unloaded_col` and `traffic_flow_identifier_col` name the input file's columns. |
| `truck_profiles_path` / `battery_profiles_path` | Directories of vehicle / battery YAML profiles → [`config/vehicle/`](config/vehicle/) / [`config/battery/`](config/battery/). |
| `vehicle_profile_shares` | Mapping of vehicle profile name → share of tours assigned to it (e.g. `{man_etgx: 1.0, man_tgx: 0.0}`). Shares must sum to `1.0` (100%) - the simulation raises a `ValueError` at startup otherwise. Only profiles with a nonzero share are loaded at all. Assignment happens per `agent_id` at simulation init, not in preprocessing. |
| `vehicle_profile_assignment_seed` | Seed (default `42`) for the per-agent vehicle profile assignment above. |
| `data_bet_population_initialization`, `data_bet_start_time_distribution`, `data_bet_payload_distribution`, `data_bet_velocity_avg_distribution`, `data_bet_acceleration_distribution` | BET-population source data (preprocessing; the acceleration distribution is also loaded by the simulation for `longitudinal_acc`). |
| `data_battery_c_rate_curve` | C-rate hull curve over the SOC, read by the battery models at simulation start. |
| `nuts_regions`, `data_charging_infrastructure`, `data_parking_lots`, `state_borders` | Geo/infrastructure source data. |
| `bet_state_log` / `cpo_state_log` / `parking_state_log` | Per-timestep state output paths. |
| `bet_property_log` / `cpo_property_log` / `parking_property_log` | Static agent property output paths. |
| `model_log` | Global model-level aggregate output path. |
| `day_activity_log` | Log-day-only, all-agent activity log output path (only used if `enable_day_activity_logging`). |

</details>

---

<details>
<summary><h3>Vehicle and Battery Profiles</h3></summary>

<h4>Vehicle profiles - [`config/vehicle/`](config/vehicle/)</h4>

| Profile key | Vehicle | Powertrain | Charging power `[CCS, MCS, LPC]` [kW] | Battery |
|---|---|---|---|---|
| [`man_etgx`](config/vehicle/man_etgx.yaml) | MAN eTGX | `electric` | `[400.0, 1000.0, 150.0]` | `battery_energy_netto: 480` kWh, 6 packs, `battery_cell_type: "NMC_4680"` |
| [`man_tgx`](config/vehicle/man_tgx.yaml) | MAN TGX (diesel baseline for `man_etgx`) | `ice` | *(set, never used)* | none (`battery_cell_type: "none"`, 0 packs - a zero-mass stub) |

`main.py` reads most fields of a profile with a nonzero `vehicle_profile_shares` entry without defaults (dimensions, `c_w`, `c_rr`, `rotational_mass_factor`, masses, `charging_power_max`, `mcs_enabled`, efficiencies, motor and auxiliary power, `velocity_max`, `vehicle_voltage`, `powertrain_type`, the consumption coefficients, `battery_energy_netto`, `number_battery_packs`, `battery_cell_type`) and raises a `KeyError` at startup if one is missing. To add a vehicle, copy `man_etgx.yaml` and adapt it.

Each YAML specifies aerodynamic coefficients (`c_w`, `c_rr`), vehicle/trailer masses, auxiliary consumer power, drivetrain/charging efficiency, electric-motor power limits, `velocity_max`, its `powertrain_type`, and a per-GVW linear consumption parametrization (`consumption_zero_mass`, `consumption_slope_mass`, `consumption_urban_factor`; zeroed for the ICE profiles, which consume no battery energy at all). The battery pack's own mass is added to `mass_empty` and subtracted from `payload_max` at startup, which is why the sampled payload can only be capped there and not during preprocessing.

<h4>Battery cell profiles - [`config/battery/`](config/battery/)</h4>

| Profile key | Chemistry | Cell capacity [Ah] | Cell voltage nom [V] |
|---|---|---|---|
| [`NMC_4680`](config/battery/NMC_4680.yaml) | NMC (Tesla 4680, per Ank et al. 2023) | `22.078` | `3.7` |

Each YAML references CSV lookup tables for charge/discharge OCV and internal resistance ([`data/illustrative_example/battery_properties/`](data/illustrative_example/battery_properties/)). To add a cell, add a YAML with the same fields and set `battery_cell_type` of the vehicle profile to its file name. During initialization (`src/main.py`), cell-level data is scaled to the full pack configuration (`n_cell_serial × n_cell_parallel × n_battery_packs`), then cropped to the pack's usable SOC window and renormalized to 0-1. The discharge OCV curve currently reuses the charge OCV curve (see [Physics Models](#physics-models)). A profile keyed `"none"` (the ICE profiles) skips all of this and returns a zero-mass stub pack, so no ICE-specific branching is needed anywhere downstream.

</details>

---

<details>
<summary><h3 id="behavioral-intelligence-levels">Behavioral Intelligence Levels</h3></summary>

<h4>BET agents</h4>

| Config key | Values | Notes |
|---|---|---|
| `bet_booking_logic` | `no_reservation`, `reservation_simple`, `reservation_cost_aware` | All three use the same FSM. `no_reservation` attaches a `NoReservationController`, the other two a `BETReservationController`, constructed with `cost_aware_reservation=True` for `reservation_cost_aware` - see [Reservation Framework](#reservation-framework). |
| `bet_planning_logic` | `farthest_reachable`, `heuristic` (checked-in value) - see [Charging Behavior](#charging-behavior-rule-based-vs-reservation) | Also sets the default behavior-FSM variant, see `bet_behavior_model`. |
| `bet_behavior_model` | `planner_default` (default), `planned_charger`, `choose_on_arrival` | `planned_charger` (`BehaviorModelPlannedCharger`) takes the charger type the plan chose; `choose_on_arrival` (`BehaviorModelChooseOnArrival`) re-compares the charger types on arrival. `planner_default` is `choose_on_arrival` for `farthest_reachable` and `planned_charger` for `heuristic`. |
| `bet_vehicle_model` | `basic`, `longitudinal`, `longitudinal_acc` | Mass-dependent consumption per km → longitudinal force model → longitudinal force model with acceleration (not validated). |
| `reservation_policy` | `reservation_aligned`, `misuse_reserved_time` | Governs how strictly a reservation-mode BET adheres to its booked departure time vs. staying to finish resting/charging. |
| `bet_parking_lot_reservation` | `True` / `False` | Whether the BET also reserves parking-only stops, or always treats them ad-hoc. |

<h4>CPO booking intelligence - `cpo_booking_logic`</h4>

| Value | Class | Status |
|---|---|---|
| `no_reservation` | - | First-come-first-served, no `reservation_controller` instantiated. |
| `reservation_basic_time` | [`ReservationControllerBasicTime`](src/agents/cpo_agent/scheduling_model/cpo_reservation_controller_time.py) | **Implemented** - time-slot scheduling described in [Charging Behavior](#charging-behavior-rule-based-vs-reservation). |
| `reservation_basic_power` | [`ReservationControllerBasicPower`](src/agents/cpo_agent/scheduling_model/cpo_reservation_controller_power.py) | **Implemented** - subclasses the time-based controller and overrides `offer_power` to quote the site's actual headroom for a window instead of the truck's nameplate power, withdrawing windows with no headroom left. Sets `guarantees_power`, which makes the CSMS serve that power as a floor during operation. Use this on oversubscribed sites, where a nameplate-sized window is a promise the site cannot keep. |
| `reservation_optimized` | [`ReservationControllerOptimized`](src/agents/cpo_agent/scheduling_model/cpo_reservation_controller_optimizer.py) | **Stub - unimplemented.** It can be constructed and reads `time_collect_reservations`, but `manage_reservation` and `process_batch_if_ready` raise `NotImplementedError`, so a run with this value stops at the first CPO step. Implement those two methods to add a batch-scheduling controller. The BET side is nevertheless ready for a batch-scheduling CPO: it asks all candidate stations at once, suspends its negotiation generator on `confirmed=False` and closes the round after `reservation_yield_timer`. |

`CPO.__init__` looks the value up in the registry of `CPOReservationController` and builds the controller with `CPOReservationController.for_cpo(agent)` ([`cpo_reservation_base.py`](src/agents/cpo_agent/scheduling_model/cpo_reservation_base.py)), which sizes the schedule from the CPO's charge points and the config. To add a booking logic, write a subclass of `CPOReservationController` (or of one of the controllers above) with a `name` in [`scheduling_model/`](src/agents/cpo_agent/scheduling_model/), see [Adding your own module](#adding-your-own-module). It reads any setting of its own from `agent.config`.

The CPO step treats every value other than `no_reservation` the same way, so no further wiring is needed. Parking works the same through `init_reservation_controller` in [`parking_lot_logic.py`](src/agents/parking_agent/parking_lot_logic.py), shared by `PARKING` agents and CPO-hosted parking, with `ParkingReservationController.for_lot` and the folder [`parking_agent/scheduling_model/`](src/agents/parking_agent/scheduling_model/). The step of both agents runs through `parking_lot_logic.step`, which treats every lot that has a controller the same way.

<h4>Standalone parking booking intelligence - `parking_booking_logic`</h4> (CPO-hosted parking lots use the separate `parking_lot_booking_logic` key with the same values)

| Value | Description |
|---|---|
| `no_reservation` | Ad-hoc FCFS queue only. |
| `reservation_time` | Time-slot scheduling via [`ParkingReservationController`](src/agents/parking_agent/scheduling_model/parking_reservation_controller.py). No truck is evicted from a spot, by design (a resting truck cannot be moved on without breaking its rest); an ad-hoc truck only gets a spot that is reservation-free for its whole planned stay. |

<h4>CPO reservation type - `cpo_reservation_type`</h4>

| Value | Description |
|---|---|
| `adhoc_only` | All charge points are walk-up only. |
| `reservation_only` | All charge points require a prior reservation. |
| `adhoc_and_reservation` | `share_hpc_with_reservability`/`share_lpc_with_reservability` fraction of charge points can be reserved, rest is ad-hoc. |

<h4>CPO energy management - `cpo_energy_management`</h4>

`CPO.__init__` selects `self.csms` (a pluggable power-distribution strategy, [`src/agents/cpo_agent/csms/csms.py`](src/agents/cpo_agent/csms/csms.py)) from this key. Only `csms_simple` is wired, to [`CSMSSimple`](src/agents/cpo_agent/csms/csms_simple.py) (the water-filling allocation described in [Physics Models](#physics-models)); any other value is rejected at startup. To add a strategy, write a subclass of `CSMS` with a `name` that implements `allocate` in [`csms/`](src/agents/cpo_agent/csms/), see [Adding your own module](#adding-your-own-module).

<h4>CPO facility model - `cpo_facility_model`</h4>

`CPO.__init__` looks this key up in the registry of `FacilityModel` and calls the model's `build(station_status, station_charge_points, n_parking_spots)` once per site. It returns a `Facility` ([`facility_model.py`](src/agents/cpo_agent/facility_model/facility_model.py)) holding the list of charge points and the number of parking spots without a charger; the CPO derives `n_cp` from that list. The three arguments are the site's row in the `cpo_list`; the grid connection power is read from `agent.site_power_max`.

| Value | Class | Behavior |
|---|---|---|
| `power_share` | [`FacilityModelPowerShare`](src/agents/cpo_agent/facility_model/facility_model_power_share.py) | `'operating'` sites keep their charger counts, all others are sized from `site_power_max` and the `share_*_cp` keys (`enable_fill_power_with_chargers`), then `transform_cp_to_parking`, reservability shares and the parking keys are applied. |

To add a model: create a file in `facility_model/` with a subclass of `FacilityModel` that implements `build` (or a subclass of `FacilityModelPowerShare` that overrides one of its steps `size_chargers`, `build_charge_points`, `size_parking`), and give the class a `name` (see [Adding your own module](#adding-your-own-module)). `FacilityModel.make_charge_points` turns a list of `(ChargerType, power_max, CPReservability)` into charge points with consecutive ids.

A charge point power that differs from `ccs_power_max`/`mcs_power_max`/`lpc_power_max` of its type is not supported: the CSMS caps every charge point at its type's configured power, and the planners assume that power for every station.

</details>