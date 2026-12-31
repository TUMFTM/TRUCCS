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

The model places three types of agents in a shared environment:

- **BET agents**: electric trucks that drive preplanned tours, plan their charging and rest stops, react to queues and optionally reserve charge points and parking spots.
- **CPO agents**: charging sites that distribute the site power, handle reservations, operate queues for CCS, MCS and LPC chargers, and manage their own parking spots.
- **PARKING agents**: stand-alone truck parking facilities without chargers, used for the mandatory breaks and rests.

The simulation writes detailed per-agent state logs (parquet) for the analysis of efficiency, utilization, reservation success rates and charging economics.

<div align="center">
  <img src="docs/figures/software_scheme.svg" width="100%" alt="Software architecture diagram showing the preprocessing pipeline (CPO and BET population data, OSM road network, GraphHopper routing) feeding into the Mesa ABM simulation with BET, CPO, and PARKING agents." />
</div>

The pipeline has three parts:

- **CPO and parking preprocessing** reads the charging sites (location, grid connection power, status, existing chargers) and the parking facilities. Parking facilities at a charging site are attached to that site, the others become stand-alone `PARKING` agents. Output: `cpo_list.parquet` and `parking_list.parquet`.
- **BET preprocessing** runs in two steps. The traffic step routes every origin-destination pair of the truck traffic matrix and keeps the routes that cross the simulation area. The initialization step samples the fleet from them: departure time, payload and average speed per truck, the routed tour, and the detour legs to every charging site and parking lot within reach of the route. Output: `bet_list.parquet`.
- **Simulation** ([`src/main.py`](src/main.py), built on Mesa) loads the three lists, creates the agents and advances them in time steps of `dt` seconds.

Each time step follows a fixed sequence:

1. **Stop planning:** every BET without a plan solves one. A plan is an ordered list of stops for the remaining tour, each with station, break type, charger type, duration and SOC target. With a reservation system, the BET requests offers from the stations and confirms the best one.
2. **CPO step:** each CPO distributes its site power over the occupied charge points, updates its reservation schedules and serves its queues (CCS, MCS, LPC, parking).
3. **PARKING step:** each parking facility updates its reservation schedule and serves its queue.
4. **BET step:** each BET drives, charges or rests. It updates its position, SOC and driving time clocks, and logs in and out of charge points and parking spots.

The steps to run the pipeline are given in [Workflow](#workflow), the agents and models in [Simulation Architecture](#simulation-architecture), and the input files in [Input File Reference](#input-file-reference).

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
| [`graphhopper/profiles/truck_40t.json`](graphhopper/profiles/truck_40t.json) | Custom model of the profile `cp_truck_40t`, a 40 t tractor-trailer combination. It limits the speed to 80 km/h and reduces it by road class, urban density, curvature, surface and slope. It excludes roads that are closed for heavy goods vehicles or too restrictive in weight (12 t), height (3.7 m), width (2.44 m) or length (16.5 m), and it prefers motorways and trunk roads. |

To start a server, follow the [GraphHopper installation instructions](https://github.com/graphhopper/graphhopper#installation) and use the files of `graphhopper/` in place of the example config. Set `datareader.file` in `config.yaml` to an OpenStreetMap extract that covers the simulation area and every region in which trips start or end (the illustrative example uses the extract of Europe). Further details are given in the [GraphHopper documentation](https://github.com/graphhopper/graphhopper/blob/master/docs/index.md).

TRUCCS relies on these parts of the configuration, so keep them if you write your own:

- a profile with the name set in `routing_profile` (`cp_truck_40t`),
- `road_environment` in `graph.encoded_values`, which is requested as a path detail of every route,
- an elevation provider (`graph.elevation.provider`) if `enable_elevation_data` is `true`,
- the `/route` and `/spt` endpoints.

Routing results depend on the OpenStreetMap extract and the GraphHopper version, so a repeated preprocessing can differ slightly from the published agent lists.

Set the endpoint in the TRUCCS config. All routing parameters are listed under [Simulation area & routing](#configuration-reference):

```yaml
graphhopper_url: 'http://localhost:8989'
routing_profile: 'cp_truck_40t'     # represents a tractor-trailer vehicle
```

How routes, detours and route alternatives are processed is described in the [Input File Reference](#input-file-reference).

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

Run the three scripts in this order. Steps 1 and 3 need a running GraphHopper instance.

```bash
# 1. Truck flows: route the traffic matrix and keep the routes that cross the simulation area
python preprocessing/model_initialization_bet_traffic.py --config config/model_parameters.yaml

# 2. Charging sites and parking facilities: writes cpo_list and, if enable_parkings is on, parking_list
python preprocessing/model_initialization_cpo.py --config config/model_parameters.yaml

# 3. Truck fleet: samples and routes the tours, maps the stations onto them, writes bet_list
python preprocessing/model_initialization_bet.py --config config/model_parameters.yaml
```

The output of step 1 can be reused for several fleets and simulations as long as the simulation area does not change. Inputs, outputs and processing details of each script are given in the [Input File Reference](#input-file-reference).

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

Options of the batch script:

- `--input-dir`: local directory with the input parquet files (`cpo_list`, `bet_list`, `parking_list`) named in the base config.
- `--param-file`: a CSV (one row per scenario, the column headers are the config keys to override) or a YAML file with a list of override dicts. A YAML entry can carry a nested `vehicles:` block to override fields of a vehicle profile, e.g. `battery_energy_netto`. See [`config/scenarios/`](config/scenarios/).
- `--output-root` (default `output/`): one numbered subfolder per scenario, each with the fully resolved `config_run.yaml` it was run with.
- `--workers` (default 2): number of scenarios that run at the same time, each with its own progress bar.
- Optional: `--timeout` (seconds per run), `--python`, `--main-script`.

<h4>4. Postprocessing</h4>

```bash
python postprocessing/postprocessing_main.py --config config/model_parameters.yaml --postprocessing-config postprocessing/postprocessing_parameters.yaml
```

The analysis is set up in [`postprocessing/postprocessing_parameters.yaml`](postprocessing/postprocessing_parameters.yaml), the default of `--postprocessing-config`:

- `calculations:` lists the KPI calculations to run, `plot:` selects one plot per call.
- `--output-folder` and `--calculations` override the entries `output_folder` and `calculations` of the file.
- For a batch, the calculations run over every numeric subfolder of `output_folder`. `--workers` runs them in parallel, `subfolders_to_include` restricts them to selected runs.
- A plot is made **before** the calculations of the same call. Run the calculations first, and the batch plots that read their CSVs afterwards with `calculations: []`.

The calculations:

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

<h4>Orchestrator - <a href="src/main.py"><code>src/main.py</code></a></h4>

`Charging_Market(mesa.Model)` creates the agents (CPO, then PARKING, then BET) and in each time step (`dt`):

1. spawns the BET cohort of a new day at every 24 h boundary (multi-day runs only),
2. runs the stop planning for every BET without a plan that is driving or about to start (`bet_charging_planning_during_disposition`, `planning_time_before_start_threshold`). A failed solve is retried at most once per `charging_stop_replanning_frequency`,
3. steps all CPO agents (power distribution, queues, reservation schedules),
4. steps all PARKING agents (queues, reservation schedules),
5. steps all BET agents (driving, charging, resting, SOC, login and logout at charge points and parking spots),
6. writes the state logs to parquet at intervals (`data_storing_frequency`, `storing_frequency_model`).

**Multi-day runs.** `simulate_number_of_days` sets the number of daily cohorts. Every day uses the same `bet_list` with the start times shifted to that day. Cohorts overlap, because trucks of one day can still be driving on the next. Only the cohort of `log_day_index` is logged, and logging starts with that day, so earlier days serve as warm-up. The run stops as soon as every truck of the logged cohort has left the simulation. `enable_day_activity_logging` adds the `day_activity_log`, which counts the activities of all trucks alive during the logged day and not only those of the logged cohort (plot `day_activity_plot`).

**Reproducibility.** `model_seed` fixes the agent activation order and every random draw of the model. If it is unset, every run draws a new seed.

**Checks at startup.** The selected modules and the reservation timers are validated ([`src/utils/module_selection.py`](src/utils/module_selection.py)). An unknown module name or an inconsistent combination stops the run with a message.

**Summary.** At the end of a run, the console shows how many trucks arrived or got stuck, by cause (SOC, continuous driving time, daily driving time).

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

<h4>BET Agent - <a href="src/agents/bet_agent/"><code>src/agents/bet_agent/</code></a></h4>

A BET is composed of exchangeable modules, which are selected by name in the config (see [Adding your own module](#adding-your-own-module)):

| Module | Config key | Package |
|---|---|---|
| Behavior FSM (dispatcher + state handlers) | `bet_behavior_model` (picks which of the two station-request variants is attached; by default the planner's own) | [`behavior_model/`](src/agents/bet_agent/behavior_model/) |
| Plan supervision | - (always present) | [`plan_supervisor.py`](src/agents/bet_agent/plan_supervisor.py) |
| Charging-stop planning | `bet_planning_logic` | [`planning_model/planning_strategies/`](src/agents/bet_agent/planning_model/planning_strategies/) |
| Reservation negotiation | `bet_booking_logic` (adds a reservation system on top of planning) | [`reservation_model/`](src/agents/bet_agent/reservation_model/) |
| Movement / physics | `bet_vehicle_model` | [`src/models/vehicle/`](src/models/vehicle/) |

Settings that are the same for all trucks are parsed once into a [`BETConfig`](src/agents/bet_agent/bet_config.py). Route, payload, start time and vehicle profile are set per truck.

**Behavior model.** A state machine ([`behavior_model_base.py`](src/agents/bet_agent/behavior_model/behavior_model_base.py)) moves the truck through its activities:

`waiting_for_start → driving → driving_to_station → arrived_cpo/arrived_parking → prepare_charging → charging → resting_after_charging or parking_after_charging → prepare_driving → driving_from_station → driving`

In addition there are `queueing`, `queueing_for_parking`, `parking`, `idle`, the overnight variants of the charging and resting states, and the final states `arrived_depot`, `arrived_destination` and `stuck`. All 23 values are listed in the `BETActivity` enum in [`src/utils/enums.py`](src/utils/enums.py). The two built-in behavior models differ only in what happens on arrival at a station, see [Rule-Based Charging](#rule-based-charging).

**Plan supervision** ([`plan_supervisor.py`](src/agents/bet_agent/plan_supervisor.py)) connects planning and driving:

- **Planning trigger:** it calls the reservation controller or the planner and commits the first stop of the plan.
- **Recheck while driving** (every `charging_stop_replanning_frequency`): is the stop still reachable in SOC and time (checked below `soc_recharging_threshold`), have the published waiting time or price changed (skipped for a reserved stop), and is a held reservation still viable.
- **Rejection on arrival:** the truck queues at the station or drives on to another one.

**Stop planning.** A planning strategy implements `calc_charging_stops` ([`bet_planning_base.py`](src/agents/bet_agent/planning_model/bet_planning_base.py)) and returns the ordered stop list for the remaining tour. A tour simulator ([`bet_charging_reachability.py`](src/agents/bet_agent/planning_model/bet_charging_reachability.py), one per vehicle model) predicts for every station ahead the arrival time and SOC and the time, distance and SOC of both detour legs, up to `planning_time_horizon`. The strategies are described in [Charging Behavior](#charging-behavior-rule-based-vs-reservation).

**Reservation.** [`bet_reservation_controller.py`](src/agents/bet_agent/reservation_model/bet_reservation_controller.py) negotiates the stops of a plan with the stations, see [Reservation Framework](#reservation-framework). With `no_reservation`, the plan of the planner is used unchanged.

**Vehicle models** (`bet_vehicle_model`, code in [`src/models/vehicle/`](src/models/vehicle/)):

- `basic`: constant speed per route segment and a consumption per km that depends on the vehicle mass, with separate values for urban and highway speeds.
- `longitudinal`: longitudinal force model at constant speed per segment (air drag, rolling resistance, gradient, auxiliary consumers).
- `longitudinal_acc`: the longitudinal model with acceleration phases between the segment speeds, integrated at `vehicle_model_simulation_stepsize` with the acceleration distribution `data_bet_acceleration_distribution`. Implemented and selectable, but **not validated** yet.

For all three:

- Ferry segments (`no_road_driving`) advance on time and consume no energy.
- The detour legs to and from a station are driven as separate legs, at constant speed on flat terrain. They count towards the driving time and the energy consumption.
- The vehicle model returns a power demand and the battery model turns it into a change of SOC. Any `bet_vehicle_model` therefore runs with any `battery_model`.

<p align="center">
  <img src="docs/figures/driving_segments.svg" width="80%" alt="Segment-based driving over three time steps: speed, elevation and SOC over the route segments, the split of each time step into sub-steps at the segment boundaries, and a planned stop reached via separate detour legs." />
</p>

*Segment-based driving.* Every route segment has a constant speed and gradient. A time step is split into sub-steps at the segment boundaries, in which distance, driving time and SOC change are accumulated. A step ends early at a planned stop, which is reached and left via separate detour legs, and the rest of the step is carried over to the following activity ([SVG](docs/figures/driving_segments.svg)).

Each route segment $i$ has a length $\Delta s_i$, a driving time $\Delta \tau_i$ and an elevation difference $\Delta h_i$ from preprocessing, which give the segment speed and the road gradient:

$$v_i = \frac{\Delta s_i}{\Delta \tau_i}, \qquad \alpha_i = \arctan\left(\frac{\Delta h_i}{\Delta s_i}\right)$$

A segment can be shorter than the distance driven in one time step $\Delta t$, so a truck may pass several segments within a step. In sub-step $k$ the truck drives on its current segment towards the target position $s_\mathrm{target}$, which is the end of the segment, the planned stop or the destination, whichever comes first:

$$\Delta t_k = \min\left(\Delta t - \sum_{j \lt k} \Delta t_j,\ \frac{s_\mathrm{target} - s}{v_i}\right), \qquad \Delta s_k = v_i \, \Delta t_k$$

Position, the driving time for the HOS clocks and the SOC are updated after every sub-step, so each segment contributes with its own speed and gradient, and events inside a step (segment change, arrival at the stop) are resolved at their exact time.

<h4>CPO Agent - <a href="src/agents/cpo_agent/cpo_agent.py"><code>src/agents/cpo_agent/cpo_agent.py</code></a></h4>

A CPO manages one charging site:

- **Site layout.** At the start of every run, a facility model (`cpo_facility_model`) builds the charge points and parking spots of the site, see below.
- **Power distribution.** `cpo_energy_management` distributes the site power over the occupied charge points within the grid connection limit, see [Site power management](#physics-models).
- **Queues.** Separate first-come-first-served queues for CCS, MCS, LPC and the parking spots.
- **Reservations.** `cpo_booking_logic` selects the reservation controller for the charge points and `parking_lot_booking_logic` the one for the parking spots of the site, see [Reservation Framework](#reservation-framework) and [Behavioral Intelligence Levels](#behavioral-intelligence-levels).
- **Unreserved trucks at reservable charge points.** An unreserved truck gets a reservable charge point only if it is free of bookings for the whole planned stop of the truck, or for `reservation_duration_min` if no duration is known.
- **Waiting time estimate.** With `waiting_time_approximation`, the CPO publishes an estimated waiting time per charger type and for parking. It results from the current queue and the next reservation-free window of each charge point or spot. For parking, `cpo_informed_stops` selects whether the planned stop durations of the trucks on site are used or `pausing_time_full` is assumed for all of them.

Settings that are the same for all sites are parsed once into a [`CPOConfig`](src/agents/cpo_agent/cpo_config.py) (and a [`ParkingConfig`](src/agents/parking_agent/parking_config.py) for PARKING agents). Position, grid connection power, parking spots and existing chargers are set per site.

**Facility model `power_share`** ([`FacilityModelPowerShare`](src/agents/cpo_agent/facility_model/facility_model_power_share.py)):

- Sites with `status == 'operating'` keep the charger counts of the input data.
- All other sites are sized from their grid connection power (`site_power_max`). The shares `share_ccs_cp`/`share_mcs_cp`/`share_lpc_cp` split the power between the charger types. The charger powers (`ccs_power_max`/`mcs_power_max`/`lpc_power_max`), the oversupply factors (`share_charger_oversupply_ccs/mcs/lpc`) and the power factors (`power_factor_ccs/mcs/lpc`) then give the number of chargers.
- With `enable_fill_power_with_chargers`, whole chargers are fitted into the power budget of each type, and the power left over is pooled and spent on further chargers, highest charger power first. Without it, the count of each type is rounded up on its own, which can leave power unused or exceed the site limit.
- The reservability of each charge point is drawn from `share_hpc_with_reservability`/`share_lpc_with_reservability`.
- The parking spots come from the input data or the fallback values (`override_n_parking_spots`, `n_parking_spots`, `n_parking_spots_operating_cpo`). They are scaled by `parking_expansion_factor` and reduced by the LPC chargers if `lpc_chargers_at_parking_spots` is on.
- In a run with diesel trucks only, `transform_cp_to_parking` turns the charge points of all sites into parking spots, see [Configuration Reference](#configuration-reference).

<h4>PARKING Agent - <a href="src/agents/parking_agent/parking_agent.py"><code>src/agents/parking_agent/parking_agent.py</code></a></h4>

A stand-alone truck parking facility **without chargers**, e.g. a public rest area. PARKING agents are created from `parking_list` if `enable_parkings` is on. In each step, a parking facility assigns its free spots to the trucks in its queue (first come, first served). With `parking_booking_logic: 'reservation_time'`, reserved trucks are served first, and an unreserved truck only gets a spot that is free of bookings for its whole planned stay. Like a CPO, it can publish an estimated waiting time.

For a BET, the parking spots of a CPO and of a parking facility behave the same. Note that the config keys differ: `parking_booking_logic` applies to stand-alone parking facilities, `parking_lot_booking_logic` to the parking spots of a CPO.

</details>

---

<details>
<summary><h3 id="charging-behavior-rule-based-vs-reservation">Charging Behavior: Rule-Based vs. Reservation</h3></summary>

The `bet_booking_logic` config key selects whether the BET's charging-stop plan is executed ad-hoc (walk-up) or pre-negotiated via a reservation. Independently, `bet_planning_logic` selects **how the plan itself is built**.

<h4>Charging-stop planning strategies - <code>bet_planning_logic</code></h4>

Every strategy returns an **ordered stop plan for the remaining tour**: the stops in route order, each with its break type, charger type, duration, SOC target and both detour legs.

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

[`farthest_reachable`](src/agents/bet_agent/planning_model/planning_strategies/bet_planning_farthest_reachable.py) scans the reachable stations once and walks them in route order:

- **Skip rule.** Station *i* is skipped as long as station *i+1* is still reachable without stopping. The truck therefore stops at the last station from which the next one is out of reach.
- **Chargers.** A charging station is only skipped if another charger is still reachable above `soc_recharging_threshold`. Otherwise a truck with a full battery would pass all chargers and take its break where its driving time runs out, often at a parking lot without a charger.

Driving on to station $j$, with the mainline driving time $\tau_j$ and the arrival SOC $b_j$, counts as reachable if

$$c + \tau_j + \delta_j^\mathrm{in} \le C^\mathrm{max} - m, \qquad d + \tau_j + \delta_j^\mathrm{in} \le D^\mathrm{max} - m, \qquad b_j \ge b_\mathrm{min}$$

with the HOS reserve $m$ (`time_threshold_hos_risk`). At the first station that is not skipped, the feasible way of stopping with the lowest cost $g$ is taken.

The ways of stopping at a station:

- Offered are a daily rest (`full_rest`) and a full 45 min break (`onroute_full_break`), each with charging. A rest without charging is only offered where the truck cannot charge. Split breaks are not offered. Diesel trucks only rest.
- A way of stopping is feasible if the driving time clocks are within their limits on arrival (with the reserve `time_threshold_hos_risk`), the arrival SOC is above `soc_min` (and above `soc_exit`/`soc_destination` at an exit or depot), the next station stays reachable, and after a stop without charging a charger or the destination is still reachable.
- If less than `time_threshold_overnight_break` of the daily driving time is left on arrival, only the daily rest is offered.
- If nothing is feasible, the cheapest option that keeps the SOC above `soc_min` is taken.
- With `enable_extended_stops: True`, a stop may last longer than the regulatory break to reach its SOC target.

<h5>Heuristic</h5>

[`heuristic`](src/agents/bet_agent/planning_model/planning_strategies/bet_planning_heuristic.py) builds the plan one stop at a time. It rates the candidates for the next stop, takes the cheapest one, advances the state of the truck (position, SOC, driving time clocks, time) past that stop and repeats this until the destination or exit is reached. A candidate is a combination of a reachable station and a way of stopping there (break type including the split breaks, charger type, duration, SOC target). Candidates that violate the SOC or driving time limits are discarded. Unlike `farthest_reachable`, the heuristic can split the 45 min break and trade a later stop against waiting time, detour or price.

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

Cross-border tours are cut at the border of the simulation area. If the plan ended there, a truck would only have to reach the border above `soc_exit`, and the stations near the border would see few and short charging stops. The virtual corridor ([`src/utils/virtual_corridor.py`](src/utils/virtual_corridor.py)) therefore continues the plan abroad:

- Virtual stations without a capacity limit are assumed every `virtual_corridor_spacing_km` beyond the border.
- The tour is planned up to the foreign destination or up to `virtual_corridor_max_driving_time_h` of driving, whichever comes first.
- Only the plan changes. A virtual stop is never driven to, the truck still leaves the simulation at the border. `soc_exit` is not applied on these tours.
- Price and waiting time at a virtual station are set with `virtual_corridor_charging_price` and `virtual_corridor_waiting_time`.

`virtual_corridor_after_exit` switches the corridor on for leaving trucks. `virtual_corridor_before_entry` uses the same corridor to determine the SOC and driving time of entering trucks at the border, instead of the simpler estimate described under [Simulation inputs](#input-file-reference). Both built-in strategies support the corridor.

<h4 id="rule-based-charging">Rule-Based Charging (no reservation) - <code>bet_booking_logic: no_reservation</code></h4>

Trucks are served first come, first served. What happens on arrival depends on the behavior model (`bet_behavior_model`):

- **`choose_on_arrival`** (default of `farthest_reachable`): a free charge point of the preferred type is used at once. Otherwise the BET compares the charger types by estimated waiting time and price, and takes or queues for the cheapest type within `waiting_duration_max` and `charge_price_accept`. If no type qualifies, it drives on and replans (if `allow_charging_stop_replanning` is on).
- **`planned_charger`** (default of `heuristic`): the BET uses the charger type of its plan or queues for it. The plan already accounts for the waiting time and price of that charger, and the duration and SOC target of the stop depend on it.

Further options:

- `enable_replanning_during_queueing`: a BET that has queued longer than `waiting_duration_max` replans once and either stays or drives to a better station. If it is off (the checked-in value), the BET queues until it is served.
- After charging to its SOC target, the BET rests until its break is complete.
- `allow_reparking_after_charging`: the BET moves from the charge point to a free parking spot of the same site for the rest of its break. This requires that the charger type is enabled in `reparking_allowed_charger_types` and that more than `remaining_rest_time_threshold_reparking` of rest remains. The unused remainder of a reservation is released.

<h4 id="reservation-framework">Reservation Framework - <code>bet_booking_logic: reservation_simple</code></h4>

Code: [`BETReservationController`](src/agents/bet_agent/reservation_model/bet_reservation_controller.py) (BET side), [`ReservationControllerBasicTime`](src/agents/cpo_agent/scheduling_model/cpo_reservation_controller_time.py), [`ReservationControllerBasicPower`](src/agents/cpo_agent/scheduling_model/cpo_reservation_controller_power.py) and [`ParkingReservationController`](src/agents/parking_agent/scheduling_model/parking_reservation_controller.py) (station side).

With a reservation system, the BET negotiates the stops of its plan with the stations before it arrives:

1. **Plan.** The BET solves a stop plan for the remaining tour.
2. **Request offers.** For a charging stop, it asks the planned station and up to `reservation_max_alternative_stops` alternatives in the same time step. Each alternative comes from a new plan that excludes the stations already asked. A request names every acceptable charger type with its duration, energy and power. Requests are not binding.
3. **Wait for the answers.** A CPO usually answers at once. A CPO that schedules in batches answers later. The BET waits for all open answers together, for at most `reservation_yield_timer` minutes, and drives on meanwhile. Missing answers count as no offer.
4. **Choose.** All offers of all stations are compared by their total cost: energy, reservation price, and the driver time for the stop, the start delay and the detour. The cheapest offer is confirmed and all others are declined.
5. **Start time.** If the confirmed start differs from the requested arrival, the start of the tour is shifted within `start_time_flexibility`.
6. **Rest of the tour.** With `charge_stop_planning_tour: full_tour_planning`, the BET continues with the following stops, planned from its state after the booked stop (at most `max_tour_stops` stops). With `next_tour_stop`, it only books the next stop.
7. **Arrival.** A reserved BET enters the reserved queue of the CPO and bypasses the ad-hoc queue. If it arrives after its window has closed, it joins the ad-hoc queue.

Rules that apply throughout:

- A parking-only stop is reserved with the same protocol if `bet_parking_lot_reservation` is on. Otherwise the truck drives to it without a reservation.
- If the negotiation for a stop fails (no offer, no acceptable offer, or the slot was taken before the confirmation), the stop stays in the plan without a reservation and the truck queues on arrival.
- If a plan with confirmed reservations is discarded, the BET cancels them. The stations do not release bookings of trucks that do not show up.
- The BET names one duration per charger type, and a station only offers windows of exactly that length.

**CPO scheduling (`cpo_booking_logic: reservation_basic_time`).** Each charge point has a schedule of time slots of `time_split_reservation_schedule` minutes. For a request, the CPO searches free blocks of the requested duration within the `start_time_flexibility` of the truck. Charger types that the site does not allow for the break type are left out (`allow_hpc_overnight_chargers_cpo`, `allow_lpc_onroute_charger_cpo`). Up to `max_free_blocks_to_check_per_cp` blocks per charge point are priced and ranked by end time, distance to the requested arrival and price, and up to `max_reservable_candidates` per charger type are returned.

**Power guarantee (`cpo_booking_logic: reservation_basic_power`).** The time-based controller confirms the power the truck asked for. At a site with more installed charger power than grid connection power, this power may not be available, and the booked window is then too short for the planned charge. The power-based controller instead offers the power the site can provide over the window, and withdraws windows for which no power is left. During operation, the site serves the guaranteed power of reserved trucks first (see [Site power management](#physics-models)). The guarantee is a minimum and not a limit. Capacity is booked against the average power of a reservation, so simultaneous peaks can still exceed the site limit. The guarantees are then scaled down proportionally.

**Cost-aware reservation (`bet_booking_logic: reservation_cost_aware`).** The planner prices each charging stop twice, once unreserved (waiting cost, no reservation price) and once reserved (reservation price, no waiting cost), and the BET only reserves where this is cheaper. Only the `heuristic` strategy makes this choice per stop. With `farthest_reachable`, the option behaves like `reservation_simple`, which always reserves.

**Overstaying (`reservation_misuse_policy`).** A truck that overstays its reservation is never removed (`no_action`), removed at once (`remove_immediately`) or removed after the grace period `cpo_time_delay_reserved_bet_removal` (`remove_on_time`). Trucks on parking spots are never removed, since a resting truck cannot move without breaking its rest.

**Assignment of reserved trucks (`reservation_assignment_policy`).** `stick_to_schedule` assigns a charge point to the truck it was booked for. `longest_waiting` assigns it to the reserved truck that has waited longest for that charge point.

<h4>Reservation message protocol - <a href="src/models/charge_stop_planning/model_reservation_methods.py"><code>src/models/charge_stop_planning/model_reservation_methods.py</code></a></h4>

Messages exchanged for a charging reservation:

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

Parking spots are reserved with a simpler set of messages without charger type, power, energy and price: `ParkingReservationRequestMessage` (`time_start`, `duration_min`, `start_time_flexibility`, `max_candidates`) → `ParkingReservationResponseMessage` (`confirmed`, `alternatives[]` of `[spot_id, start_time, duration, available_window]`) → `ParkingReservationConfirmationMessage` / `ParkingReservationCancellationMessage`.

</details>

---

<details>
<summary><h3 id="physics-models">Physics Models</h3></summary>

<h4>Vehicle longitudinal model - <a href="src/models/vehicle/power_demand_longitudinal.py"><code>src/models/vehicle/power_demand_longitudinal.py</code></a></h4>

Computes total tractive force from aerodynamic drag (`c_w`, frontal area), rolling resistance (`c_rr`, grade-adjusted) and road-grade/gravity, then derives power demand (`force × velocity / efficiency_drivetrain` plus the auxiliary consumers `power_aux_consumers`) and hands it to the battery model for a power-limited discharge; if the battery cannot deliver the requested power, the traction power is reduced accordingly. Includes regenerative braking: a negative tractive force (downhill) feeds power back to the battery, scaled down near a full battery and near-zero speed. Parametrized per vehicle profile from [`config/vehicle/`](config/vehicle/) and the global constants `g_force`/`rho_air` (top of `config/model_parameters.yaml`).

<h4>Battery model - <a href="src/models/battery/battery_model.py"><code>src/models/battery/battery_model.py</code></a></h4>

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

`battery_model_nominal_voltage` is the checked-in value. Further notes:

- The SOC is counted in `battery_model_substeps` sub-steps per time step.
- The state of health (`soh_initial`) is constant during a run.
- The OCV and resistance curves of the cell are read from the CSV files named in [`config/battery/`](config/battery/) and scaled to the pack at startup.
- The discharge OCV curve currently reuses the charge OCV curve.

<h4>Site power management - <a href="src/agents/cpo_agent/csms/"><code>src/agents/cpo_agent/csms/</code></a></h4>

`cpo_energy_management: csms_simple` ([`CSMSSimple`](src/agents/cpo_agent/csms/csms_simple.py)) distributes the site power in every CPO step. The limit is the grid connection power (`site_power_max`, scaled by `CIS_expansion_factor`) minus the base load of the site. The power is assigned in two passes:

1. Every truck with an active reservation gets its guaranteed power. This pass only applies with `cpo_booking_logic: reservation_basic_power`.
2. The remaining power is shared among all occupied charge points, weighted by `power_share_ccs/mcs/lpc` and limited by the power of each charge point. Power that one charger type cannot use goes to the other types.

Without reservations, only the second pass applies. `csms_simple` is the only built-in strategy.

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

- Repeated runs get numbered file names (`_1`, `_2`, …), so earlier output is never overwritten.
- In a multi-day run, only the cohort of `log_day_index` is logged, starting with that day.
- `bet_state_log_columns` (optional) restricts the BET state log to the named columns, which saves memory and run time.
- At the end of a run, the console shows the number of arrived and stuck trucks by cause.

</details>

---

<details>
<summary><h3 id="input-file-reference">Input File Reference</h3></summary>

<h4>CPO (+ Parking) Preprocessing - <a href="preprocessing/model_initialization_cpo.py"><code>preprocessing/model_initialization_cpo.py</code></a></h4>

| File | Format | Config key | Required columns / content |
|---|---|---|---|
| Charging infrastructure | CSV | `data_charging_infrastructure` | `lon`, `lat` (WGS84), `station_id` (matched against the parking lot ids), `status` (`operating` or any other value), `netzanschlussleistung_2035_kva` (grid connection power in kVA), `ccs_min_400`, `mcs_min_1000`, `ccs_min_150` (existing CCS / MCS / LPC charge points) |
| Parking lots | DATEX II XML | `data_parking_lots` | Only read if `enable_parking_lots_cpo: true`. Every `parkingRecord` of type `InterUrbanParkingSite` with the attribute `id` and the elements `parkingLocation/pointByCoordinates/pointCoordinates/latitude`, `.../longitude` and `parkingNumberOfSpaces`. Matched to CPO sites by id (`station_id`) where possible. Unmatched lots become standalone `parking_list` rows |
| State borders | GeoJSON | `state_borders` | `ISO3166-2` (compared with `simulation_area_name`) and the geometry |

**Outputs**: `cpo_list` (parquet), and - if `enable_parkings: true` - `parking_list` (parquet).

<h4>BET Traffic Preprocessing - <a href="preprocessing/model_initialization_bet_traffic.py"><code>preprocessing/model_initialization_bet_traffic.py</code></a></h4>

Produces the filtered truck-flow CSV consumed by the BET initialization step. Must run before BET initialization.

| File | Format | Config key | Required columns |
|---|---|---|---|
| Raw HDV traffic matrix | CSV | `truck_traffic_simarea_input_file` | Origin region, destination region (NUTS3 codes), number of tours in total, loaded and unloaded. The column names are set with `traffic_flow_origin_region_col`/`..._destination_region_col`/`..._num_tours_total_col`/`..._num_tours_loaded_col`/`..._num_tours_unloaded_col` (defaults `origin_region`, `destination_region`, `num_tours_total`, `num_tours_loaded`, `num_tours_unloaded`). Optional, kept if present: `tour_idx`, `passes_simarea`, `origin_location_lon`, `origin_location_lat`, `destination_location_lon`, `destination_location_lat`, `distance_before_area_entry`, `distance_after_area_exit`, `route_length_in_area` |
| NUTS3 regions | GeoJSON | `nuts_regions` | `LEVL_CODE` (rows with level 3 are used), `NUTS_ID` (the region codes of the traffic matrix) and the geometry |
| State borders | GeoJSON | `state_borders` | `ISO3166-2` and the geometry |
| Road grid cache | Pickle | `road_grid_cache` (cell size `road_grid_size_m`) | Built on the first run if missing, used to sample routable origin/destination coordinates in each NUTS3 region |

**Output** (`truck_traffic_simarea_output_file`): CSV with one row per OD pair that crosses the simulation area, enriched with `passes_simarea`, origin/destination coordinates, `distance_before_area_entry`, `distance_after_area_exit`, `route_length_in_area`.

<h4>BET Preprocessing - <a href="preprocessing/model_initialization_bet.py"><code>preprocessing/model_initialization_bet.py</code></a></h4>

Requires the CPO parquet produced by CPO preprocessing (`cpo_list`) and the traffic CSV produced by BET traffic preprocessing. Both must run first.

| File | Format | Config key | Required columns / content |
|---|---|---|---|
| CPO roster | Parquet | `cpo_list` | `agent_id`, `location` (`[lon, lat]`) |
| Parking-lot roster | Parquet | `parking_list` | Only if `enable_parkings: true`. `agent_id`, `location` (`[lon, lat]`) |
| Truck traffic / tour data | CSV | `data_bet_population_initialization` | Output of the traffic preprocessing step. The first column is read as the index. `origin_region`, `destination_region`, `num_tours_total`, `num_tours_loaded`, `passes_simarea`, `origin_location_lon`, `origin_location_lat`, `destination_location_lon`, `destination_location_lat`, `distance_before_area_entry`, `distance_after_area_exit`, `route_length_in_area` (distances in m) |
| Departure time distribution | CSV | `data_bet_start_time_distribution` | `hour`, `p` (weight of the hour, normalized on reading) |
| Payload distribution | CSV | `data_bet_payload_distribution` | `Streckenlaenge` (distance band in km as text: `0 bis 50`, `51 bis 100`, ..., the last one `1001 und mehr`), `Entfernungsstufe` (integer id of the band), `Durchschnittliche Payload pro Lastfahrt [t]` (mean payload of a loaded tour in t) |
| Average velocity distribution | CSV | `data_bet_velocity_avg_distribution` | `interval_left`, `interval_right` (bounds of the tour-length bin in m), `avg_speed_kmh` |
| Acceleration distribution | CSV | `data_bet_acceleration_distribution` | The file must exist, its columns are not used in this step (see the simulation inputs below) |
| State borders | GeoJSON | `state_borders` | `ISO3166-2` and the geometry |
| NUTS3 regions | GeoJSON | `nuts_regions` | `LEVL_CODE` |

**Output**: `bet_list` (parquet), one row per truck with the columns `agent_id`, `start_time`, `origin_location`, `destination_location`, `distance_before_entry`, `distance_after_exit`, `route_segments`, `distance_to_destination`, `velocity_avg`, `payload`. In a multi-day run the same list is used for every day.

`route_segments` holds the routed tour with its stations:

- A segment is `[seg_idx, edge_id, cum_time_in, cum_time_out, cum_dist_in, cum_dist_out, elevation_in, elevation_out, no_road_driving, stations]`.
- An entry of `stations` is `[id, lat, lon, dist_along_route, time_along_route_s, fraction_on_segment, detour_time, detour_distance, type, detour_time_back, detour_distance_back]`. The stations of a segment are sorted by `dist_along_route`.

Processing details:

- **Detours.** For every station, two shortest-path trees are requested from GraphHopper (`/spt`), one towards the station and one back to the route, each limited to `cpo_max_detour_time` / `parking_max_detour_time`. A station becomes a stop option of a route if it can be reached from the route and the route from the station within this limit. The limit applies to each leg and not to the round trip. Both legs are stored separately, because the exit and the re-entry are usually different roads.
- **No detours.** `calculate_detour: false` stores zero detours, and the simulation skips the detour driving, so every station lies directly on the route. `calculate_detour_parking_lots` does the same for parking lots, in the preprocessing only.
- **Route alternatives.** With `multiple_route_alternatives = n`, GraphHopper returns up to n alternatives per tour. The one with the smallest maximum gap between consecutive charging stations is stored. The simulation cannot switch to another alternative later.
- **Excursions.** If a route leaves the simulation area mid-route for more than `max_intermediate_area_excursion_km`, it is cut to its longest stretch inside the area. The removed distance is added to `distance_before_entry` / `distance_after_exit`, which can therefore differ from the values of the traffic preprocessing.
- **Minimum distances.** Tours that cannot be routed or fall below `min_route_distance` / `min_route_distance_total` are replaced by new samples (up to 5 rounds), so the fleet still reaches its size. Ferry segments do not count towards `min_route_distance`.
- **Not part of `bet_list`:** the vehicle profile, the start SOC, the driving time before entry and the payload limit. They depend on the vehicle and are computed at the start of the simulation.

<h4>Simulation - <a href="src/main.py"><code>src/main.py</code></a></h4>

Agents receive all data through the orchestrator and do not read files directly. `src/main.py` loads the following roster files at startup:

| File | Format | Config key | Required columns / content |
|---|---|---|---|
| CPO roster | Parquet | `cpo_list` | `location`, `site_power_max`, `charging_power_max`, `eigenverbrauchskurve`, `n_queue_spots`, `n_parking_spots`, `additional_services`, `current_available_power_site`, `waiting_time_approx`, `status`, `charge_points` (existing `[CCS, MCS, LPC]` charge points). The agents are numbered by row order |
| Parking-lot roster (only if `enable_parkings`) | Parquet | `parking_list` | `location`, `n_parking_spots` |
| BET roster (all days) | Parquet | `bet_list` - reloaded and re-sampled/shifted for each additional day in multi-day runs, no separate next-day file needed | `agent_id`, `start_time`, `origin_location`, `destination_location`, `distance_before_entry`, `distance_after_exit`, `route_segments`, `distance_to_destination`, `velocity_avg`, `payload` (see the BET preprocessing output above) |
| C-rate curve | CSV | `data_battery_c_rate_curve` | Only for electric profiles. `soc` as first column, then the C-rate of `c_rate_derating: 'c_rate_is'` as second and the one of `'c_rate_2035'` as third column. The two C-rate columns are read by position |
| Acceleration distribution | CSV | `data_bet_acceleration_distribution` | Only with `bet_vehicle_model: 'longitudinal_acc'`. `speed_bin` (text `[low, high)`), `avg_acc_pos`, `avg_acc_neg` |
| OCV curve of the cell | CSV | `ocv_charge` in the battery profile | `soc` as first column, the cell OCV in V as second column (read by position). The discharge calculation uses the same curve, the file under `ocv_discharge` is not read |
| Internal resistance of the cell | CSV | `resistance_internal` in the battery profile | `soc` as first column, the charging resistance as second and the discharging resistance as third column (read by position) |

Vehicle and battery profiles:

- The profiles (`truck_profiles_path`, `battery_profiles_path`) are loaded for every entry of `vehicle_profile_shares` with a nonzero share.
- Each tour gets its vehicle profile once per `agent_id` (`vehicle_profile_assignment_seed`). The same tour therefore drives the same truck on every day.
- From the assigned profile, the simulation computes the payload limit (permissible mass minus empty mass minus battery mass), the consumption parameters of the `basic` vehicle model, and the state at area entry (see below).
- **Diesel trucks** have `powertrain_type: 'ice'` in their profile (e.g. `man_tgx`, the counterpart of `man_etgx`). They start with a SOC of 1, consume no battery energy and never charge, but follow the same driving time rules. Electric and diesel profiles can be mixed in one run.

**State at area entry** ([`calc_pre_route_stats`](src/utils/pre_route_stats.py)). For a truck that starts outside the simulation area, time and SOC at the border are estimated independently:

- **Time.** From the distance before entry and the driving time rules: a break after `driving_time_max_without_break` (reduced by `hos_margin_pre_route`), a daily rest after `driving_time_max_day` (reduced by `hos_margin_pre_route_overnight` on the last day), and a rest at the border if less than `time_threshold_overnight_break` of the daily driving time is left. The result does not depend on the vehicle, so a diesel truck and its electric counterpart enter the area at the same time.
- **SOC.** From the distance and the consumption, with recharging to `soc_goal_charging` each time `soc_min_pre_route` is reached. The trip starts at `soc_goal_charging_overnight` if `destination_charging_enabled` is on, otherwise at `soc_initial`. A day that follows a daily rest starts at `soc_goal_charging_overnight`.

With `virtual_corridor_before_entry`, a planner solve over the [virtual corridor](#charging-behavior-rule-based-vs-reservation) replaces this estimate.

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
| `data_storing_frequency` | `3500000` | Write the BET/CPO/PARKING state logs to disk once (steps since the last write × logged agents) reaches this value, i.e. roughly the number of rows per log file. Lower it to save memory. |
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
| `max_intermediate_area_excursion_km` | `200` | Max length [km] of a mid-route stretch outside the simulation area. Beyond it, the route is cut to its longest stretch inside the area. Origin and destination may still lie outside the area. |
| `payload_std_factor` | `0.5` | Standard deviation of the sampled payload as a factor of the mean payload. The payload is limited to the maximum payload of the vehicle at the start of the simulation, not in the preprocessing. |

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
| `calculate_detour` | `True` | `False` stores zero detours in `bet_list` **and** makes the simulation skip the detour driving, so every station lies directly on the route. |
| `calculate_detour_parking_lots` | `True` | Same for parking lots, preprocessing side only; at runtime parking detours follow `calculate_detour`. |
| `bet_initialization_enable_route_processing` | `True` | Enable route post-processing (detour/reachability precompute) during BET init. |

<h4>Vehicle modeling &amp; SOC thresholds</h4>

| Parameter | Default | Description |
|---|---|---|
| *(per vehicle profile)* `powertrain_type` | `'electric'` | Not a top-level key: set in each vehicle profile in [`config/vehicle/`](config/vehicle/) (`'electric'` or `'ice'`). The share of diesel trucks in a run follows from `vehicle_profile_shares`. Diesel trucks never charge and never occupy a charge point. |
| `transform_cp_to_parking` | `False` | Only applies if all trucks of the run are diesel trucks: the charge points of every CPO site become parking spots, so that a diesel baseline run has the same number of stop opportunities as the electric run. |
| `battery_model` | `'battery_model_nominal_voltage'` | `'battery_model_nominal_voltage'`, `'battery_model_c_rate'`, `'battery_model_ocv'` - see [Physics Models](#physics-models). |
| `c_rate_derating` | `'c_rate_is'` | Selects which C-rate-hull-curve column is used (alt: `'c_rate_2035'`). |
| `soc_initial` | `0.5` | SOC at the origin of a tour, only used with `destination_charging_enabled: False`. Otherwise the tour starts at `soc_goal_charging_overnight`. |
| `soc_min` | `0.025` | SOC floor every planner holds at a station (`feasibility_check`). |
| `soc_stuck` | `0.0` | SOC at or below which a BET is marked `stuck`. |
| `soc_recharging_threshold` | `0.25` | SOC below which recharging is considered necessary. `farthest_reachable` also uses it as the floor a *charger* must still be reachable above for a skip to be granted. |
| `soc_destination` / `soc_exit` | `0.5` / `0.5` | Min SOC required at depot arrival / simulation-area exit. |
| `soc_goal_charging` / `soc_goal_charging_overnight` | `0.9` / `0.98` | Target SOC for on-route vs. overnight charging sessions. |
| `soc_planning` | `0.95` | Planning-trigger reference SOC. |
| `soc_min_pre_route` | `0.20` | SOC at which a truck is assumed to recharge before it enters the simulation area (state at area entry). Kept above `soc_min`, so an entering BET has some margin left. |
| `destination_charging_enabled` | `True` | Enable charging at the destination/depot. Also sets the SOC at the origin of a tour (`soc_goal_charging_overnight` if `True`, else `soc_initial`). |
| `enable_extended_stops` | `True` | Allow a stop to run past the regulatory break duration to reach its SOC target. Recommended for `farthest_reachable`. |
| `soh_initial` | `1.0` | Initial state-of-health (not dynamically degraded during a run). |
| `charge_price_accept` | `[0.4, 0.5, 0.4]` | `[CCS, MCS, LPC]` max accepted price [€/kWh]. Also the fallback price a planner assumes when a station publishes none. |
| `waiting_duration_max` | `[0.5, 0.5, 1.0]` | `[CCS, MCS, LPC]` max accepted queue wait [h]. |
| `waiting_duration_max_parking` | `0.5` | Max accepted wait for a parking spot [h]. |
| `start_time_flexibility` | `[0.0, 0.0]` | `[negative_h, positive_h]` tour-start-time flexibility. |
| `consumption_parametrization` | `~` (null) | Override for consumption parametrization - null = derive from vehicle-profile fields and payload. |
| `labor_cost_driver_per_hour` | `27.0` | [€/h] Driver cost, used by the planners as the value of time for stop duration, detour and waiting. |

<h4>EU driving-time regulations</h4>

| Parameter | Default | Description |
|---|---|---|
| `driving_time_max_day` | `9` | Max driving time per day [h]. |
| `driving_time_max_without_break` | `4.5` | Max continuous driving before a mandatory break [h]. |
| `pausing_time_full` | `0.75` | Full compulsory break duration [h] (45 min). |
| `pausing_time_split_first` / `pausing_time_split_second` | `0.25` / `0.5` | Split-break parts [h] (15 min / 30 min). |
| `overnight_time_break_min` | `11` | Min overnight rest period [h] (reducible to 9h up to 3×/week). |
| `hos_margin_pre_route` | `0.25` (15 min) | [h] Margin subtracted from `driving_time_max_without_break` in the estimate of the state at area entry. |
| `hos_margin_pre_route_overnight` | `0.1667` (10 min) | [h] Margin subtracted from `driving_time_max_day` on the last day before area entry, so an entering BET has some driving time left. |

<h4>Time thresholds for the <code>farthest_reachable</code> planner and the pre-route timing model</h4>

These are model settings, not part of the EU driving-time regulations.

| Parameter | Default | Description |
|---|---|---|
| `time_threshold_hos_risk` | `0.33333` | [h] Reserve that `farthest_reachable` keeps on both driving time limits when it tests a stop, because the planned driving time is slightly shorter than the simulated one. Only used by `farthest_reachable`. |
| `time_threshold_overnight_break` | `1.0` | [h] Remaining daily driving time below which `farthest_reachable` only offers a daily rest at a stop. Also the threshold at which the estimate of the state at area entry inserts a daily rest. |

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
| `virtual_corridor_before_entry` | `True` | Determine the state of an entering truck at the border by a planner solve over the same corridor, instead of the estimate of the state at area entry (which stays the fallback). |
| `virtual_corridor_spacing_km` | `60.0` | [km] Spacing of the virtual stations. The first one lies a full spacing beyond the border. |
| `virtual_corridor_max_driving_time_h` | `~` (null) | [h] Cut the corridor after this much driving beyond the border. Null = `driving_time_max_without_break`. |
| `virtual_corridor_charging_price` | `[0.4, 0.4, 0.4]` | [€/kWh] Price at a virtual station, one value or `[CCS, MCS, LPC]`. Null = mean of the run's CPO prices per charger type. |
| `virtual_corridor_waiting_time` | `'mean'` | Expected wait at a virtual station per charger type: minutes (one value or `[CCS, MCS, LPC]`), `'mean'` (the real network's mean currently published wait) or `'p<0-100>'` (that percentile of the published waits). Null = `p75`. |
| `charge_stop_planning_tour` | `'next_tour_stop'` | `'next_tour_stop'` executes the first stop of the plan and solves a new plan after every stop. `'full_tour_planning'` keeps the plan and follows it stop by stop (with a reservation system, the whole tour is negotiated in one pass). |
| `max_tour_stops` | `64` *(not in the YAML; code default)* | Max number of stops in one plan. |
| `charger_plugging_in_time` / `charger_plugging_out_time` | `180` / `120` | Seconds to plug in / unplug. |
| `reservation_start_buffer` / `reservation_duration_buffer` | `0.0` / `0.0` | Safety-margin minutes added to ETA / reservation duration. |
| `reservation_yield_timer` | `10.0` | [min] Max time the BET waits for the offers of CPOs that schedule in batches. CPOs that have not answered by then count as "no offer". Must be at least `time_collect_reservations` for such a CPO controller (`'reservation_optimized'`). |
| `reservation_max_alternative_stops` | `2` | Number of **additional** candidate plans whose stations are asked for offers before booking (see [Reservation Framework](#reservation-framework)). `0` asks only the planned station. |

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
| `power_factor_ccs/mcs/lpc` | `0.99` each | Power factors used when deriving CP counts. |
| `share_mcs_cp` / `share_ccs_cp` / `share_lpc_cp` | `0.80` / `0.05` / `0.15` | Charge-point type mix per site (used unless `status == 'operating'`). |
| `share_charger_oversupply_ccs/mcs/lpc` | `1.0` each | Oversupply factor: # CPs relative to `site_power / power_max`. |
| `enable_fill_power_with_chargers` | `True` | Size the chargers of non-`'operating'` sites by fitting whole chargers into the power budget of each type and spending the pooled leftover power on further chargers, highest power first. `False` rounds up the count of each type on its own. |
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
| `time_collect_reservations` | `5.0` *(not in the YAML; code default)* | [min] Collection window of the batch-scheduling CPO controller `'reservation_optimized'`, which is still a stub. |
| `cpo_booking_logic` | `'no_reservation'` | `'no_reservation'`, `'reservation_basic_time'`, `'reservation_basic_power'` (implemented); `'reservation_optimized'` (stub) - see [Behavioral Intelligence Levels](#behavioral-intelligence-levels). |
| `parking_lot_booking_logic` | `'no_reservation'` | CPO-hosted parking reservation mode: `'no_reservation'`, `'reservation_time'` (distinct key from the standalone-parking `parking_booking_logic`). Parking spots are reserved with the same protocol as charge points. |
| `cpo_energy_management` | `'csms_simple'` | `'csms_simple'` (only built-in strategy) - see [Physics Models](#physics-models). |
| `cpo_facility_model` | `'power_share'` | Model that builds the charge points and parking spots of each CPO site. `'power_share'` is the only built-in value. |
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
| `truck_traffic_simarea_input_file` / `truck_traffic_simarea_output_file` | Raw HDV traffic matrix read by the traffic preprocessing / filtered truck-flow CSV it writes. `traffic_flow_origin_region_col`, `..._destination_region_col`, `..._num_tours_total_col`, `..._num_tours_loaded_col` and `..._num_tours_unloaded_col` name the input file's columns. |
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

<h4>Vehicle profiles - <a href="config/vehicle/"><code>config/vehicle/</code></a></h4>

| Profile key | Vehicle | Powertrain | Charging power `[CCS, MCS, LPC]` [kW] | Battery |
|---|---|---|---|---|
| [`man_etgx`](config/vehicle/man_etgx.yaml) | MAN eTGX | `electric` | `[400.0, 1000.0, 150.0]` | `battery_energy_netto: 480` kWh, 6 packs, `battery_cell_type: "NMC_4680"` |
| [`man_tgx`](config/vehicle/man_tgx.yaml) | MAN TGX (diesel baseline for `man_etgx`) | `ice` | *(set, never used)* | none (`battery_cell_type: "none"`, 0 packs - a zero-mass stub) |

To add a vehicle, copy `man_etgx.yaml` and adapt it. A profile holds the dimensions, the air drag and rolling resistance coefficients (`c_w`, `c_rr`), the masses, the efficiencies, the motor and auxiliary power, `velocity_max`, `charging_power_max`, the `powertrain_type`, the battery (`battery_energy_netto`, `number_battery_packs`, `battery_cell_type`) and the consumption coefficients of the `basic` model (`consumption_zero_mass`, `consumption_slope_mass`, `consumption_urban_factor`). Most fields have no default, and a missing one raises a `KeyError` at startup. The mass of the battery pack is added to the empty mass and reduces the maximum payload.

<h4>Battery cell profiles - <a href="config/battery/"><code>config/battery/</code></a></h4>

| Profile key | Chemistry | Cell capacity [Ah] | Cell voltage nom [V] |
|---|---|---|---|
| [`NMC_4680`](config/battery/NMC_4680.yaml) | NMC (Tesla 4680, per Ank et al. 2023) | `22.078` | `3.7` |

Each YAML names the CSV tables for the OCV and the internal resistance of the cell ([`data/illustrative_example/battery_properties/`](data/illustrative_example/battery_properties/)). At startup, the cell data is scaled to the pack (`n_cell_serial × n_cell_parallel × n_battery_packs`) and limited to the usable SOC window. To add a cell, add a YAML with the same fields and set `battery_cell_type` of the vehicle profile to its file name. The diesel profiles use `battery_cell_type: "none"`, which gives a pack without mass.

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

<h4>CPO booking intelligence - <code>cpo_booking_logic</code></h4>

| Value | Class | Status |
|---|---|---|
| `no_reservation` | - | First come, first served. |
| `reservation_basic_time` | [`ReservationControllerBasicTime`](src/agents/cpo_agent/scheduling_model/cpo_reservation_controller_time.py) | **Implemented.** Books a charge point for a time window and confirms the power the truck asked for. |
| `reservation_basic_power` | [`ReservationControllerBasicPower`](src/agents/cpo_agent/scheduling_model/cpo_reservation_controller_power.py) | **Implemented.** Offers the power the site can provide over the window and guarantees it during operation. Use it for sites with more installed charger power than grid connection power. |
| `reservation_optimized` | [`ReservationControllerOptimized`](src/agents/cpo_agent/scheduling_model/cpo_reservation_controller_optimizer.py) | **Stub, not implemented.** A run with this value stops at the first CPO step with a `NotImplementedError`. Implement `manage_reservation` and `process_batch_if_ready` to add a controller that schedules in batches. The BET side already supports such a controller. |

Both implemented controllers are described in the [Reservation Framework](#reservation-framework).

<h4>Parking booking intelligence - <code>parking_booking_logic</code>, <code>parking_lot_booking_logic</code></h4>

`parking_booking_logic` applies to stand-alone parking facilities, `parking_lot_booking_logic` to the parking spots of a CPO. Both take the same values:

| Value | Description |
|---|---|
| `no_reservation` | First-come-first-served queue only. |
| `reservation_time` | Time-slot scheduling via [`ParkingReservationController`](src/agents/parking_agent/scheduling_model/parking_reservation_controller.py). No truck is removed from a spot. An unreserved truck only gets a spot that is free of bookings for its whole planned stay. |

<h4>CPO reservation type - <code>cpo_reservation_type</code></h4>

| Value | Description |
|---|---|
| `adhoc_only` | All charge points are walk-up only. |
| `reservation_only` | All charge points require a prior reservation. |
| `adhoc_and_reservation` | The shares `share_hpc_with_reservability`/`share_lpc_with_reservability` of the charge points can be reserved, the rest is walk-up only. |

<h4>CPO energy management - <code>cpo_energy_management</code></h4>

| Value | Class | Behavior |
|---|---|---|
| `csms_simple` | [`CSMSSimple`](src/agents/cpo_agent/csms/csms_simple.py) | Guaranteed power of reserved trucks first, then weighted sharing of the remaining site power, see [Site power management](#physics-models). |

<h4>CPO facility model - <code>cpo_facility_model</code></h4>

| Value | Class | Behavior |
|---|---|---|
| `power_share` | [`FacilityModelPowerShare`](src/agents/cpo_agent/facility_model/facility_model_power_share.py) | `'operating'` sites keep their charger counts, all others are sized from `site_power_max` and the `share_*_cp` keys, see [CPO Agent](#simulation-architecture). |

A charge point power that differs from `ccs_power_max`/`mcs_power_max`/`lpc_power_max` of its type is not supported: the power distribution limits every charge point to the configured power of its type, and the planners assume that power for every station.

New values for all keys of this section are added as described in [Adding your own module](#adding-your-own-module).

</details>
