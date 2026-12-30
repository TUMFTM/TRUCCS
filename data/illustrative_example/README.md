# Illustrative example

This guide takes you from a fresh clone to the figures of the illustrative example in the SoftwareX paper on TRUCCS. In the example, 15 % of the long-haul truck trips in Germany (20,076 trips per day) are electrified and simulated for three days. The scenarios differ in stop planning strategy, communication level, vehicle model and battery size.

The steps are:

1. [Install TRUCCS](#1-install-truccs)
2. [Get the data](#2-get-the-data)
3. [Run a quick test](#3-run-a-quick-test)
4. [Run the scenarios of the paper](#4-run-the-scenarios-of-the-paper)
5. [Reproduce the figures](#5-reproduce-the-figures)

Further sections describe [the output](#6-where-the-output-is-stored), [the data and its sources](#7-what-the-data-is-and-where-it-comes-from), [the preprocessing](#8-repeat-the-preprocessing-optional) and [common problems](#9-troubleshooting).

**What you need**

- Python 3.12 or newer
- About 2 GB of disk space for the data and several GB for the output of the full scenarios
- At least 20 GB of memory.
- No GraphHopper instance. GraphHopper is only used by the preprocessing, and the data already contains the preprocessed agent lists.

Run every command from the repository root, the folder that contains `pyproject.toml`. The commands are written for a Linux or macOS shell. On Windows, we recommend to use WSL.

## 1. Install TRUCCS

Clone the repository and install the package with its dependencies into a virtual environment:

```bash
git clone https://github.com/TUMFTM/TRUCCS.git
```

```bash
cd TRUCCS
```

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -e .
```

The dependencies are pinned in `pyproject.toml`.

## 2. Get the data

The data is published on Zenodo: <https://doi.org/10.5281/zenodo.25795782>. None of it is part of the repository. Of this folder, only this README is tracked in git, so all subfolders, including `battery_properties/`, come from the archive.

1. Download the archive `truccs_illustrative_example.zip` (about 1.2 GB) from the Zenodo record, or from the command line:

   ```bash
   curl -L -o truccs_illustrative_example.zip "https://zenodo.org/records/25795782/files/truccs_illustrative_example.zip?download=1"
   ```

2. Extract it into `data/illustrative_example/`:

   ```bash
   unzip truccs_illustrative_example.zip -d data/illustrative_example
   ```

3. Check that the three agent lists are in place:

   ```bash
   ls data/illustrative_example/initialization
   ```

   The command must list `bet_list_015.parquet`, `cpo_list_015.parquet` and `parking_list_015.parquet`. If the archive created one extra top-level folder, move the contents of that folder up one level.

The folder then looks like this:

```text
data/illustrative_example/
├── README.md
├── initialization/               # preprocessed agent lists, read by the simulation
│   ├── bet_list_015.parquet
│   ├── cpo_list_015.parquet
│   └── parking_list_015.parquet
├── battery_properties/           # cell data and charging curve, read by the battery models
│   ├── NMC_4680_OCV_charge.csv
│   ├── NMC_4680_OCV_discharge.csv
│   ├── NMC_4680_resistance.csv
│   └── c_rate_charging_curve.csv
├── population/                   # truck traffic (preprocessing only)
│   ├── ve7_2010_2023.csv
│   ├── hdv_interconnection_traffic_data_europe_2023.csv
│   └── truck_flows/truck_flows_germany.csv
├── population_characteristics/   # distributions the trips are sampled from (preprocessing only)
│   ├── bet_start_time_distribution_balke.csv
│   ├── payload_distribution.csv
│   ├── vehicle_avg_velocities.csv
│   └── vehicle_acceleration_profile.csv
└── road_network/                 # sites, parking facilities and simulation area (preprocessing only)
    ├── hdv_charging_infrastructure_germany_2035.csv
    ├── public_parking_sites_hdv_germany_20260607.xml
    └── border_germany_states.geojson
```

The paths in [`config/model_parameters.yaml`](../../config/model_parameters.yaml) and [`config/battery/NMC_4680.yaml`](../../config/battery/NMC_4680.yaml) already point to these files, so you do not need to change any path. The vehicle profiles ([`config/vehicle/`](../../config/vehicle/)) and the battery profile ([`config/battery/`](../../config/battery/)) are part of the repository.

## 3. Run a quick test

Before you start the full scenarios, check the setup with a small fleet. Open [`config/model_parameters.yaml`](../../config/model_parameters.yaml) and change

```yaml
n_bet: ~
```

to

```yaml
n_bet: 1000
```

Then start a single run:

```bash
python src/main.py --config config/model_parameters.yaml
```

The run simulates a random subset of 1,000 trips per day for three days. A progress bar shows the simulated time steps. The run has worked if `output/` contains `bet_state_log*.parquet`, `cpo_state_log*.parquet` and `model_log*.parquet`.

Set `n_bet` back to `~` afterwards. The scenarios of the paper use the full fleet.

## 4. Run the scenarios of the paper

The scenarios are defined in [`config/scenarios/batch_parameters_software_x.yaml`](../../config/scenarios/batch_parameters_software_x.yaml). Each entry overrides some parameters of the base configuration `config/model_parameters.yaml`. The batch script numbers the runs in the order of the file:

| Run | Vehicles | Stop planning | Communication | Vehicle model | Battery | Used in the paper |
|---|---|---|---|---|---|---|
| 0 | Diesel | farthest reachable | none | – | – | baseline for run 4 |
| 1 | Diesel | heuristic | none | – | – | baseline for run 7 |
| 2 | Diesel | farthest reachable | waiting times | – | – | baseline for runs 5, 6 |
| 3 | Diesel | heuristic | waiting times | – | – | baseline for runs 8–11 |
| 4 | Electric | farthest reachable | none | basic | 480 kWh | Fig. 5 |
| 5 | Electric | farthest reachable | waiting times | basic | 480 kWh | Fig. 5 |
| 6 | Electric | farthest reachable | waiting times + reservation | basic | 480 kWh | Fig. 5 |
| 7 | Electric | heuristic | none | basic | 480 kWh | Fig. 5 |
| 8 | Electric | heuristic | waiting times | basic | 480 kWh | Fig. 4, 5, 6 |
| 9 | Electric | heuristic | waiting times | longitudinal | 480 kWh | Fig. 6 (II), bottom |
| 10 | Electric | heuristic | waiting times | basic | 320 kWh | Fig. 5 |
| 11 | Electric | heuristic | waiting times | basic | 640 kWh | Fig. 5 |

The diesel runs do not charge, but they follow the same driving time rules. They are needed to compute the relative trip time loss of each electric run.

### All scenarios

```bash
python scripts/run_batch_simulation_local.py \
  --base-config config/model_parameters.yaml \
  --param-file config/scenarios/batch_parameters_software_x.yaml \
  --input-dir data/illustrative_example/initialization \
  --output-root output/software_x \
  --workers 2
```

`--workers` sets how many scenarios run at the same time. Each worker runs a complete simulation, so choose a value that fits your memory. Each scenario writes its results to `output/software_x/<run>/`.

### A single scenario

To run one scenario, copy its parameters from the batch file into `config/model_parameters.yaml` and start:

```bash
python src/main.py --config config/model_parameters.yaml
```

Without changes, the base configuration is run 8 (electric trucks, heuristic planning, waiting times, basic vehicle model, 480 kWh). A single run writes its results directly into `output/`.

### Reproducibility

The sampled trips and the assignment of vehicle profiles are fixed by seeds (`bet_list_sample_seed`, `vehicle_profile_assignment_seed`), so every run simulates the same trucks. The order in which agents act within a time step is random unless you set `model_seed`. Results can therefore differ slightly from the paper and between two runs of the same scenario.

## 5. Reproduce the figures

The postprocessing is set up in [`postprocessing/postprocessing_parameters.yaml`](../../postprocessing/postprocessing_parameters.yaml). `calculations:` lists the key figures to compute, and `plot:` selects one plot per call. `--output-folder` overrides the folder given in that file. The script makes the plot first and then runs the calculations. So run the calculations before the batch plots that need them.

**Step 1: calculations for all runs.** Keep `plot: ~` and run:

```bash
python postprocessing/postprocessing_main.py \
  --config config/model_parameters.yaml \
  --postprocessing-config postprocessing/postprocessing_parameters.yaml \
  --output-folder output/software_x
```

This writes one CSV per calculation into `output/software_x/`, with one row per run.

**Step 2: Fig. 5, aggregated fleet results.** Set `calculations: []` and run the same command once for each of these plots:

| `plot:` | Panel |
|---|---|
| `plot_relative_trip_time_loss_bar` | (a) relative trip time loss |
| `plot_cpo_utilization_bar` | (b) charger utilization |
| `plot_bet_stop_stats_bar` | (c) total time spent at stops |

The scenarios, labels and colors of the bars are set in `groups_to_include`.

**Step 3: Fig. 4 and Fig. 6, single-run plots.** These plots read one run folder. Keep `calculations: []` and point `--output-folder` at that run:

| `plot:` | `--output-folder` | Figure |
|---|---|---|
| `bet_activity_plot` | `output/software_x/8` | Fig. 4, activity of the population |
| `plot_bet_tour_profiles` | `output/software_x/8` | Fig. 6 (I) and (II) top, truck `30943` (`tour_profiles_agent_ids`) |
| `plot_bet_tour_profiles` | `output/software_x/9` | Fig. 6 (II) bottom, the same truck with the longitudinal vehicle model |
| `plot_cpo_profiles` | `output/software_x/8` | Fig. 6 (III), charging site |

For panel (II), limit the time axis to the first charging stop with `tour_profiles_x_limits`. Single-run plots are saved into the run folder they read.

The plots of the quick test differ from the paper, and truck `30943` of Fig. 6 may not be part of the 1,000 sampled trips.

## 6. Where the output is stored

The simulation and the postprocessing do not write anything into `data/illustrative_example/`.

```text
output/software_x/
├── 0/ ... 11/                         # one folder per scenario of the batch file
│   ├── config_run.yaml                # the full configuration of the run
│   ├── man_etgx.yaml, man_tgx.yaml    # vehicle profiles of the run
│   ├── bet_state_log*.parquet         # trucks, per time step
│   ├── cpo_state_log*.parquet         # charging sites, per time step
│   ├── parking_state_log*.parquet     # parking facilities, per time step
│   ├── *_property_log.parquet         # static properties of the agents
│   ├── model_log*.parquet, day_activity_log*.parquet
│   ├── *.csv                          # per-run results of the postprocessing
│   └── *.pdf, *.svg                   # single-run plots
├── *.csv                              # one result table per calculation, one row per run
└── *.pdf, *.svg                       # batch plots
```

Only trucks that start on day 2 (`log_day_index: 2`) are logged and evaluated. A run with the full fleet needs several GB of disk space.

## 7. What the data is and where it comes from

The simulation reads only the files in `initialization/` and `battery_properties/`. The other files are the inputs the agent lists were built from. They are read only if you repeat the preprocessing.

| File | Content | Used by | Config key |
|---|---|---|---|
| `initialization/bet_list_015.parquet` | 20,076 truck trips per day (15 % of 133,835) with departure time, payload, average speed, routed segments and the sites reachable along the route | simulation | `bet_list` |
| `initialization/cpo_list_015.parquet` | 420 charging sites with location, grid connection power and parking spots | simulation, BET preprocessing | `cpo_list` |
| `initialization/parking_list_015.parquet` | 1,442 stand-alone parking facilities | simulation, BET preprocessing | `parking_list` |
| `battery_properties/NMC_4680_*.csv` | Open-circuit voltage and internal resistance of the cell over the SOC | simulation (voltage-based battery models) | `ocv_charge`, `ocv_discharge`, `resistance_internal` in `config/battery/NMC_4680.yaml` |
| `battery_properties/c_rate_charging_curve.csv` | Charging rate limit over the SOC | simulation, with `battery_model: battery_model_c_rate` | `data_battery_c_rate_curve` |
| `population/ve7_2010_2023.csv` | Original table of truck trips between regions, 2010 to 2023 | source of the file below, not read by the code | – |
| `population/hdv_interconnection_traffic_data_europe_2023.csv` | Truck flows between NUTS-3 regions | traffic preprocessing | `truck_traffic_simarea_input_file` |
| `population/truck_flows/truck_flows_germany.csv` | The flows that touch Germany, with routed distances before, inside and after the simulation area | BET preprocessing (output of the traffic preprocessing) | `data_bet_population_initialization` |
| `population_characteristics/bet_start_time_distribution_balke.csv` | Departure time distribution | BET preprocessing | `data_bet_start_time_distribution` |
| `population_characteristics/payload_distribution.csv` | Payload by distance class | BET preprocessing | `data_bet_payload_distribution` |
| `population_characteristics/vehicle_avg_velocities.csv` | Average speed by trip distance | BET preprocessing | `data_bet_velocity_avg_distribution` |
| `population_characteristics/vehicle_acceleration_profile.csv` | Acceleration distribution of the vehicle profiles | BET preprocessing | `data_bet_acceleration_distribution` |
| `road_network/hdv_charging_infrastructure_germany_2035.csv` | Charging site locations and grid connection power | CPO preprocessing | `data_charging_infrastructure` |
| `road_network/public_parking_sites_hdv_germany_20260607.xml` | Public truck parking facilities (DATEX II) | CPO preprocessing | `data_parking_lots` |
| `road_network/border_germany_states.geojson` | Border of the simulation area | all preprocessing steps | `state_borders` |
| `road_network/NUTS_RG_01M_2021_4326.geojson` | NUTS regions, used to place origins and destinations. Not part of the archive, see [section 8](#8-repeat-the-preprocessing-optional) | traffic and BET preprocessing | `nuts_regions` |

### Sources and licences

The data combines work of the authors with data from third parties, and the licence differs per file. The README of the [Zenodo record](https://doi.org/10.5281/zenodo.25795782) lists the source, the changes and the licence of every file. In short:

| Data | Source | Licence or terms |
|---|---|---|
| Routed truck trips, truck flows through Germany, state borders | © OpenStreetMap contributors, routed with GraphHopper | [ODbL 1.0](https://www.openstreetmap.org/copyright) |
| Truck flows between regions, payload by distance class | Kraftfahrt-Bundesamt (KBA), doi: 10.25525/kba-asfrdown.ve7d31verzeit.2023.1 and doi: 10.25525/kba-asfrdown.vd1b.2023.1 | [Data licence Germany – attribution – version 2.0](https://www.govdata.de/dl-de/by-2-0) |
| Parking facilities | Toll Collect GmbH, via [Mobilithek](https://mobilithek.info/offers/961295989721686016) | [Toll Collect terms of use](https://company.toll-collect.de/go/sid-agb-lb) |
| Charging sites | Compiled by the authors from the site list of NOW GmbH (as of 2026-03-18), locations partly adapted | Source: © NOW GmbH / 2026-03-18 |
| Cell data | Ank et al. (2023), doi: 10.14459/2023mp1725661 | CC BY 4.0 |
| Departure times | Balke et al. (2024), doi: 10.3390/wevj15010032 | CC BY 4.0 |
| Average speed and acceleration | DT-CARGO, Balke and Adenaw (2023), doi: 10.1016/j.dib.2023.109246 | CC BY 4.0 |
| Charging rate limit | Authors | CC BY 4.0 |
| NUTS regions (not in the archive) | Eurostat GISCO, © EuroGeographics for the administrative boundaries | non-commercial use only |

## 8. Repeat the preprocessing (optional)

You do not need this step to run the example. It rebuilds the agent lists in `initialization/` from the raw data with the three preprocessing scripts described in the [main README](../../README.md#workflow).

1. Start a GraphHopper instance with an OpenStreetMap extract of the simulation area and set `graphhopper_url` in `config/model_parameters.yaml`. The main README describes the setup.
2. Download the NUTS regions from Eurostat. They are not part of the archive, because their terms of use do not cover redistribution:

   ```bash
   curl -o data/illustrative_example/road_network/NUTS_RG_01M_2021_4326.geojson https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_01M_2021_4326.geojson
   ```

3. Run the three preprocessing scripts in the order given in the main README.

The preprocessing overwrites the files in `initialization/` and `population/truck_flows/`. The first run creates the road grid cache `road_network/nuts3_road_grids_europe.pkl`. Routing results depend on the OpenStreetMap extract and the GraphHopper version, so a rebuilt population can differ from the one on Zenodo.

## 9. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `FileNotFoundError` for a file in `data/illustrative_example/` | The archive was extracted into the wrong folder or into an extra subfolder. Compare your folder with the tree in [section 2](#2-get-the-data). |
| `ModuleNotFoundError` | The virtual environment is not active, or `pip install -e .` was not run in it. |
| The batch run stops or the computer starts swapping | Too many scenarios run at once. Lower `--workers`. |
| A batch plot fails because a CSV is missing | The calculations were not run yet. Run step 1 of [section 5](#5-reproduce-the-figures) first. |
| The truck of Fig. 6 is not found | The run used a reduced fleet (`n_bet`). Run the full fleet with `n_bet: ~`. |
| Preprocessing fails with a connection error | No GraphHopper instance is reachable at `graphhopper_url`. This only affects the preprocessing. |
