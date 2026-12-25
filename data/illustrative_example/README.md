# Illustrative example

This folder holds the input data for the illustrative example in the SoftwareX paper on TRUCCS. In the example, 15 % of the long-haul truck trips in Germany (20,076 trips per day) are electrified and simulated for three days. The scenarios differ in stop planning strategy, communication level, vehicle model and battery size.

The data is not part of the repository. It is published on Zenodo. You need to download it and extract it into this folder before you can run the example. All steps below are run from the repository root (the folder that contains `pyproject.toml`).

## 1. Install TRUCCS

You need Python 3.12 or newer. Install the package and its dependencies:

```bash
pip install -e .
```

You do **not** need a GraphHopper instance for the example. GraphHopper is only used by the preprocessing, and the data on Zenodo already contains the preprocessed agent lists.

## 2. Get the data

1. Download the archive from Zenodo: `<ZENODO-URL>`
2. Extract it into `data/illustrative_example/`:

   ```bash
   unzip <ARCHIVE>.zip -d data/illustrative_example
   ```

3. Check that the subfolders sit directly next to this README, as shown below. If the archive contains one top-level folder, move the contents of that folder up one level.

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
├── environment/
│   └── real_world_delay_factors.csv
├── population/                   # truck traffic (preprocessing only)
│   ├── hdv_interconnection_traffic_data_europe_2023.csv
│   └── truck_flows/truck_flows_germany.csv
├── population_characteristics/   # distributions the trips are sampled from (preprocessing only)
│   ├── bet_start_time_distribution_balke.csv
│   ├── payload_distribution.csv
│   ├── vehicle_avg_velocities.csv
│   └── vehicle_acceleration_profile.csv
└── road_network/                 # sites, parking facilities and regions (preprocessing only)
    ├── hdv_charging_infrastructure_germany_2035.csv
    ├── public_parking_sites_hdv_germany_20260607.xml
    ├── border_germany_states.geojson
    └── NUTS_RG_01M_2021_4326.geojson
```

The paths in [`config/model_parameters.yaml`](../../config/model_parameters.yaml) and [`config/battery/NMC_4680.yaml`](../../config/battery/NMC_4680.yaml) already point to these files, so you do not need to change any path. The vehicle profiles ([`config/vehicle/`](../../config/vehicle/)) and the battery profile ([`config/battery/`](../../config/battery/)) are part of the repository.

## 3. What the data is and where it is used

The simulation reads only the files in `initialization/`, `battery_properties/` and `environment/`. The other files are the raw inputs the agent lists were built from. They are read only if you repeat the preprocessing.

| File | Content | Used by | Config key |
|---|---|---|---|
| `initialization/bet_list_015.parquet` | 20,076 truck trips per day (15 % of 133,835) with departure time, payload, average speed, routed segments and the sites reachable along the route | simulation | `bet_list` |
| `initialization/cpo_list_015.parquet` | 420 charging sites with location, grid connection power and parking spots | simulation, BET preprocessing | `cpo_list` |
| `initialization/parking_list_015.parquet` | 1,442 stand-alone parking facilities | simulation, BET preprocessing | `parking_list` |
| `battery_properties/NMC_4680_*.csv` | Open-circuit voltage and internal resistance of the cell over the SOC | simulation (voltage-based battery models) | `ocv_charge`, `ocv_discharge`, `resistance_internal` in `config/battery/NMC_4680.yaml` |
| `battery_properties/c_rate_charging_curve.csv` | Charging rate limit over the SOC | simulation, with `battery_model: battery_model_c_rate` | `data_battery_c_rate_curve` |
| `environment/real_world_delay_factors.csv` | Delay factors by trip distance | simulation, only with `real_world_delay: True` (off in the example) | `real_world_delay_data_path` |
| `population/hdv_interconnection_traffic_data_europe_2023.csv` | Truck flows between NUTS-3 regions | traffic preprocessing | `truck_traffic_simarea_input_file` |
| `population/truck_flows/truck_flows_germany.csv` | The flows that touch Germany, with routed distances before, inside and after the simulation area | BET preprocessing (output of the traffic preprocessing) | `data_bet_population_initialization` |
| `population_characteristics/bet_start_time_distribution_balke.csv` | Departure time distribution | BET preprocessing | `data_bet_start_time_distribution` |
| `population_characteristics/payload_distribution.csv` | Payload by distance class | BET preprocessing | `data_bet_payload_distribution` |
| `population_characteristics/vehicle_avg_velocities.csv` | Average speed by trip distance | BET preprocessing | `data_bet_velocity_avg_distribution` |
| `population_characteristics/vehicle_acceleration_profile.csv` | Acceleration distribution of the vehicle profiles | BET preprocessing | `data_bet_acceleration_distribution` |
| `road_network/hdv_charging_infrastructure_germany_2035.csv` | Charging site locations and grid connection power | CPO preprocessing | `data_charging_infrastructure` |
| `road_network/public_parking_sites_hdv_germany_20260607.xml` | Public truck parking facilities (DATEX II) | CPO preprocessing | `data_parking_lots` |
| `road_network/border_germany_states.geojson` | Border of the simulation area | all preprocessing steps | `state_borders` |
| `road_network/NUTS_RG_01M_2021_4326.geojson` | NUTS regions, used to place origins and destinations | traffic and BET preprocessing | `nuts_regions` |

The sources of the data sets are listed in the parameter table in the appendix of the paper.

## 4. Run the simulation

### Scenarios of the paper

The scenarios of the paper are defined in [`config/scenarios/batch_parameters_software_x.yaml`](../../config/scenarios/batch_parameters_software_x.yaml). Each entry overrides some parameters of the base configuration `config/model_parameters.yaml`. The batch script numbers the runs in the order of the file:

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

### Batch run (all scenarios)

```bash
python scripts/run_batch_simulation_local.py \
  --base-config config/model_parameters.yaml \
  --param-file config/scenarios/batch_parameters_software_x.yaml \
  --input-dir data/illustrative_example/initialization \
  --output-root output/software_x \
  --workers 2
```

`--workers` sets how many scenarios run at the same time. Each worker runs a complete simulation, so choose a value that fits your memory. Each scenario writes its results to `output/software_x/<run>/`.

### Single run

To run a single scenario, copy its parameters from the batch file into `config/model_parameters.yaml` and start:

```bash
python src/main.py --config config/model_parameters.yaml
```

Without changes, the base configuration is run 8 (electric trucks, heuristic planning, waiting times, basic vehicle model, 480 kWh). A single run writes its results directly into `output/`.

### Fleet size

The base configuration simulates the full fleet of the paper (`n_bet: ~`, i.e. 15 % of all trips). For a quick test, set `n_bet: 1000` in `config/model_parameters.yaml`. A random subset of 1,000 trips per day is then simulated. The results then differ from the paper, and the truck shown in Fig. 6 may not be part of the subset.

## 5. Reproduce the figures

The postprocessing is set up in [`postprocessing/postprocessing_parameters.yaml`](../../postprocessing/postprocessing_parameters.yaml). `calculations:` lists the key figures to compute, and `plot:` selects one plot per call. `--output-folder` overrides the folder given in that file. The script makes the plot first and then runs the calculations. So run the calculations before the batch plots that need them.

**1. Calculations (batch).** With `plot: ~`, run:

```bash
python postprocessing/postprocessing_main.py \
  --config config/model_parameters.yaml \
  --postprocessing-config postprocessing/postprocessing_parameters.yaml \
  --output-folder output/software_x
```

This writes one CSV per calculation into `output/software_x/`, with one row per run.

**2. Fig. 5: aggregated fleet results.** Set `calculations: []` and run the same command once for each of these plots:

| `plot:` | Panel |
|---|---|
| `plot_relative_trip_time_loss_bar` | (a) relative trip time loss |
| `plot_cpo_utilization_bar` | (b) charger utilization |
| `plot_bet_stop_stats_bar` | (c) total time spent at stops |

The scenarios, labels and colors of the bars are set in `groups_to_include`.

**3. Fig. 4 and Fig. 6: single-run plots.** These plots read one run folder. Keep `calculations: []` and point `--output-folder` at that run:

| `plot:` | `--output-folder` | Figure |
|---|---|---|
| `bet_activity_plot` | `output/software_x/8` | Fig. 4, activity of the population |
| `plot_bet_tour_profiles` | `output/software_x/8` | Fig. 6 (I) and (II) top, truck `30943` (`tour_profiles_agent_ids`) |
| `plot_bet_tour_profiles` | `output/software_x/9` | Fig. 6 (II) bottom, the same truck with the longitudinal vehicle model |
| `plot_cpo_profiles` | `output/software_x/8` | Fig. 6 (III), charging site |

For panel (II), limit the time axis to the first charging stop with `tour_profiles_x_limits`. Single-run plots are saved into the run folder they read.

## 6. Where the output is stored

The simulation and the postprocessing do not write anything into this folder.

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

## 7. Repeat the preprocessing (optional)

You can rebuild the agent lists in `initialization/` from the raw data with the three preprocessing scripts described in the [main README](../../README.md#workflow). The preprocessing needs a running GraphHopper instance (`graphhopper_url`). It overwrites the files in `initialization/` and `population/truck_flows/`. The first run creates the road grid cache `road_network/nuts3_road_grids_europe.pkl`. Routing results depend on the OSM extract and the GraphHopper version, so a rebuilt population can differ from the one on Zenodo.
