# Illustrative example

This folder holds the input data of the illustrative example in the SoftwareX paper on TRUCCS: 15 % of the long-haul truck tours in Germany are electrified and simulated for three days under different stop planning strategies, communication levels, vehicle models and battery sizes.

The data is not part of the repository. It is published on Zenodo and has to be extracted into this folder before the example can be run.

## 1. Get the data

1. Download the archive from Zenodo: `<ZENODO-DOI>`
2. Extract it into this folder, so that the subfolders sit directly next to this README:

```text
data/illustrative_example/
├── README.md
├── initialization/               # preprocessed agent lists, read by the simulation
│   ├── bet_list_015.parquet
│   ├── cpo_list_015.parquet
│   └── parking_list_015.parquet
├── population/                   # truck traffic
│   ├── hdv_interconnection_traffic_data_europe_2023.csv
│   └── truck_flows/truck_flows_germany.csv
├── population_characteristics/   # distributions the tours are sampled from
│   ├── bet_start_time_distribution_balke.csv
│   ├── payload_distribution.csv
│   ├── vehicle_avg_velocities.csv
│   └── vehicle_acceleration_profile.csv
├── road_network/                 # sites, parking facilities and regions
│   ├── hdv_charging_infrastructure_germany_2035.csv
│   ├── public_parking_sites_hdv_germany_20260607.xml
│   ├── border_germany_states.geojson
│   └── NUTS_RG_01M_2021_4326.geojson
└── environment/
    └── real_world_delay_factors.csv
```

The paths in [`config/model_parameters.yaml`](../../config/model_parameters.yaml) already point to these files, so no path has to be changed. The battery cell data in [`data/battery_properties/`](../battery_properties/) and the vehicle and battery profiles in [`config/`](../../config/) ship with the repository.

## 2. What the data is and where it is used

The files in `initialization/` are all the simulation needs. The other files are the raw inputs they were built from; they are only read when the preprocessing is repeated.

| File | Content | Used by | Config key |
|---|---|---|---|
| `initialization/bet_list_015.parquet` | 20,076 truck tours per day (15 % of 133,835) with departure time, payload, average speed, routed segments and the sites reachable along the route | simulation | `bet_list` |
| `initialization/cpo_list_015.parquet` | 420 charging sites with location, grid connection power and chargers | simulation, BET preprocessing | `cpo_list` |
| `initialization/parking_list_015.parquet` | 1,442 stand-alone parking facilities | simulation, BET preprocessing | `parking_list` |
| `population/hdv_interconnection_traffic_data_europe_2023.csv` | Truck flows between NUTS-3 regions | traffic preprocessing | `truck_traffic_simarea_input_file` |
| `population/truck_flows/truck_flows_germany.csv` | The flows that touch Germany, with routed distances before, inside and after the simulation area | BET preprocessing (output of the traffic preprocessing) | `data_bet_population_initialization` |
| `population_characteristics/bet_start_time_distribution_balke.csv` | Departure time distribution | BET preprocessing | `data_bet_start_time_distribution` |
| `population_characteristics/payload_distribution.csv` | Payload by distance class | BET preprocessing | `data_bet_payload_distribution` |
| `population_characteristics/vehicle_avg_velocities.csv` | Average speed by tour distance | BET preprocessing | `data_bet_velocity_avg_distribution` |
| `population_characteristics/vehicle_acceleration_profile.csv` | Acceleration distribution of the vehicle profiles | BET preprocessing, vehicle models that use it | `data_bet_acceleration_distribution` |
| `road_network/hdv_charging_infrastructure_germany_2035.csv` | Charging site locations and grid connection power | CPO preprocessing | `data_charging_infrastructure` |
| `road_network/public_parking_sites_hdv_germany_20260607.xml` | Public truck parking facilities (DATEX II) | CPO preprocessing | `data_parking_lots` |
| `road_network/border_germany_states.geojson` | Border of the simulation area | all preprocessing steps | `state_borders` |
| `road_network/NUTS_RG_01M_2021_4326.geojson` | NUTS regions, used to place origins and destinations | traffic and BET preprocessing | `nuts_regions` |
| `environment/real_world_delay_factors.csv` | Delay factors by tour distance | simulation, only with `real_world_delay: True` (off in the example) | `real_world_delay_data_path` |

The sources of the data sets are listed in the parameter table in the appendix of the paper.

## 3. Run the example

All commands are run from the repository root. Installation is described in the [main README](../../README.md).

### Simulation

The 39 scenarios of the paper are defined in [`config/scenarios/batch_parameters_software_x.yaml`](../../config/scenarios/batch_parameters_software_x.yaml). Each entry overrides parameters of the base configuration `config/model_parameters.yaml`.

```bash
python scripts/run_batch_simulation_local.py \
  --base-config config/model_parameters.yaml \
  --param-file config/scenarios/batch_parameters_software_x.yaml \
  --input-dir data/illustrative_example/initialization \
  --output-root output/software_x \
  --workers 2
```

The base configuration limits the fleet to `n_bet: 1000` trucks for a quick test. Set `n_bet: ~` to simulate all 20,076 tours as in the paper.

| Runs | Scenarios |
|---|---|
| 0-6 | Diesel baselines (no charging) for both planning strategies, with and without waiting time information, and for the varied grid connection power |
| 7-9 | Electric trucks, farthest reachable planning: no communication, waiting time information, reservation |
| 10-12 | Electric trucks, heuristic planning: no communication, waiting time information, reservation |
| 13-18 | Runs 7-12 with the vehicle model `vehicle_model_simple` |
| 19-24 | Runs 7-12 with the battery model `battery_model_c_rate` |
| 25-31 | Farthest reachable planning: battery size 320 to 800 kWh, grid connection power factor 0.6 to 1.2 |
| 32-38 | Heuristic planning: battery size 320 to 800 kWh, grid connection power factor 0.6 to 1.2 |

A single scenario can be run with `python src/main.py --config config/model_parameters.yaml`; it writes directly into `output/`.

### Postprocessing

```bash
python postprocessing/postprocessing_main.py \
  --config config/model_parameters.yaml \
  --postprocessing-config postprocessing/postprocessing_parameters.yaml \
  --output-folder output/software_x
```

This runs the calculations listed in `postprocessing/postprocessing_parameters.yaml`. Plots are selected with the `plot:` key in that file. The batch plots use `output_folder: output/software_x`, the single-run plots one run folder, e.g. `output/software_x/11` (heuristic planning, waiting time information, no reservation).

### Preprocessing (optional)

The agent lists in `initialization/` can be rebuilt from the raw data with the three preprocessing scripts described in the [main README](../../README.md). This needs a running GraphHopper instance (`graphhopper_url`) and overwrites the files in `initialization/` and `population/truck_flows/`. The road grid cache `road_network/nuts3_road_grids_europe.pkl` is created on the first run.

## 4. Where the output is stored

Nothing is written into this folder by the simulation or the postprocessing.

```text
output/software_x/
├── 0/ ... 38/                         # one folder per scenario of the batch file
│   ├── config_run.yaml                # the full configuration the run used
│   ├── man_etgx.yaml, man_tgx.yaml    # vehicle profiles the run used
│   ├── bet_state_log*.parquet         # trucks, per time step
│   ├── cpo_state_log*.parquet         # charging sites, per time step
│   ├── parking_state_log*.parquet     # parking facilities, per time step
│   ├── *_property_log.parquet         # static properties of the agents
│   ├── model_log*.parquet, day_activity_log*.parquet
│   └── *.csv                          # per-run results of the postprocessing
├── *.csv                              # one result table per calculation, one row per run
└── *.svg, *.pdf                       # batch plots
```

Single-run plots are saved into the run folder they were made from. One run of the full fleet takes several GB of disk space.
