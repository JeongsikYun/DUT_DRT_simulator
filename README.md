# DUT DRT simulator

Simulates a demand-responsive transit (DRT) service on top of an OMOSIM
activity-based travel-demand result. One run takes an OMOSIM result JSON and

1. **Stage0** removes agents with a `CAR_PASSENGER` trip and turns the trips of
   DRT candidates (agents with `drtLike` of 0.6 or more) into DRT requests.
2. **DRT solver**: for every service hour, all DRT vehicles and all requests of
   that hour are planned as one problem (adaptive large neighbourhood search
   with simulated annealing). The solver serves as many requests as possible
   and then minimises the chosen objective.
3. **Stage1/2** makes the final mode choice and writes the KPIs and the final
   JSON. A trip can switch to DRT only if the DRT travel time is no longer than
   its public-transport time and, for a car user's car trip, no longer than 1.5
   times the car time.

## Choosing the objective

| `--objective` | The solver minimises, after serving as many requests as possible |
|---|---|
| `travel_time` (default) | passenger travel time: drop-off time minus call time |
| `generalized_cost` | passenger minutes + 1.5 minutes per km driven by the DRT vehicles (+ a small cost for arriving within the last minute before a deadline) |
| `vehicle_km` | km driven by the DRT vehicles, empty driving included |

Everything else is the same for the three objectives: the deadlines above and
the vehicle capacity are hard constraints, a vehicle stays 30 seconds at every
stop, and the search and its random seeds are the same. The objective can
change results such as the total vehicle-km of a scenario, so report it with
every result. The weights are in `objectives/<name>.json`.

## Requirements

- Linux or macOS (on Windows, use WSL: the OD cache build uses `fcntl` file locks)
- Python 3.12 and the packages in `requirements.txt` (numpy, aiohttp)
- Java 17 or newer, for the GraphHopper routing server that gives car travel
  times and distances
- an OpenStreetMap extract of the study area (`.osm.pbf`)
- an OMOSIM result JSON (OMOSIM 2.3.13 or newer, with `drtLike` per agent); not
  included

Developed and run on Linux with Python 3.12.3, OpenJDK 17 and GraphHopper 8.0.

## Install

```bash
git clone https://github.com/<OWNER>/<REPOSITORY>.git
cd <REPOSITORY>
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Start GraphHopper

In a second terminal, from the repository folder:

```bash
cd graphhopper
curl -LO https://repo1.maven.org/maven2/com/graphhopper/graphhopper-web/8.0/graphhopper-web-8.0.jar
curl -LO https://download.geofabrik.de/asia/south-korea-latest.osm.pbf
java -Xmx8g -Ddw.graphhopper.datareader.file=south-korea-latest.osm.pbf \
  -jar graphhopper-web-8.0.jar server config.yml
```

The first start builds the road graph in `graphhopper/graph-cache/`, which
takes some minutes; later starts reuse it. Leave the server running. It is
ready when `curl -I http://localhost:8989` answers in another terminal.

## 2. Run a scenario

With the virtual environment active (`source .venv/bin/activate`), from the
repository folder:

```bash
python scripts/run_pipeline_iterations.py \
  --input_output_json /path/to/omosim_result.json \
  --objective travel_time \
  --od_cache od_cache.json \
  --runs_dir runs/example
```

The pipeline asks GraphHopper for the OD pairs it needs and keeps them in
`od_cache.db` (a `.json` name is stored as `.db`). Give the same `--od_cache`
to every run, so that later runs only ask for new pairs. The solver uses one
CPU core; in our tests a scenario took about 10 minutes once its OD pairs were
in the cache.

## Defaults

The defaults are the configuration of our study. `--help` lists the options.

| Option | Default | Meaning |
|---|---|---|
| `--objective` | `travel_time` | see above |
| `--fleet_size` | 50 | DRT vehicles |
| `--cap` | 15 | seats per vehicle |
| `--service_hour_start`, `--service_hour_end` | 6, 22 | DRT service hours, both inclusive |
| `--stop_time_sec` | 30 | seconds at every stop |
| `--drt_like_threshold` | 0.6 | agents with `drtLike` at or above this become DRT candidates |
| `--car_time_ratio_cap` | 1.5 | a car user's car trip may switch to DRT up to 1.5 × the car time |
| `--rejection_penalty` | 100 | solver cost of an unserved request |
| `--seed`, `--seed_base` | 42, 42 | random seeds of Stage0 and of the solver |
| `--gh_url` | `http://localhost:8989` | GraphHopper server |
| `--workers` | 18 | parallel GraphHopper requests while building the OD cache |

## Service area

The service area is fixed in `drt_pipeline/regions.py`: one rectangle around
Daejeon and one around Sejong (Korea). Requests that start or end outside them
are not served by DRT. The vehicles start at the centres of six sub-areas (four
in Daejeon, two in Sejong). Another study area needs its own rectangles and
centres in that file and an OSM extract that covers it; we have not tested the
code on another area.

## Outputs

`--runs_dir runs/example` gives `runs/example_<time>/run_<time>/`:

| File | Content |
|---|---|
| `stage12/output_afterStage2_iter001.json` | the scenario with the final DRT trips, in OMOSIM format |
| `stage12/iteration_kpi.csv` | main KPIs: car and DRT vehicle-km, DRT trips, passenger time, mode counts |
| `kpi/requests.csv` | every DRT request: call, pickup and drop-off time, vehicle (empty if not served), deadline |
| `kpi/vehicles.csv` | per vehicle: km in service and empty, minutes in service and empty, passengers served |
| `kpi/vehicle_events.csv` | every pickup and drop-off of every vehicle |
| `metrics/run_config.json` | every setting of the run, including the objective and its weights |

`pipelines/pipeline_<time>/iteration_kpi_all.csv` collects the KPI rows of the
pipeline.

## Files

```text
drt_pipeline/   the pipeline code
scripts/        run_pipeline_iterations.py (start here), run_stage12.py, build_od_cache.py
objectives/     the three objective files
graphhopper/    GraphHopper configuration (profile "car")
```
