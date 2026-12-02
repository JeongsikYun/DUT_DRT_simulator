# DUT DRT simulator

Simulates a demand-responsive transit (DRT) service on top of an OMOSIM
activity-based travel-demand result. One run takes an OMOSIM result JSON and

1. **Stage0** removes agents with a `CAR_PASSENGER` trip and turns the trips of
   DRT candidates into DRT requests: agents with `drtLike` of 0.6 or more, trips
   not made on foot or by bicycle, with a car distance under 15 km and a walking
   distance over 2 km.
2. **DRT solver**: for every service hour, all DRT vehicles and all requests of
   that hour inside the service area are planned as one problem (adaptive large
   neighbourhood search with simulated annealing). The solver serves as many
   requests as possible and then minimises the chosen objective.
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
- an OpenStreetMap extract that covers the study area (`.osm.pbf`)
- for a study area other than Daejeon and Sejong: the service area as a GeoJSON
  file (see "Service area")
- an OMOSIM result JSON (OMOSIM 2.3.13 or newer); not included. The pipeline
  reads, per agent, `id`, `mobilityGroup` and `drtLike`; per activity, `lat`
  and `lon`; per trip, `mode`, `legID`, `startTime`, `timeMinute`,
  `distanceKilometer` and `alternativeModes` with the times and distances of
  `PUBLIC_TRANSIT`, `CAR_DRIVER` and `FOOT` (public transport needs OMOSIM's
  GTFS mode choice)

Developed and run on Linux with Python 3.12.3, OpenJDK 17 and GraphHopper 8.0.

## Install

```bash
git clone https://github.com/<OWNER>/<REPOSITORY>.git
cd <REPOSITORY>
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest tests.test_service_area -v
```

The last line checks the installation; it needs no data.

## 1. Start GraphHopper

In a second terminal, from the repository folder, download GraphHopper and an
OpenStreetMap extract of the study area into `graphhopper/` and start the
server:

```bash
cd graphhopper
curl -LO https://repo1.maven.org/maven2/com/graphhopper/graphhopper-web/8.0/graphhopper-web-8.0.jar
curl -LO https://download.geofabrik.de/europe/germany/baden-wuerttemberg-latest.osm.pbf
java -Xmx8g -Ddw.graphhopper.datareader.file=baden-wuerttemberg-latest.osm.pbf \
  -jar graphhopper-web-8.0.jar server config.yml
```

The example takes Baden-Württemberg; Geofabrik has every German state at
https://download.geofabrik.de/europe/germany.html, and our Korean case used
https://download.geofabrik.de/asia/south-korea-latest.osm.pbf. A larger extract
needs more memory (`-Xmx`).

The first start builds the road graph in `graphhopper/graph-cache/`, which
takes some minutes; later starts reuse it. Delete `graph-cache/` before you
start GraphHopper with another extract. Leave the server running. It is ready
when `curl -I http://localhost:8989` answers in another terminal.

## 2. Run a scenario

With the virtual environment active (`source .venv/bin/activate`), from the
repository folder:

```bash
python scripts/run_pipeline_iterations.py \
  --input_output_json /path/to/omosim_result.json \
  --service_area /path/to/service_area.geojson \
  --objective travel_time \
  --od_cache od_cache.json \
  --runs_dir runs/example
```

Leave out `--service_area` only for OMOSIM results of Daejeon and Sejong.

The pipeline asks GraphHopper for the OD pairs it needs and keeps them in
`od_cache.db` (a `.json` name is stored as `.db`). Give the same `--od_cache`
to every run of one study area, so that later runs only ask for new pairs. The
solver uses one CPU core; in our tests a scenario took about 10 minutes once
its OD pairs were in the cache.

## Service area

DRT serves only requests that start and end inside the service area.

- Without `--service_area` it is the study area of our Korean case: one
  rectangle around Daejeon and one around Sejong.
- For any other area, give `--service_area` a GeoJSON file with the area as a
  Polygon or MultiPolygon in longitude, latitude (WGS84). This can be the region
  file given to OMOSIM or an area drawn on https://geojson.io.
- The vehicles start at six points that the pipeline places evenly over the
  area, the same six points for every scenario of one area. The run prints them
  and records them in `metrics/run_config.json` (`service_area_zone_centres`).
- Output files label the six parts of the area `DJ_SW` ... `SJ_N` whatever the
  area is; these are internal names.
- A run stops with a message when no request lies inside the service area, for
  example when `--service_area` is missing or its coordinates are in latitude,
  longitude order.

## Defaults

The defaults are the configuration of our study. `--help` lists the options.

| Option | Default | Meaning |
|---|---|---|
| `--objective` | `travel_time` | see above |
| `--service_area` | Daejeon and Sejong rectangles | see above |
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

Settings of our study that another study area may need to change:

- 50 vehicles with 15 seats were chosen for an OMOSIM sample of 10,000 agents
  in Daejeon and Sejong; set `--fleet_size` and `--cap` for your scenario.
- The 1.5 minutes per vehicle-km of `generalized_cost` come from Korean
  appraisal values (small-bus operating cost per km divided by car users'
  non-business value of time). For another country, change `vehicle_km` in
  `objectives/generalized_cost.json`.
- The candidate distances (car under 15 km, walking over 2 km) are fixed in
  `drt_pipeline/stage0.py`.

## Outputs

`--runs_dir runs/example` gives `runs/example_<time>/run_<time>/`:

| File | Content |
|---|---|
| `stage12/output_afterStage2_iter001.json` | the scenario with the final DRT trips, in OMOSIM format |
| `stage12/iteration_kpi.csv` | main KPIs: car and DRT vehicle-km, DRT trips, passenger time, mode counts |
| `kpi/requests.csv` | every DRT request: call, pickup and drop-off time, vehicle (empty if not served), deadline |
| `kpi/vehicles.csv` | per vehicle: km in service and empty, minutes in service and empty, passengers served |
| `kpi/vehicle_events.csv` | every pickup and drop-off of every vehicle |
| `metrics/run_config.json` | every setting of the run, including the objective, its weights and the service area |

`pipelines/pipeline_<time>/iteration_kpi_all.csv` collects the KPI rows of the
pipeline.

## Files

```text
drt_pipeline/   the pipeline code
scripts/        run_pipeline_iterations.py (start here), run_stage12.py, build_od_cache.py
objectives/     the three objective files
graphhopper/    GraphHopper configuration (profile "car")
tests/          python -m unittest tests.test_service_area
```
