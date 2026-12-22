# Sensor experiments and video analytics

Run these commands from the project root after following the [development setup](../README.md#development-and-training). The [training guide](../TRAINING.md) covers the three city replays.

## Eclipse SUMO training and presentation lab

Eclipse SUMO is the project simulator. Install SUMO so `sumo`, `netconvert`,
and optionally `sumo-gui` are on `PATH`. The local Streamlit app contains a
**SUMO traffic lab** page with controls for normal demand, rush demand, and
timing. It runs a two-lane to one-lane road scenario and shows five-minute
edge speed, flow, and occupancy as the simulated clock advances.

```bash
streamlit run forecast_dashboard.py
python -m scripts.run_sumo_demo
sumo-gui -c outputs/sumo_demo/demo.sumocfg
```

The 12-hour default run exports `outputs/sumo_demo/sensor_speeds.csv` for
forecast training and `outputs/sumo_demo/edge_measures.csv` for presentation
charts. `outputs/sumo_demo/scenario.json` records the run settings. The SUMO
page can fit and evaluate the existing forecaster on its generated speeds;
the same CSV can be selected in the main forecast dashboard. The dashboard
uses the recorded SUMO output; `sumo-gui` replays the exact route and network.
SUMO measures are synthetic and are reported separately from held-out
METR-LA results. The current forecaster uses speed history; the flow and
occupancy exports are available for a later multi-input model.

The SUMO network is an illustrative road, not a calibrated map of Los Angeles.
It supports scenario testing and presentation, but its scores cannot validate
real-world forecast accuracy or traffic-light policies.

## Historical sensor data

The project includes a separate METR-LA forecasting path for the required
15, 30, and 60 minute traffic-speed horizons. The CCTV tools described below
remain an extension; their approximate vehicle speeds are not substituted for
the historical sensor dataset.

Download `METR-LA.csv` from the [Zenodo traffic-speed distribution](https://zenodo.org/records/5146275/files/METR-LA.csv)
to `datasets/raw/METR-LA.csv`. The raw file is ignored by Git. The original
[DCRNN repository](https://github.com/liyaguang/DCRNN) describes the 207-sensor,
five-minute METR-LA dataset. The source distribution's reuse terms should be
verified before redistributing its data.

Run a reproducible evaluation:

```bash
python scripts/evaluate_forecast.py --sensor 773869
python scripts/evaluate_network.py --sensors 10
streamlit run forecast_dashboard.py
```

The evaluator uses chronological 70/10/20 percent train/validation/test
periods, a persistence baseline, and a ridge regression on past readings and
calendar features. It reports test MAE and RMSE at each horizon. Zeros and
missing sensor values are causally filled from previous readings; model
normalization uses the training period only. Congestion is a sustained
low-speed episode. Its prediction threshold is selected on validation data,
then episode precision, recall, and F1 are measured on the held-out test period.
The dashboard also forecasts all three horizons from the final available
reading; METR-LA ends in 2012, so this is a historical demonstration rather
than a live forecast. The source speed unit is mph. Exported predictions and evaluation metadata go
to `outputs/forecast/`.
The network evaluation compares the first ten sensors individually on the same
split. Sixty-minute errors are also separated into weekday peak, other weekday,
and weekend periods. Five high-error test windows are listed as atypical
examples, without attributing a cause. Holiday-specific analysis requires
external holiday labels and is explicitly unavailable in this dataset alone.

The documentary search indexes ten short, source-linked notes in
`corpus/traffic_sources.json`. It returns linked source passages or abstains
when support is weak or a question asks for a jam cause or accident prediction.
Run `python scripts/evaluate_rag.py` for 20 fixed retrieval/abstention questions.
This is a transparent retrieval baseline; citation correctness still needs
manual review, and a generative RAG model is not trained.

## Optional video analytics

The video pipeline detects and tracks
vehicles, estimates road-plane speed, classifies vehicle state, counts line
crossings, flags reviewable traffic violations, and exports inspectable results.

## Hardware adaptation

No specific camera, GPU, or computer is required. At startup the application:

- uses NVIDIA CUDA when available;
- uses Apple Metal (MPS) on supported Macs;
- otherwise runs on the CPU with a smaller input and frame stride;
- allows every automatic choice to be overridden in `config/default.yaml`.

The built-in profiles are:

| Profile | Default model | Input | Frame stride | Intended use |
|---|---:|---:|---:|---|
| `low` | YOLOv8n | 480 | 2 | CPU / low-power edge device |
| `balanced` | YOLOv8n | 640 | 1 | accelerated laptop or GPU |
| `quality` | YOLOv8s | 960 | 1 | stronger GPU / offline analysis |

These are policies, not hardware requirements. A deployment can override the
model, image size, device, and stride independently.

## Setup

Python 3.10 or newer is supported.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Inspect what the current computer will use:

```bash
python main.py --inspect-hardware
```

Analyze a video:

```bash
python main.py vision/Clips/example.mp4
python main.py video.mp4 --profile quality --output my_results
```

Analyze a local or network camera:

```bash
python main.py 0 --duration 60
python main.py 'rtsp://user:password@camera-address/stream' --duration 300
```

The output directory contains:

- `*_annotated.mp4`: boxes, state, speed, trails, ROI, and counting lines;
- `*_vehicles.csv`: one lifecycle summary per tracking ID;
- `*_detections.csv`: auditable frame-level detections;
- `*_crossings.csv`: line-crossing events and direction;
- `*_tickets.csv`: speeding, illegal-parking, and wrong-way candidates;
- `*_ticket_evidence/`: one evidence frame per candidate;
- `*_paths.png`: accumulated trajectories;
- `*_report.json`: run, hardware, and aggregate statistics.

## Calibration

Speed is only defensible after calibrating the camera. Put at least four visible
road points in `calibration.image_points` and their matching ground-plane
coordinates in metres in `calibration.world_points`. The application computes a
perspective transform and measures motion on that metric plane.

If those points are absent, `pixels_per_meter` is used as a rough fallback and
the report explicitly sets `metric_calibration` to `false`.

Use the bottom centre of a vehicle's bounding box as the road-contact point.
Calibration must be repeated when a camera is moved, but it is independent of
the camera brand and the computer running the model.

## Regions and counting

Edit `config/default.yaml` to add an optional road polygon and counting lines:

```yaml
analytics:
  roi: [[100, 700], [1100, 700], [800, 300], [300, 300]]
  counting_lines:
    - name: entrance
      points: [[150, 600], [1000, 600]]
```

## Dashboard

```bash
pip install -e '.[dashboard]'
streamlit run dashboard.py
```

The dashboard supports video upload plus live webcam, USB-camera, RTSP, and HTTP
streams. It provides a real-time annotated preview, automatic hardware
selection, processing profiles, result tables, charts, recorded video, and
report download. Precise calibration and zones remain in YAML so deployments
are reproducible. Network-camera credentials are used to open the stream but
are removed from generated reports.

The **Dataset video** source lists held-out MP4 clips from
`datasets/test_videos`; these are for evaluation only and are not used for
training. Optional Ollama feedback sends only aggregate measured results to the
local `http://127.0.0.1:11434/api/chat` endpoint. The LLM explains the results
but never replaces geometric speed measurement. If Ollama is unavailable, the
dashboard automatically shows deterministic feedback.

## Traffic ticket candidates

The `tickets` section in `config/default.yaml` supports three camera-independent
rules: calibrated speeding, dwell inside a no-parking polygon, and crossing a
configured line in the forbidden direction. Results are always marked
`review_required`; the application does not issue legal fines automatically.

Calibrated speeding candidates require both `speed_limit_kmh` and metric camera
calibration. Without metric calibration, the optional fallback can only create
`possible_speeding` records with status `calibration_required`; these are useful
for tuning and review but cannot support enforcement. Parking zones and line
direction are defined per camera because their geometry changes when a camera
moves.

License-plate localization is optional and separate from violation detection.
For a Moroccan deployment, a relevant starting dataset is the CC BY 4.0
[Moroccan License Plate dataset](https://universe.roboflow.com/opticoversight-alpr/moroccan-license-plate/dataset/1),
with 3,740 generated images and YOLOv8 export. Audit its raw images and collect
samples from the actual camera before training; plate OCR requires an additional
character-recognition stage.

## Vehicle states

State uses a rolling median speed rather than a track's lifetime maximum:

- `unknown`: insufficient warm-up history;
- `moving`: current smoothed speed is above the moving threshold;
- `stopped`: slow or stationary, but not stationary long enough;
- `parked`: below the parked threshold for the configured dwell time.

## Validation

```bash
pip install -e '.[test]'
pytest
```

For a formal evaluation, annotate a representative short clip and compare
vehicle counts, class labels, ID switches, and measured speeds against ground
truth. Model performance and camera calibration are separate sources of error.
