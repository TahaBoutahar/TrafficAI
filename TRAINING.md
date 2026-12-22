# TrafficAI training and presentation guide

## Traffic supervisor

The supervisor reads SUMO traffic. SUMO alone controls junction lights.
The ticket branch imports pending candidates from a TrafficAI tickets CSV.
It is separate from forecasting. Human review appends dispositions locally
without modifying source data or issuing tickets.

## Run from the project root

Install Eclipse SUMO with sumo, sumo-gui and netconvert on PATH. On macOS
start XQuartz for the GUI. The recorded run used SUMO 1.28.0, Python 3.13.9,
PyTorch 2.15.0 and TraCI 1.29.0.

```sh
python -m pip install -e '.[learning,dashboard]'
python -m scripts.run_sumo_demo
python -m scripts.train_dl --gui --epochs 50
python -m scripts.train_analyst --episodes 12
python -m scripts.run_supervisor --gui
python -m streamlit run forecast_dashboard.py
```

In SUMO Lab generate 12 hours of data, train the LSTM, then train the
DRL analyst offline. In Supervisor launch a run with optional SUMO-GUI
messages or inspect a saved run. CLI options include --record for vehicle
positions, --tickets PATH for review, --dl and --drl for specific run folders.
The newest timestamped checkpoints are used by default. Re-run train_analyst
after replacing the LSTM. A mismatched hash or missing analyst falls back to
direct readings with a warning. Missing LSTM weights disable predictions.

## DRL analytics and DL forecasts

The analyst trains on the first 70% of the LSTM run's five-minute SUMO
readings. The frozen LSTM predicts with both the selected history and raw
history. Reward equals raw MAE minus selected MAE across +15/30/60 minutes
in mph, zero during warm-up. Future speeds are only used for offline scoring.
The DQN state divides nine values by 40. These are current and previous speed,
rolling mean, standard deviation, change, minimum, maximum, previous selected
speed and mean of previous selected speeds. Windows contain up to 12 samples.
Action 0 keeps the reading. Action 1 averages it with the previous selected
speed. The first sample passes through unchanged. Selected speeds affect
later states. Q values estimate discounted reward, not confidence.

The supervisor observes four approaches for 150 minutes at seed 42.
Each five-minute speed is weighted by vehicle-seconds. Missing approach data
resets history. The dashboard shows analytics from minute five and forecasts
after 12 consecutive readings. Later observations are only for comparison.
This is a transfer experiment from a different simulated road. Check the
raw-history baseline before claiming any benefit.

Training transitions and weights live in outputs/analyst/RUN. The supervisor
saves inputs and model hashes in manifest.json, analytics and both forecast
series in analytics.jsonl, plus summary.json, review.json and optional
reviews.jsonl in outputs/supervisor/RUN. Earlier signal runs remain on disk.

## What each model learns

The LSTM trains offline on the saved three-edge road speeds. During fitting,
SUMO displays the training and validation losses. It then replays the test
period with the corresponding predictions. Use the matching CSV and SUMO
configuration together. The shared 32-unit LSTM takes 12 five-minute speeds
divided by 40 and predicts 15, 30 and 60 minutes ahead. The time split is
70/10/20. All three targets must stay within the same partition. The lowest
validation MSE selects lstm.pt. Check training.json for each epoch,
predictions.csv for each origin and metrics.csv for MAE and RMSE in mph.
The default run has only 17 held-out origins per edge. The LSTM beat
persistence on three of nine edge/horizon MAE comparisons. On the approach
at 60 minutes it scored 8.92 mph versus 4.00 for persistence.

## Archived signal controller experiment

This optional experiment (scripts.train_drl) is outside the supervisor.
The original DQN trains interactively on a separate straight-through intersection.
It observes four halted counts divided by 30, then four vehicle counts divided
by 50, both in N/S/E/W order, then the current phase. Action 0 serves north
and south. Action 1 serves east and west. Each decision lasts 14 seconds,
truncated at 1,800 seconds. Switching uses three seconds of yellow and one
second of all-red. Reward is minus the sum of halted and pending vehicle counts
across seconds divided by 140. Higher rewards mean less queuing.

The two hidden layers have 64 units each. Training samples 32 transitions
from a buffer of 20,000 and copies weights to the target network every 100
updates. Exploration falls from 1 to 0.05. The first 31 losses are null while
the buffer fills. The LSTM and DQN are independent experiments.

## Inspect and reproduce the comparison

Every DQN run keeps transitions.jsonl, episode summaries in training.json,
network and route files, per-episode weights, and final dqn.pt. The XML
position recordings cover the first and last training episodes and the two
seed-1001 evaluations. Each JSONL line records one decision, its state,
next state, reward, seed and terminal flag. Evaluation uses no learning.
Checkpoints contain inference weights. Restart training from the seed to
reproduce learning. The example manifests identify the parent Git revision
and flag the uncommitted training changes present during the run.

Replace RUN with the extracted drl folder or a new outputs/drl experiment.

```sh
python -m scripts.replay_training RUN --episode 1
python -m scripts.replay_training RUN --episode 20
python -m scripts.replay_training RUN
python -m scripts.export_replay RUN
```

Replay rebuilds the junction and checks every next state and reward against
the trace. The default comparison runs fixed timing first, then the learned
policy. Fixed timing changes direction every 42 seconds.

| Evaluation seed | Fixed queue (vehicle-seconds) | DQN queue | Fixed arrivals | DQN arrivals |
|---|---:|---:|---:|---:|
| 1001 | 13,772 | 6,950 | 923 | 927 |
| 1002 | 13,480 | 6,327 | 904 | 903 |
| 1003 | 13,261 | 6,561 | 894 | 900 |

Total queue time fell from 40,513 to 19,838 vehicle-seconds (51.0%).
This result covers one simulated junction, three demand seeds and one fixed
schedule. It does not establish performance on a real road. The METR-LA
evaluation is separate.

## Reproduce the 12 versus 60 episode analyst comparison

Use the 12-episode checkpoint as the original. Train the longer run from
scratch with the same seed, speed data and frozen LSTM. The exploration
schedule scales with the episode count. Keep experimental weights separate.

```sh
python -m scripts.train_analyst --episodes 60 --output outputs/analyst_comparison/longer
python -m scripts.sample_analyst
python -m scripts.evaluate_analyst
```

Use --original, --longer, --dl and --samples on evaluate_analyst to pin
specific run directories. The defaults select the latest checkpoints.
Seed 42 reproduces the earlier demo. Seeds 2011–2015 are fresh simulated
demand on the same junction. Each approach starts with empty history.
Only forecasts whose full horizon is observed are scored. The dashboard
averages the three horizon MAEs equally. Overlapping forecasts are correlated.

Fresh-seed MAE in mph was 6.62351 for raw LSTM, 6.72224 after 12 episodes
and 6.62399 after 60. The longer run closed the gap without demonstrating a
gain over the LSTM alone. The supervisor's default checkpoint was unchanged.

## City monitor

Open the main page of `streamlit run forecast_dashboard.py`. The included
normal and rush-hour SUMO replays load directly. Use Simulation settings
to generate a custom run. The local SUMO process finishes before playback.
The replay speed changes only the clock. The city is a synthetic 3 by 3
network with straight-through routes, 240 m between adjacent lights, and
36 incoming roads. Buildings are illustrative. SUMO controls the signals.
The first hour supplies history for the final 30 minutes. Each vehicle
position is sampled every two seconds and interpolated in the browser.

Reproduction after training the LSTM and 60-episode analyst above

```sh
python -m scripts.train_blockage
python -m scripts.capture_city 42 traffic_vision/web/rush.gz
python -m scripts.capture_city 42 traffic_vision/web/normal.gz --volume 68 --duration 0 --fast 0
python -m scripts.check_camera
```

The blockage classifier uses four past 30-second intervals per road. Inputs
are speed, density, waiting time, outgoing count and incoming count. The two
outputs estimate a stopped obstruction now and 30 seconds ahead. SUMO stop
records supply the labels separately from inference. A warning does not
identify the cause. Predictions include continuing events. Counts refer to
road and time pairs, not unique incidents. Seeds 310–319 train the network,
320–321 select the checkpoint and thresholds, and 322–323 test it. See
outputs/blockage for the split, XML inputs, model, losses and test results.

City speed forecasts reuse the earlier LSTM and analyst without retraining
on this grid. Their city error is reported separately from the single-junction
benchmark. Simulated speed flags come from TicketDetector using SUMO speeds.
They never enter the camera review queue. The camera blackout test uses a
temporary copy of the first three seconds of the Zenodo video3 clip, masks
the middle second, and compares track counts. The original remains unchanged.

## SUMO traffic violations

The main page opens **Mixed violations**. Select **Show red-light crossing**
to pause on the next flagged vehicle. Under **Violations**, filter for vehicles
with both types or open a case in the review queue. Normal and Rush hour
preserve their original rule-based decisions and review histories.

Reproduce the eight independent simulation seeds, fit both small neural
classifiers and rebuild the separate demonstration from the project root.

```sh
python -m scripts.violation_data
python -m scripts.train_violations
python -m scripts.capture_city 42 traffic_vision/web/violations.gz --volume 94 --duration 120 --fast 12 --red 18 --recording outputs/violation_data/demo
```

Seeds 801–805 train the networks, 806 selects thresholds by F1 and weights by
validation loss, and 807–808 measure performance. The recorded scenario uses
seed 42. Weights, metrics and validation losses are stored in
traffic_vision/web/violation_model.json and outputs/violation_training.
The two networks see endpoint speeds, displacement or stop-line distances,
and, for crossing candidates, the signal phase. Driver identities and intended
behaviour are excluded. Speed labels require all three one-second readings
above 55 km/h. Red labels use the actual lane transition and the fixed light
phase at that second. These labels are synthetic and specific to this map.

Tests count candidate intervals before evidence checks or grouping. Speed
samples require an endpoint over 45 km/h. Red samples require a geometric
crossing. The test therefore does not evaluate failures to propose a candidate.
The app requires two high endpoint speeds for a speeding flag and combines
adjacent flags. Red-light cases must end on red. Cases spanning a transition
are marked for careful review. Scores indicate a model match, not a calibrated
probability. The two models may flag the same vehicle. All cases are advisory.
No fines are issued.

## Noisy violation experiment

Run from the project root with SUMO and netconvert on PATH.

```sh
python -m scripts.stress_data
python -m scripts.stress_samples
python -m scripts.train_stress
python -m scripts.check_bologna
```

The optional Bologna check needs the local scenario under `tmp/bologna-preview`.
The first three commands use independent randomized nine-junction simulations.
Seeds 910–925 fit weights, 930–933 select epoch and threshold by validation F1,
and 940–947 measure performance at unseen road spacings and limits.
Each simulation lasts 900 seconds. Check each seed's settings.json and noise.json
in outputs/stress_violations for exact parameters. Observation errors use Gaussian
standard deviations in metres, m/s and seconds. Dropout removes readings independently.
Ground truth uses the unmodified lane transition and logged signal state, or three
speeds exceeding the local limit by more than 5 km/h. The comparison counts two-second
intervals with complete ground truth before the dashboard's grouping and evidence rules.
Unobserved or filtered positives count toward misses. The old and new networks receive
the same limit-adjusted measurements and phase timing. The retuned comparator changes
only the original model's threshold. Synthetic noise can make stopped vehicles appear
to cross the line and return, particularly at red lights.

Results and weights are saved separately in outputs/stress_violations. The app reads
the evaluated copy of model.json as traffic_vision/web/stress_model.json and the
independent bologna.json as traffic_vision/web/bologna_check.json. The dashboard
checkbox selects the experimental weights on a new standard city simulation.
The simulator still provides clean playback. Existing presets and reviews are preserved.

## Paired city speed forecast experiment

Run from the project root with the learning dependencies, SUMO and netconvert.

```sh
python -m scripts.forecast_stress_data
python -m scripts.train_forecast_stress
cp outputs/forecast_stress/paired/report.json traffic_vision/web/forecast_stress.json
```

Each of 28 randomized SUMO simulations lasts three hours. Seeds 3210–3225 train both models, 3230–3233 select the lowest validation MAE for each stage, and 3240–3247 test the frozen pair. Road spacings and limits in the test set are excluded from training. Each seed directory contains settings, SUMO outputs and five-minute speed series. Missing inputs carry forward the last reading (initial value zero). Gaussian sensor errors, spikes and dropout affect observations only.

The LSTM learns from 12 noisy readings to estimate clean speed 15, 30 and 60 minutes later. The DQN learns to keep a reading or average it with its previous selection. Its training reward is the reduction in absolute forecast error across available horizons against the same frozen LSTM using direct inputs. During evaluation no future observations enter either model. All methods share runs, approaches, times and targets. Overall mean absolute error equally weights horizons. The interval resamples eight whole runs with replacement 10,000 times. It does not measure uncertainty across training seeds or real cities.

The paired directory contains lstm.pt and analyst.pt, a summary with validation curves, per-run scores and individual predictions in mph. Use --city-forecast with scripts.capture_city for the new pair. Existing saved replays keep their earlier predictions. The dashboard's Forecast accuracy tab uses the bundled report independently of the replay. The lane blockage network is a separate classifier.

## Main city replays with retrained models

The three city presets use the retrained violation detectors and paired city LSTM and DQN. Rebuild them from the archived SUMO recordings after training both model families.

```sh
python -m scripts.capture_city 42 traffic_vision/web/city_violations.gz --volume 94 --duration 120 --fast 12 --red 18 --recording outputs/violation_data/demo --stress-model --city-forecast
python -m scripts.capture_city 42 traffic_vision/web/city_normal.gz --volume 68 --duration 0 --fast 0 --red 0 --recording outputs/city/normal --stress-model --city-forecast
python -m scripts.capture_city 42 traffic_vision/web/city_rush.gz --volume 100 --duration 120 --fast 5 --red 0 --recording outputs/city/rush --stress-model --city-forecast
```

Original replay keys remain available for earlier review decisions. The dashboard runs both retrained models by default for new simulations. Playback shows recorded inference results. The evaluation selector changes only the benchmark table.

## City map gallery

The main page defaults to Bologna. The map buttons also load Cologne and Ingolstadt. The dashboard and review queue expose only the three city networks. City statistics are computed directly from SUMO vehicle records. A stopped vehicle travels below 0.36 km/h. The map counts signalized junction locations, which may share a controller. The city-specific models run offline during packaging. The replay shows only junctions with traffic in every five-minute interval. Incoming speeds are weighted by sampled vehicle seconds. A blockage warning means at least one active incoming edge crossed the model threshold. No verified lane closure labels are available here.

Speeding candidates use three observations on the same lane and normalize speed and displacement to the training limit. Red-light checks require a recorded transition onto an identifiable controlled internal lane. Short crossings can be missed. Reviews show the nearest monitored junction. The 15-minute replay error uses the replay itself. The model comparison uses separate runs.

The bundled map files work offline. To regenerate, retain the existing Bologna Joined network.xml, preview.rou.xml, joined_busses.rou.xml and joined_{bus_stops,vtypes,tls}.add.xml plus local model checkpoints under tmp/bologna-preview, then run these commands from the project root with SUMO on PATH.

```sh
python3 -m pip download sumo-rl==1.4.5 --no-deps --only-binary=:all: -d tmp
unzip -oq tmp/sumo_rl-1.4.5-py3-none-any.whl 'sumo_rl/nets/RESCO/ingolstadt21/*' 'sumo_rl/nets/RESCO/cologne8/*' -d tmp/city-input
python -m scripts.city_networks
python -m scripts.network_runs
python -m scripts.network_samples
python -m scripts.tune_networks
python -m scripts.pack_networks
```

Bologna uses the [DLR Bologna Joined scenario](https://github.com/DLR-TS/sumo-scenarios/tree/main/bologna/joined). The German examples use [RESCO via SUMO-RL](https://github.com/LucasAlegre/sumo-rl/tree/main/sumo_rl/nets/RESCO), Cologne8 and Ingolstadt21. Each three-hour simulation records vehicle positions for the final 30 minutes. The replay uses one hour of speed history and two-second playback intervals. Bologna repeats preview car departures every 340 seconds. Bus and German departure schedules repeat hourly. These synthetic runs are demonstrations. Retain original scenario credits and applicable terms, including [Cologne CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).

### City fine-tuning

Each network uses seeds 101–104 for training, 201 for validation, 301–302 for testing and 401 for presentation. We reuse city routes, vary demand every ten minutes and assign some drivers delayed braking at signals or higher desired speeds. This measures transfer to new runs on familiar roads. It does not measure real-world accuracy.

The LSTM and DQN start from outputs/forecast_stress/paired. Forty rounds per stage select weights on validation mean absolute error. The DQN learns to pass through or smooth observations with the predictor frozen. Error averages the 15, 30 and 60 minute horizons equally. Reports include the previous pair, each predictor alone, the new predictor with the previous policy and the tuned pair. There are only two test runs per city and their windows overlap.

Both detector heads start from stress_model.json. Each trains for 12 epochs with class weighting. Validation F1 selects checkpoints and thresholds. Test inputs include synthetic noise on endpoint speeds, distances and signal timing. Speed labels require all three one-second measurements above the limit plus 5 km/h on one lane. The candidate pool requires an endpoint within 8 km/h of or over the limit. Red labels use the recorded signal at the observed transition to a controlled internal lane. The classifier receives noisy timing at the end of the two-second window. Ambiguous or skipped crossings are outside this evaluation. The replay additionally checks red state or both recorded speed endpoints before review and groups consecutive speeding flags. No fines are issued.

Find raw simulation records and interval samples under outputs/city_tuning/<city>/<seed>. Each tuned directory stores model weights, validation traces and test results in report.json alongside the packaged replay. The dashboard reads the embedded report and city_scores.json. The separate blockage warning network stays unchanged.

### Extended DRL comparison

Run the following after city fine-tuning. Keep the original city checkpoints in place.

```sh
python -m scripts.analyst_runs
python -m scripts.extend_analyst
python -m scripts.score_extended
```

Each city starts from the saved analyst selected during the 40-round experiment. The optimizer and experience buffer restart. The predictor stays frozen and its checkpoint digest is verified. We train for 120 additional rounds, keeping the best new round by validation MAE. The current analyst remains an independent comparison. The longer run uses the same four training seeds and one validation seed. The expanded Cologne experiment adds training seeds 501–508 and validation seeds 601–603. Both Cologne experiments start from the same current checkpoint.

The dashboard comparison reads traffic_vision/web/analyst_extension.json. The six new test seeds 701–706 are separate from the original two test seeds 301–302 and replay 401. Each score averages absolute errors within each horizon, then averages the three horizons and the runs with equal weight. Errors are stored in mph. A win is a strictly lower run average. Forecast shift is the mean absolute difference from the DL-only prediction over all available pairs. An always-smooth baseline applies the same averaging operation at every step. All runs use the same route templates, so the results cover variation within these simulations. The comparison leaves the replay models unchanged.

The longer and expanded subdirectories in outputs/city_tuning/<city> contain analyst.pt, a copy of the frozen lstm.pt and trace.json with the validation curve and selected round.

### Context-aware DRL on the main dashboard

The current replay uses the city LSTM with a new seven-action analyst trained separately per city. Keep the original replay files and tuned city checkpoints. Run these commands from the project root with the same SUMO installation and route templates used above.

```sh
python -m scripts.context_runs
python -m scripts.context_data
python -m scripts.train_context
python -m scripts.score_context
```

The raw recordings, cached context.npz, context.pt and training.json files live under outputs/city_tuning/context/<city>. Seed 401 reproduces the dashboard traffic. Seeds 801–808 train the analyst, 901–902 select checkpoints and the best constant strategy, and 1001–1006 measure generalization. The six test seeds are shared across cities. They vary traffic on existing route templates. The final export checks the replay observations and frozen DL forecasts against the original files before writing traffic_vision/web/context_results.json. Loading this file alongside the original recordings preserves review history.

For every completed five-minute window we compute speed weighted by vehicle seconds, vehicles per lane-kilometre and the mean of ten longest incoming lane queue snapshots in metres. We use the latest signal phase, share of controlled movements green, recent green share and three nearest signal junctions by map distance. Unmapped phases use −1. Neighbour means exclude empty windows. Only complete local histories are scored. Forecast residuals become available after the corresponding target time. The dashboard shows the latest matured 15-minute error.

At each horizon the policy chooses direct DL, exponential input smoothing with weight 0.55 or 0.20 on the new speed, a three-sample median filter, a half blend with the preceding hour's mean, a correction from previous signed errors, or a blend of one third DL and two thirds of the junction's typical speed. Junction medians use training data only and exclude the current episode during training.

Fitted double Q-learning scores all possible actions against recorded outcomes because decisions have no influence on SUMO traffic. The reward is the reduction in absolute forecast error with a switching penalty of 0.025 mph and discount of 0.8. The previous action influences the next decision through that penalty. Validation selects one of 80 epochs. Compare mean absolute errors across matching sites and times, weighting the three horizons and six test runs equally. The previous two-action analyst and best validation-selected constant action provide separate baselines. The comparison tests the complete upgrade, including added data and filters. It does not isolate the effect of each input.

| City | DL alone km/h | Previous analyst km/h | Fixed blend km/h | New analyst km/h | Reduction vs DL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bologna | 2.869 | 2.821 | 2.686 | 2.638 | 8.06% |
| Cologne | 2.884 | 2.884 | 2.801 | 2.744 | 4.86% |
| Ingolstadt | 2.611 | 2.579 | 2.476 | 2.459 | 5.80% |
