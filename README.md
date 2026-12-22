# TrafficAI

By **Mohamed Taha Boutahar** and **Salma Riad**

**Under active development.** We plan to keep updating the models, dashboard and evaluation results. See [what’s getting fixed soon](#whats-getting-fixed-soon).

TrafficAI is a traffic simulation and forecasting dashboard for **Bologna, Cologne and Ingolstadt**. Explore 30 minutes of simulated traffic, inspect individual junctions and compare speed forecasts with and without a reinforcement learning analyst.

The dashboard plays recorded Eclipse SUMO simulations with precomputed predictions. Once the dashboard dependencies are installed, the three city replays run offline on a CPU.

## Quick start

Use Python 3.10 or newer. Open a terminal in the project folder containing `forecast_dashboard.py`. If you downloaded a ZIP, extract it first.

Create and activate a virtual environment using the commands for your system.

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Launch the city dashboard on either platform**

```bash
python -m pip install "streamlit>=1.67"
python -m streamlit run forecast_dashboard.py
```

Open the local URL printed in the terminal, usually [localhost:8501](http://localhost:8501). Keep the terminal open while using the app. Press **Ctrl+C** to stop it.

## Try a replay

1. Select **Bologna**, **Cologne** or **Ingolstadt**. Click a junction ring to see its measured speed and forecasts for 15, 30 and 60 minutes ahead.
2. Choose **Show red-light crossing** to jump to a flagged vehicle. Open **Ticket review** to inspect the evidence and record a decision locally.
3. Open **Forecast accuracy** to compare the same predictions across six held-out simulation runs per city. **Run results** summarizes the selected 30-minute replay.

A red ring marks a possible blockage. The city replays have no verified blockage labels, so the warning alone cannot establish that a road was closed. Violation flags require human review. TrafficAI never issues fines.

## How it works

| Component | Technology | Purpose |
| --- | --- | --- |
| Traffic simulation | Eclipse SUMO, TraCI | Generate repeatable traffic scenarios and collect vehicle, road and signal measurements. |
| Violation detection | Two PyTorch classifiers | Score speeding and red-light crossings independently so a vehicle can trigger both checks. |
| Speed forecasting | Long short-term memory network (LSTM) | Use twelve five-minute speed readings to learn how traffic changes over an hour. |
| Forecast adjustment | Offline double Q-learning | Choose among seven strategies for each forecast horizon using queues, nearby speeds, signal state and past errors. SUMO retains control of traffic lights. |
| Blockage warnings | Two-output neural classifier | Use two minutes of road measurements to flag possible blockages now and 30 seconds ahead. |
| Dashboard and review | Streamlit, JavaScript, Canvas, SQLite | Animate recordings in the browser and save review decisions locally. |

## Forecast results

Mean absolute error measures how far a prediction is from the observed speed, regardless of direction. **Lower is better.** The table compares the same deep learning (DL) predictor alone, with a fixed adjustment, and with the upgraded deep reinforcement learning (DRL) analyst.

| City | DL alone (km/h) | Fixed blend (km/h) | DL + DRL (km/h) | Error reduction vs DL alone |
| --- | ---: | ---: | ---: | ---: |
| Bologna | 2.869 | 2.686 | 2.638 | 8.06% |
| Cologne | 2.884 | 2.801 | 2.744 | 4.86% |
| Ingolstadt | 2.611 | 2.476 | 2.459 | 5.80% |

The analyst reduced average error in all six test runs for each city. The fixed blend combines the DL forecast with a junction’s typical speed and accounts for much of the improvement. The test runs vary traffic demand and driver behavior on familiar road networks. These results measure simulation performance and do not establish accuracy on real streets.

The [saved results](traffic_vision/web/context_results.json) contain the underlying values. The [evaluation method](TRAINING.md#context-aware-drl-on-the-main-dashboard) describes the data splits, strategy choices and equal weighting of runs and horizons.

## What's getting fixed soon

Fine-tuning is still in progress. We’ll compare each update against the current models on the same test runs and publish both gains and regressions.

| Area | Current issue | Next step |
| --- | --- | --- |
| Violation detection (ML) | In Cologne, fine-tuning cut speeding false alarms from 420 to 191, but missed speeding samples rose from 136 to 258. Red-light misses also rose from 8 to 10. | Tune thresholds separately for each city and violation on validation data. Report missed cases alongside precision and recall. |
| Speed forecasting (DL) | The models use familiar routes and repeated departure schedules. A 30-minute replay alone cannot validate a 60-minute forecast. | Test longer runs with new demand patterns and publish errors by city and forecast horizon. |
| Forecast adjustment (DRL) | The analyst’s advantage over a fixed blend is small in some cities. In Ingolstadt, the difference is about 0.02 km/h. | Test which inputs and strategies help during sudden congestion and check whether the gains hold on new runs. |
| Blockage warnings | The three city replays lack verified labels for blocked roads. | Add scenarios with known blockage locations and times, then measure false alarms and missed warnings. |

## Development and training

For the research pages, model training and tests, activate the environment above and install the project dependencies.

```bash
python -m pip install -e ".[dashboard,learning,test]"
python -m pytest -q
```

To generate new simulations, install [Eclipse SUMO](https://sumo.dlr.de/docs/Installing/index.html) and put `sumo` and `netconvert` on your PATH. The optional graphical view also uses `sumo-gui`.

```bash
sumo --version
python -m scripts.run_sumo_demo
```

This command generates a separate road experiment under `outputs/sumo_demo/`. Rebuilding the city recordings requires additional scenario inputs and training artifacts. Local experiment outputs and raw datasets are excluded from Git.

- [Training and evaluation](TRAINING.md) covers the supervisor, SUMO lab and model experiments.
- [City scenario setup](TRAINING.md#city-map-gallery) describes the network inputs and replay generation.
- [Sensor and video guide](docs/sensors-and-video.md) covers METR-LA evaluation, hardware selection and camera calibration. The optional video dashboard uses `dashboard.py`.

## Scenario credits

Bologna uses the [DLR Bologna Joined scenario](https://github.com/DLR-TS/sumo-scenarios/tree/main/bologna/joined). Cologne and Ingolstadt use [RESCO networks distributed through SUMO-RL](https://github.com/LucasAlegre/sumo-rl/tree/main/sumo_rl/nets/RESCO). Preserve the original attribution and check the applicable terms before redistributing scenario data, including [Cologne’s CC BY-NC-SA 3.0 terms](https://creativecommons.org/licenses/by-nc-sa/3.0/).
