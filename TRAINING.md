# TrafficAI training and presentation guide

Open `drl/comparison.html` in the extracted handover package to compare the same
traffic demand under two signal policies. Use the time slider around minute 15,
when the heavier flow changes direction. Orange vehicles are stopped. This
offline replay uses one-second SUMO positions from seed 1001. The native SUMO
commands below run the simulation itself.

## Run from the project root

Install Eclipse SUMO with sumo, sumo-gui and netconvert on PATH. On macOS
start XQuartz for the GUI. The recorded run used SUMO 1.28.0, Python 3.13.9,
PyTorch 2.15.0 and TraCI 1.29.0.

```sh
python -m pip install -e '.[learning,dashboard]'
python -m scripts.run_sumo_demo
python -m scripts.train_dl --gui --epochs 50
python -m scripts.train_drl --gui --episodes 20
python -m streamlit run forecast_dashboard.py
```

Alternatively open SUMO traffic lab, run the default 12-hour scenario and
choose either training button. Read the message pane at the bottom of SUMO.
Omit --gui for faster training. Each experiment prints its unique output path.
If XQuartz displays a blank canvas, use the offline comparison. The SUMO lab
also offers it under Saved experiments once a DQN run finishes.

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

The DQN trains interactively on a separate straight-through intersection.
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
