"""Launch and inspect local TrafficAI supervisor runs."""

import json
import subprocess
import sys

from pathlib import Path

import pandas as pd
import streamlit as st

root = Path(__file__).resolve().parents[1]
st.title("Traffic supervisor")
st.caption(
    "SUMO • One simulated junction • 150 minutes per new run • Demand changes every 15 minutes"
)
with st.expander("New simulation", expanded=True):
    gui = st.checkbox("Show analytics in SUMO-GUI")
    if st.button("Run supervisor", type="primary"):
        command = [sys.executable, "-m", "scripts.run_supervisor"]
        if gui:
            command.append("--gui")
        with st.spinner("Simulating traffic and recording analytics…"):
            live = st.empty()
            logs = []
            with subprocess.Popen(
                command,
                cwd=root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ) as result:
                for line in result.stdout:
                    if not line.startswith("ANALYTICS "):
                        logs.append(line)
                        continue
                    snapshot = json.loads(line.removeprefix("ANALYTICS "))
                    with live.container():
                        st.write(f"DRL analytics · minute {snapshot['minute']} · mph")
                        table = pd.DataFrame.from_dict(snapshot["rows"], orient="index")
                        st.dataframe(
                            table[
                                ["observed", "change", "volatility", "mode", "selected"]
                            ].round(2)
                        )
            live.empty()
        if result.returncode:
            st.error("Simulation failed. Check SUMO, TraCI and PyTorch.")
            st.code("".join(logs)[-1800:])
            st.stop()
        st.session_state.pop("selected_run", None)

runs = sorted(
    (
        p
        for p in (root / "outputs/supervisor").glob("*/summary.json")
        if p.with_name("analytics.jsonl").exists()
    ),
    reverse=True,
)
if not runs:
    st.info("Run a simulation to see the analytics trace.")
    st.stop()
run = st.selectbox(
    "Completed run (UTC)",
    [p.parent for p in runs],
    format_func=lambda p: p.name,
    key="selected_run",
)
summary = json.loads((run / "summary.json").read_text())
for warning in summary["warnings"]:
    st.warning(warning)
st.caption("SUMO controls signals · DRL selects speed inputs · DL predicts speeds")
trace = run / "analytics.jsonl"
records = {
    r["time"] // 60: r["approaches"]
    for r in map(json.loads, trace.read_text().splitlines())
}
a, b, c = st.columns(3)
a.metric("Vehicles arrived", f'{summary["arrived"]:,}')
b.metric("Queue (vehicle-seconds)", f'{summary["queue_seconds"]:,}')
c.metric("Observation intervals", len(records))
st.subheader("DRL traffic analytics")
minute = st.select_slider(
    "Simulation minute", options=list(records), value=max(records), key=run.name
)
rows = records[minute]
if not rows:
    st.warning("Missing approach data. Collecting a new hour of readings.")
else:
    st.caption(
        "Speeds in mph. Change covers five minutes. Mean and variability use up to one hour of readings. The analyst chooses the input sent to the LSTM."
    )
    table = pd.DataFrame.from_dict(rows, orient="index")
    st.dataframe(
        table[["observed", "change", "average", "volatility", "mode", "selected"]]
        .rename(
            columns=dict(
                observed="Observed",
                change="Change",
                average="Mean",
                volatility="Std dev",
                mode="DRL choice",
                selected="DL input",
            )
        )
        .round(2)
    )
    direction = st.radio("Inspect approach", list(rows), horizontal=True)
    current = rows[direction]
    if current["q"]:
        direct, smooth = current["q"]
        st.write(
            f"{direction} · {current['mode']} selected. Estimated rewards for direct {direct:.4f} and smoothed {smooth:.4f}. Higher wins."
        )
    chart = pd.DataFrame.from_dict(
        {
            m: {
                "Observed": r[direction]["observed"],
                "DL input": r[direction]["selected"],
            }
            for m, r in records.items()
            if m <= minute and direction in r
        },
        orient="index",
    )
    st.line_chart(chart)
    st.subheader("DL speed predictions")
    st.caption(
        "Experimental predictions in mph. The LSTM trained on a different SUMO road. Later observations are shown only for comparison."
    )
    forecasts = []
    for d, row in rows.items():
        if row["forecast"]:
            for i, h in enumerate([15, 30, 60]):
                actual = records.get(minute + h, {}).get(d, {}).get("observed")
                forecasts.append(
                    {
                        "Approach": d,
                        "Ahead (min)": h,
                        "DL prediction": row["forecast"][i],
                        "Raw history": row["baseline"][i],
                        "Later observed": actual,
                    }
                )
    if forecasts:
        st.dataframe(pd.DataFrame(forecasts).round(2), hide_index=True)
    elif summary["predictor"]:
        st.info(f"Collecting speed history · {len(current['history'])}/12 intervals")
    else:
        st.warning("LSTM unavailable")
st.download_button(
    "Download analytics and forecasts", trace.read_bytes(), "analytics.jsonl"
)
comparisons = sorted(
    (root / "outputs/analyst_comparison/results").glob("*/fresh.csv"), reverse=True
)
if comparisons:
    st.subheader("DRL training comparison")
    st.caption(
        "Separate SUMO evaluation on fresh seeds. Lower mean absolute error (mph) is better. The average weights each horizon equally."
    )
    report = comparisons[0]
    scores = pd.read_csv(report, index_col="horizon")
    labels = {"lstm": "LSTM alone"}
    manifest = json.loads(report.with_name("manifest.json").read_text())
    for key in ("original", "longer"):
        folder = Path(manifest["parameters"][key])
        inputs = [
            Path(p)
            for p in manifest["input_sha256"]
            if Path(p).name == "analyst.pt" and Path(p).is_relative_to(folder)
        ]
        if inputs:
            meta = (root / inputs[0]).with_name("manifest.json")
            if meta.exists():
                episodes = json.loads(meta.read_text())["parameters"]["episodes"]
                labels[key] = f"DRL · {episodes} episodes"
    scores.index = [f"+{m} min" for m in scores.index]
    scores.loc["Average", list(labels)] = scores[list(labels)].mean()
    scores.loc["Average", "pairs"] = scores.pairs.sum()
    st.dataframe(scores.rename(columns={**labels, "pairs": "Forecast pairs"}).round(4))
    st.download_button(
        "Download paired predictions",
        report.with_name("forecasts.csv").read_bytes(),
        "forecasts.csv",
    )
