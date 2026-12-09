"""Interactive Eclipse SUMO presentation and forecast-training page."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from traffic_vision.forecasting import evaluate_sensor
from traffic_vision.sumo import EDGES, SumoScenario, run_sumo


st.title("SUMO traffic lab")
st.caption("Eclipse SUMO road simulation · three edge sensors · five-minute speed and flow")
st.info("This is a simulated road. Training or evaluation here demonstrates the pipeline, "
        "but does not measure accuracy on real traffic.")

with st.form("sumo_scenario"):
    a, b, c = st.columns(3)
    duration = a.slider("Simulation length (hours)", 2, 24, 12)
    normal = b.slider("Normal demand (vehicles/hour)", 300, 1500, 700, 50)
    rush = c.slider("Rush demand (vehicles/hour)", 800, 3000, 1900, 50)
    d, e = st.columns(2)
    rush_start = d.slider("Rush begins after (hours)", 0, duration - 1, min(8, duration - 1))
    max_rush = min(360, (duration - rush_start) * 60)
    rush_length = e.slider("Rush lasts (minutes)", 30, max_rush, min(120, max_rush), 30)
    run = st.form_submit_button("Run SUMO scenario", type="primary")

output = Path("outputs/sumo_demo")
if run:
    scenario = SumoScenario(duration * 60, normal, rush, rush_start * 60, rush_length)
    try:
        with st.spinner("Running Eclipse SUMO…"):
            measures, speeds = run_sumo(scenario, output)
        st.session_state["sumo_playback_step"] = 0
        st.session_state.pop("sumo_forecast", None)
        st.success(f"SUMO completed {len(speeds)} five-minute intervals.")
    except (RuntimeError, ValueError, OSError) as error:
        st.error(str(error))

csv_path = output / "sensor_speeds.csv"
measures_path = output / "edge_measures.csv"
scenario_path = output / "scenario.json"
if not csv_path.is_file() or not measures_path.is_file() or not scenario_path.is_file():
    st.stop()

speeds = pd.read_csv(csv_path, index_col=0, parse_dates=True)
measures = pd.read_csv(measures_path)
saved_scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
st.subheader("Road playback")
st.slider("Five-minute interval", 0, len(speeds) - 1, key="sumo_playback_step")
step = st.session_state["sumo_playback_step"]
advance, jump = st.columns(2)
if advance.button("Advance five minutes", disabled=step >= len(speeds) - 1):
    st.session_state["sumo_playback_step"] = min(step + 1, len(speeds) - 1)
    st.rerun()
if jump.button("Jump to rush period"):
    st.session_state["sumo_playback_step"] = min(saved_scenario["rush_start_minutes"] // 5,
                                                  len(speeds) - 1)
    st.rerun()
now = speeds.index[step]
st.caption(f"Simulated time: {now:%H:%M} · measurements through this interval only")
current = measures[measures["minute"] == (step + 1) * 5].set_index("edge")
columns = st.columns(3)
for column, edge in zip(columns, EDGES):
    reading = current.loc[edge]
    with column:
        st.markdown(f"**{edge.title()}**")
        st.metric("Speed", f"{reading['speed_mph']:.1f} mph")
        st.metric("Flow", f"{reading['flow_veh_5min']:.0f} vehicles / 5 min")
        st.caption(f"Occupancy {reading['occupancy_pct']:.1f}%")
st.line_chart(speeds.iloc[:step + 1], height=300)
st.caption("The road narrows from two lanes to one. Increased demand creates a queue and reduced speed.")
recent = speeds["bottleneck"].iloc[max(0, step - 2):step + 1]
if len(recent) == 3 and recent.lt(25).all():
    st.warning("Simulated congestion: bottleneck speed stayed below 25 mph for 15 minutes.")

with st.expander("Flow and occupancy"):
    flow = measures.pivot(index="minute", columns="edge", values="flow_veh_5min")
    st.line_chart(flow.iloc[:step + 1], height=240)
    st.dataframe(measures[measures["minute"] <= (step + 1) * 5].tail(12),
                 hide_index=True, width="stretch")

st.download_button("Download SUMO sensor speeds", csv_path.read_bytes(),
                   "sumo_sensor_speeds.csv", "text/csv")
st.download_button("Download SUMO speed, flow and occupancy", measures_path.read_bytes(),
                   "sumo_edge_measures.csv", "text/csv")

st.subheader("Train and evaluate on SUMO data")
if len(speeds) < 120:
    st.warning("Run at least 10 hours to train the forecasting demo (120 five-minute readings).")
else:
    sensor = st.selectbox("Road edge", list(EDGES), index=1)
    if st.button("Train demo forecaster"):
        with st.spinner("Fitting the forecast model and evaluating the held-out period…"):
            st.session_state["sumo_forecast"] = evaluate_sensor(speeds, sensor, threshold_mph=25.0)
    result = st.session_state.get("sumo_forecast")
    if result is not None and result.sensor != sensor:
        result = None
    if result is not None:
        st.dataframe(result.metrics, hide_index=True, width="stretch")
        st.metric("Congestion episode F1", f"{result.episodes['f1']:.3f}")
        st.caption("Chronological 70/10/20 split. The 25 mph threshold is an illustrative "
                   "scenario setting; results are not comparable with METR-LA.")
        chart = result.predictions[["actual_15min", "baseline_15min", "model_15min"]]
        st.line_chart(chart.loc[result.split["test_start"]:], height=280)
st.caption("Open the generated SUMO road animation with: "
           "`sumo-gui -c outputs/sumo_demo/demo.sumocfg`. "
           "The dashboard uses the same scenario's measured sensor export.")
