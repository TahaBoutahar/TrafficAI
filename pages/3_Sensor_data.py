"""Local dashboard for the sensor forecasting core."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from traffic_vision.forecasting import evaluate_sensor, load_speeds, predict_latest, quality_report
from traffic_vision.rag import DocumentSearch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "datasets" / "raw" / "METR-LA.csv"
st.set_page_config(page_title="Traffic Forecast", page_icon="🚦", layout="wide")
st.title("Traffic speed forecast")
st.caption("METR-LA sensor readings · chronological evaluation · speeds in mph")

path = st.text_input("Sensor data CSV or HDF5", str(DEFAULT_DATA))
if not Path(path).is_file():
    st.info("Place METR-LA.csv in datasets/raw/ or select another sensor data file.")
    st.stop()


@st.cache_data(show_spinner="Reading sensor data…")
def read_data(filename: str, modified: float) -> pd.DataFrame:
    return load_speeds(filename)


try:
    data = read_data(path, Path(path).stat().st_mtime)
except (ValueError, OSError, ImportError) as error:
    st.error(f"Could not read sensor data: {error}")
    st.stop()

with st.sidebar:
    st.page_link("pages/1_SUMO_Lab.py", label="SUMO traffic lab", icon="🚦")
    st.header("Forecast setup")
    sensor = st.selectbox("Sensor", list(data.columns))
    threshold = st.number_input("Congestion threshold (mph)", 5.0, 70.0, 35.0, 1.0)
    duration = st.number_input("Minimum congestion duration (minutes)", 5, 120, 15, 5)
    run = st.button("Evaluate sensor", type="primary", width="stretch")

quality = quality_report(data)
st.subheader("Data quality")
c1, c2, c3 = st.columns(3)
c1.metric("Sensors", len(data.columns))
c2.metric("Five-minute readings", len(data))
c3.metric("Missing or zero readings", f"{quality['missing_pct'].mean():.1f}% avg")
st.caption(f"Period: {data.index.min()} to {data.index.max()}. Zero readings are treated as missing sensor values.")
with st.expander("Sensor quality table"):
    st.dataframe(quality, width="stretch")
if quality.loc[sensor, "possibly_frozen"]:
    st.warning("This sensor has only one distinct nonzero speed; its readings may be frozen.")
series = data[sensor].where(data[sensor].gt(0))
recent, daily, weekly = st.tabs(["Recent readings", "Daily profile", "Weekly profile"])
with recent:
    st.line_chart(series.tail(7 * 24 * 12), height=280)
with daily:
    daily_profile = series.groupby([data.index.hour, data.index.minute]).mean()
    daily_profile.index = [f"{hour:02d}:{minute:02d}" for hour, minute in daily_profile.index]
    st.line_chart(daily_profile, height=280)
with weekly:
    weekly_profile = series.groupby(data.index.day_of_week).mean()
    weekly_profile.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    st.bar_chart(weekly_profile, height=280)

if run:
    try:
        st.session_state["forecast_result"] = evaluate_sensor(
            data, sensor, threshold_mph=float(threshold), min_duration_minutes=int(duration)
        )
    except (ValueError, KeyError, ArithmeticError) as error:
        st.error(f"Evaluation failed: {error}")
        st.stop()

result = st.session_state.get("forecast_result")
if result is not None:
    st.subheader(f"Evaluation · sensor {result.sensor}")
    latest = predict_latest(data, result)
    st.caption(f"Forecasts from the last available reading ({data.index[-1]}), not live traffic.")
    f1, f2, f3 = st.columns(3)
    for column, horizon in zip((f1, f2, f3), ("15min", "30min", "60min")):
        column.metric(f"+{horizon} speed", f"{latest[horizon]:.1f} mph")
    st.caption(f"Train ends {result.split['train_end']}; validation ends {result.split['validation_end']}. "
               "The last chronological portion is held out for testing.")
    st.dataframe(result.metrics, width="stretch", hide_index=True)
    e1, e2, e3 = st.columns(3)
    e1.metric("Observed episodes", result.episodes["observed_episodes"])
    e2.metric("Predicted episodes", result.episodes["predicted_episodes"])
    e3.metric("Episode F1", f"{result.episodes['f1']:.3f}")
    st.caption(f"Predicted-episode threshold {result.episodes['prediction_threshold_mph']:.1f} mph "
               "selected on validation data; episode F1 measured only on held-out test data.")
    horizon = st.selectbox("Forecast horizon", ["15min", "30min", "60min"])
    view = result.predictions[[f"actual_{horizon}", f"baseline_{horizon}",
                               f"model_{horizon}"]].loc[result.split["test_start"]:].head(7 * 24 * 12)
    st.line_chart(view, height=340)
    with st.expander("Where the 60-minute model struggles"):
        period_rows = [{"period": name, **scores} for name, scores in result.diagnostics["periods"].items()]
        st.dataframe(pd.DataFrame(period_rows), width="stretch", hide_index=True)
        st.caption("Five high-error one-hour windows on the held-out test period; these are not labeled incidents.")
        st.dataframe(pd.DataFrame(result.diagnostics["five_high_error_windows"]), width="stretch", hide_index=True)
        st.caption(result.diagnostics["holiday_analysis"])
    st.download_button("Download forecast CSV", result.predictions.to_csv().encode(),
                       f"forecast_{result.sensor}.csv", "text/csv")

st.subheader("Traffic measurement documents")
question = st.text_input("Ask about speed, flow, occupancy, congestion, or reliability")
if question:
    response = DocumentSearch(ROOT / "corpus" / "traffic_sources.json").answer(question)
    st.markdown(response["answer"])
    if response["abstained"]:
        st.caption("No unsupported explanation was generated.")
