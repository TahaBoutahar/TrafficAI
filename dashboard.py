from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from traffic_vision.config import load_config
from traffic_vision.feedback import deterministic_feedback, measured_summary, ollama_feedback


ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config" / "default.yaml"
METRICS_PATH = ROOT / "models" / "traffic_yolov8n_metrics.json"

st.set_page_config(page_title="Traffic Vision Console", page_icon="🚦", layout="wide")
st.markdown(
    """
    <style>
    .block-container {max-width: 1440px; padding-top: 1.6rem; padding-bottom: 3rem;}
    [data-testid="stSidebar"] {border-right: 1px solid #e5e7eb;}
    [data-testid="stMetric"] {background: #fff; border: 1px solid #e5e7eb;
        border-radius: 10px; padding: 14px 16px;}
    div.stButton > button {border-radius: 8px; font-weight: 650; min-height: 2.75rem;}
    .status-note {border-left: 3px solid #2563eb; background: #eff6ff;
        padding: .75rem 1rem; border-radius: 0 8px 8px 0; color: #1e3a5f;}
    </style>
    """,
    unsafe_allow_html=True,
)


def read_csv(path: Path | None) -> pd.DataFrame:
    return pd.read_csv(path) if path and path.exists() and path.stat().st_size else pd.DataFrame()


def result_file(output: Path, suffix: str) -> Path | None:
    return next(output.glob(f"*_{suffix}"), None)


def render_feedback(report, vehicles, tickets, use_ollama, ollama_model):
    summary = measured_summary(
        report,
        vehicles.to_dict("records") if not vehicles.empty else [],
        tickets.to_dict("records") if not tickets.empty else [],
    )
    if use_ollama:
        try:
            text = ollama_feedback(summary, ollama_model)
            st.caption(f"Local analysis by Ollama · {ollama_model}")
        except RuntimeError as error:
            st.warning(f"{error}. Using measured fallback feedback.")
            text = deterministic_feedback(summary)
    else:
        text = deterministic_feedback(summary)
    st.markdown(text)


def render_results(report, use_ollama, ollama_model):
    output = Path(report["output_directory"])
    vehicles = read_csv(result_file(output, "vehicles.csv"))
    tickets = read_csv(result_file(output, "tickets.csv"))
    crossings = read_csv(result_file(output, "crossings.csv"))

    st.subheader("Analysis result")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tracked IDs", report.get("vehicles", 0))
    k2.metric("Processed frames", report.get("processed_frames", 0))
    k3.metric("Review candidates", report.get("ticket_candidates", 0))
    k4.metric("Runtime", f"{report.get('elapsed_seconds', 0):.1f} s")

    overview_tab, tickets_tab, records_tab, system_tab = st.tabs(
        ["Overview", "Violation review", "Tracks & events", "System"]
    )
    with overview_tab:
        left, right = st.columns([1.55, 1], gap="large")
        with left:
            st.markdown("#### Annotated video")
            annotated = Path(report["video"]) if report.get("video") else None
            if annotated and annotated.exists():
                st.video(str(annotated))
            else:
                st.info("No recording saved.")
        with right:
            st.markdown("#### Operational feedback")
            render_feedback(report, vehicles, tickets, use_ollama, ollama_model)
            if not report.get("metric_calibration"):
                st.markdown(
                    '<div class="status-note">Speed is approximate: this camera has no metric '
                    "calibration. Possible-speeding events cannot support enforcement.</div>",
                    unsafe_allow_html=True,
                )
        if not vehicles.empty:
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.markdown("#### Tracks by class")
                st.bar_chart(vehicles["class"].value_counts(), color="#2563eb")
            with c2:
                st.markdown("#### Final track states")
                st.bar_chart(vehicles["final_state"].value_counts(), color="#0f766e")

    with tickets_tab:
        st.markdown("#### Evidence queue")
        st.caption("Candidates are measurements for human review, not automatically issued fines.")
        if tickets.empty:
            st.info(
                "No rule triggered. Enable speeding or parking review in the sidebar. "
                "Wrong-way rules require camera-specific lines in config/default.yaml."
            )
        else:
            preferred = ["ticket_id", "status", "type", "class", "time_s",
                         "measured_speed_kmh", "limit_kmh", "dwell_seconds",
                         "observed_direction", "allowed_direction"]
            visible = [column for column in preferred if column in tickets.columns]
            st.dataframe(tickets[visible], width="stretch", hide_index=True)
            st.markdown("#### Evidence frames")
            columns = st.columns(2)
            for index, row in enumerate(tickets.head(8).to_dict("records")):
                evidence = Path(str(row.get("evidence", "")))
                if evidence.exists():
                    columns[index % 2].image(
                        str(evidence),
                        caption=f"{row['ticket_id']} · {row['type']} · {row['status']}",
                    )

    with records_tab:
        if vehicles.empty:
            st.info("No vehicle tracks were retained.")
        else:
            st.markdown("#### Vehicle tracks")
            st.dataframe(vehicles, width="stretch", hide_index=True)
        with st.expander(f"Line crossings ({len(crossings)})"):
            if crossings.empty:
                st.caption("No configured line was crossed.")
            else:
                st.dataframe(crossings, width="stretch", hide_index=True)

    with system_tab:
        st.markdown("#### Runtime and calibration")
        st.json(report)
        if METRICS_PATH.exists():
            training = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            st.markdown("#### Custom detector test metrics")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Precision", f"{training['precision']:.1%}")
            m2.metric("Recall", f"{training['recall']:.1%}")
            m3.metric("mAP@50", f"{training['map50']:.1%}")
            m4.metric("mAP@50–95", f"{training['map50_95']:.1%}")
    st.download_button(
        "Download JSON report", json.dumps(report, indent=2),
        "traffic_report.json", "application/json",
    )


st.title("Traffic Vision Console")
st.caption("Analyze a held-out dataset video, uploaded clip, or live camera.")
dataset_videos = sorted((ROOT / "datasets" / "test_videos").glob("*.mp4"))

with st.sidebar:
    st.header("Analysis setup")
    source_mode = st.selectbox("Source", ["Dataset video", "Upload", "Live camera"])
    selected_video = uploaded = None
    camera_source, live_duration = "0", 60
    if source_mode == "Dataset video":
        if dataset_videos:
            selected_video = st.selectbox("Video", dataset_videos, format_func=lambda path: path.name)
        else:
            st.warning("No dataset videos are available.")
    elif source_mode == "Upload":
        uploaded = st.file_uploader("Video file", type=["mp4", "mov", "avi", "mkv"])
    else:
        camera_source = st.text_input("Camera index or URL", "0")
        live_duration = st.number_input("Duration (seconds)", 5, 3600, 60, 5)

    st.divider()
    st.subheader("Detector")
    detector = st.selectbox("Model", ["Premade YOLOv8s", "Premade YOLOv8n", "Custom CCTV"])
    profile = st.selectbox("Hardware profile", ["auto", "low", "balanced", "quality"])
    confidence = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)

    st.divider()
    st.subheader("Violation review")
    tickets_enabled = st.toggle("Enable review candidates", True)
    speed_review = st.checkbox("Possible speeding", True, disabled=not tickets_enabled)
    speed_limit = st.number_input("Speed threshold (km/h)", 5.0, 200.0, 50.0, 5.0,
                                  disabled=not tickets_enabled or not speed_review)
    approximate_speed = st.checkbox(
        "Allow uncalibrated speed review", True,
        disabled=not tickets_enabled or not speed_review,
        help="Creates calibration_required candidates, never enforcement-ready tickets.",
    )
    parking_review = st.checkbox("Parked-vehicle review", False, disabled=not tickets_enabled)
    parking_seconds = st.number_input(
        "Parking dwell threshold (seconds)", 1.0, 3600.0, 10.0, 1.0,
        disabled=not tickets_enabled or not parking_review,
    )
    with st.expander("Calibration and feedback"):
        pixels_per_meter = st.number_input("Fallback pixels per metre", 1.0, 1000.0, 100.0)
        use_ollama = st.checkbox("Ollama feedback", False)
        ollama_model = st.text_input("Ollama model", "llama3.2:3b", disabled=not use_ollama)
    analyze = st.button("Run analysis", type="primary", width="stretch")

if source_mode == "Dataset video" and selected_video:
    st.markdown("#### Selected dataset video")
    st.video(str(selected_video))
elif source_mode == "Upload" and uploaded:
    st.markdown("#### Selected upload")
    st.video(uploaded)
elif source_mode == "Live camera":
    st.info("Live preview appears here after analysis starts.")

if analyze:
    # Ultralytics is intentionally imported only after the user starts a run;
    # keeping it out of initial page load makes the dashboard responsive.
    from traffic_vision.pipeline import TrafficPipeline

    if source_mode == "Dataset video" and selected_video:
        video_source = selected_video
    elif source_mode == "Upload" and uploaded:
        suffix = Path(uploaded.name).suffix
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            temp.write(uploaded.getbuffer())
            video_source = temp.name
    elif source_mode == "Live camera" and camera_source.strip():
        video_source = camera_source.strip()
    else:
        st.error("Choose a valid video source first.")
        st.stop()

    config = load_config(CONFIG_PATH)
    config.hardware.profile = profile
    config.detection.confidence = confidence
    config.calibration.pixels_per_meter = pixels_per_meter
    config.output.directory = tempfile.mkdtemp(prefix="traffic_vision_")
    if detector == "Custom CCTV":
        config.hardware.model = "models/traffic_yolov8n.pt"
        config.detection.vehicle_classes = [0, 1, 2, 3]
    else:
        config.hardware.model = "yolov8s.pt" if detector.endswith("YOLOv8s") else "yolov8n.pt"
        config.detection.vehicle_classes = [2, 3, 5, 7]
    config.tickets.enabled = tickets_enabled
    config.tickets.speed_limit_kmh = float(speed_limit) if speed_review else None
    config.tickets.allow_uncalibrated_speed_review = approximate_speed
    config.tickets.review_all_parked = parking_review
    config.tickets.parking_grace_seconds = float(parking_seconds)

    pipeline = TrafficPipeline(config, ROOT)
    st.caption(f"Runtime: {pipeline.runtime.description} · {pipeline.runtime.profile} · "
               f"{Path(pipeline.runtime.model).name}")
    progress_slot, preview_slot = st.empty(), st.empty()

    def progress(frame, total):
        if total:
            progress_slot.progress(min(frame / total, 1.0), text=f"Analyzing frame {frame}/{total}")

    def live_preview(frame, frame_no, time_s):
        preview_slot.image(frame, channels="BGR", caption=f"Live · {time_s:.1f}s · frame {frame_no}")

    try:
        with st.spinner("Detecting, tracking, and evaluating rules…"):
            report = pipeline.run(
                video_source, progress=progress,
                frame_callback=live_preview if source_mode == "Live camera" else None,
                max_seconds=float(live_duration) if source_mode == "Live camera" else None,
            )
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        st.error(f"Analysis failed: {error}")
        st.stop()
    progress_slot.empty()
    st.session_state["traffic_report"] = report
    st.session_state["traffic_use_ollama"] = use_ollama
    st.session_state["traffic_ollama_model"] = ollama_model
    st.success("Analysis complete")

if "traffic_report" in st.session_state:
    render_results(
        st.session_state["traffic_report"],
        st.session_state.get("traffic_use_ollama", False),
        st.session_state.get("traffic_ollama_model", "llama3.2:3b"),
    )
