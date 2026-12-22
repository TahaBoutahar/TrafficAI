"""Everyday TrafficAI home. The research tools remain in pages/."""

import base64
import json
from traffic_vision.violations import PRESETS, run_path, reviews
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "traffic_vision/web"
st.set_page_config(
    page_title="TrafficAI · Road conditions",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def home():
    st.html((WEB / "style.css").resolve())
    resco = "https://github.com/LucasAlegre/sumo-rl/tree/main/sumo_rl/nets/RESCO/"
    cities = {
        "bologna": (
            "Bologna, Italy",
            "https://github.com/DLR-TS/sumo-scenarios/tree/main/bologna/joined",
        ),
        "cologne": ("Cologne, Germany", resco + "cologne8"),
        "ingolstadt": ("Ingolstadt, Germany", resco + "ingolstadt21"),
    }
    key = st.query_params.get("run", st.query_params.get("map", "bologna"))
    if key not in cities:
        key = "bologna"
    with st.container(key="networks"):
        for col, name in zip(st.columns(len(cities)), cities):
            if col.button(
                cities[name][0].split(",")[0],
                width="stretch",
                type="primary" if name == key else "secondary",
            ):
                st.query_params.from_dict({"run": name})
                st.rerun()
    source = run_path(key).read_bytes()
    focus = st.query_params.get("case", "")
    junction = st.components.v2.component(
        "trafficai_junction",
        html=(WEB / "home.html").read_text(),
        js=(WEB / "app.js").read_text(),
        isolate_styles=False,
    )
    scores = json.loads((WEB / "context_results.json").read_text())
    overlays = {city: row.pop("replay") for city, row in scores.items()}
    junction(
        data=dict(
            compressed=base64.b64encode(source).decode("ascii"),
            runKey=key,
            contextScores=scores,
            contextReplay=overlays[key],
            showUpgrade=st.query_params.get("view") == "upgrade",
            summary=json.loads((WEB / "city_scores.json").read_text()),
            extension=json.loads((WEB / "analyst_extension.json").read_text()),
            showExtended=st.query_params.get("view") == "training",
            showViolations=st.query_params.get("view") == "violations",
            decisions=reviews(source),
            focus=int(focus) if focus.isdecimal() and len(focus) < 8 else -1,
            showForecast=st.query_params.get("view") == "forecast",
            scenario=PRESETS.get(key, "Custom"),
        ),
        key="road_view_" + key,
    )
    if key in cities:
        st.caption(
            f"SUMO scenario · [{cities[key][0]}]({cities[key][1]}) · Simulated traffic with repeated demand schedules."
        )


home_page = st.Page(home, title="Traffic overview", default=True)
page = st.navigation(
    [
        home_page,
        st.Page("pages/1_SUMO_Lab.py", title="SUMO lab", url_path="SUMO_Lab"),
        st.Page("pages/2_Supervisor.py", title="Supervisor", url_path="Supervisor"),
        st.Page(
            "pages/3_Sensor_data.py", title="Sensor analysis", url_path="Sensor_data"
        ),
        st.Page("pages/4_Reviews.py", title="Ticket review", url_path="Reviews"),
    ],
    position="hidden",
)
if page.url_path and page.url_path != "Reviews":
    st.page_link(home_page, label="← Traffic overview")
page.run()
