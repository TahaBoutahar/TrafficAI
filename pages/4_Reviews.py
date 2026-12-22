"""Review candidates from the selected SUMO recording."""

import csv
import gzip
import io
import json
import streamlit as st
from traffic_vision.violations import (
    PRESETS,
    KINDS,
    reviews,
    run_path,
)


@st.cache_data(max_entries=8, show_spinner=False)
def cases_for(content):
    return json.loads(gzip.decompress(content))["cases"]


def clock(seconds):
    return f"{seconds//60:02d}:{seconds%60:02d}"


options = {key: PRESETS[key] for key in ("bologna", "cologne", "ingolstadt")}
wanted = st.query_params.get("run", "bologna")
if wanted not in options:
    wanted = "bologna"
key = st.selectbox(
    "SUMO simulation",
    list(options),
    index=list(options).index(wanted),
    format_func=options.get,
)
if key != wanted:
    st.query_params.from_dict({"run": key})
    st.rerun()
content = run_path(key).read_bytes()
cases = cases_for(content)
history = reviews(content)
st.markdown(f"[← City traffic](./?run={key})")
st.title("Ticket review")
st.write(
    "Check the recorded SUMO readings before deciding whether to flag a case. Decisions stay local and never issue a fine."
)
a, b, c = st.columns(3)
a.metric(
    "Pending", sum(history.get(i, "Pending") == "Pending" for i in range(len(cases)))
)
b.metric("Speeding", sum(r["type"] == "speeding" for r in cases))
c.metric("Red-light crossings", sum(r["type"] == "red_light" for r in cases))
focus = st.query_params.get("case", "")
status = st.radio(
    "Review status",
    ["Pending", "Flagged", "Dismissed", "All"],
    index=3 if focus else 0,
    horizontal=True,
    key=f"status-{key}-{focus}",
)
subset = [
    i
    for i in range(len(cases))
    if status == "All" or history.get(i, "Pending") == status
]
category = st.selectbox(
    "Violation type", ["All", *KINDS.values()], key=f"type-{key}-{focus}"
)
if category != "All":
    subset = [i for i in subset if KINDS[cases[i]["type"]] == category]
if subset:
    start = next((j for j, i in enumerate(subset) if str(i) == focus), 0)

    def label(i):
        r = cases[i]
        return f"{clock(r['time'])} · Vehicle {r['id']} · {KINDS[r['type']]} · Near junction {r['junction']}"

    i = st.selectbox(
        "Candidate",
        subset,
        index=start,
        format_func=label,
        key=f"pick-{key}-{status}-{focus}",
    )
    case = cases[i]
    with st.container(border=True):
        st.subheader(f"{KINDS[case['type']]} · Vehicle {case['id']}")
        st.caption(
            f"Near junction {case['junction']} · From the {case['direction'].lower()} · {history.get(i,'Pending')}"
        )
        if "score" in case:
            st.caption(
                f"ML score {case['score']:.3f} out of 1. Higher scores indicate a stronger match to the simulated training examples."
            )
        if case["type"] == "speeding":
            st.write(
                f"The limit is {case['limit']} km/h. Both readings exceeded the {case['limit']+5:g} km/h review threshold."
            )
            x, y = st.columns(2)
            x.metric(clock(case["time"] - 2), f"{case['previous']:.2f} km/h")
            y.metric(clock(case["time"]), f"{case['kmh']:.2f} km/h")
        else:
            signal = (
                "The recording includes a signal change. Verify the crossing time."
                if case.get("transition")
                else "The light was red throughout the interval."
            )
            st.write(
                f"{signal} The vehicle moved from {case['before_line']} m before the line to {case['past_line']} m beyond it."
            )
        st.link_button("Show vehicle on the map", f"/?run={key}&case={i}")
        for col, (title, outcome) in zip(
            st.columns(3),
            [
                ("Flag for follow-up", "Flagged"),
                ("Dismiss", "Dismissed"),
                ("Reopen", "Pending"),
            ],
        ):
            if outcome != history.get(i, "Pending") and col.button(
                title, key=f"{key}-{i}-{outcome}"
            ):
                reviews(content, (i, outcome))
                st.rerun()
else:
    st.info("No matching violations. Try another review status or simulation.")
report = io.StringIO()
writer = csv.writer(report)
writer.writerow(
    [
        "time",
        "vehicle",
        "violation",
        "nearest_junction",
        "from",
        "previous_kmh",
        "speed_kmh",
        "decision",
    ]
)
for i, r in enumerate(cases):
    writer.writerow(
        [
            clock(r["time"]),
            r["id"],
            KINDS[r["type"]],
            r["junction"],
            r["direction"],
            r["previous"],
            r["kmh"],
            history.get(i, "Pending"),
        ]
    )
st.download_button(
    "Export review report", report.getvalue(), f"{key}-violations.csv", "text/csv"
)
