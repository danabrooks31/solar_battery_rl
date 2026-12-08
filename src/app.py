"""Streamlit dashboard: compare battery controllers on the CityLearn 2022 district.
Run from the repo root:  streamlit run src/app.py
AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md."""
import pandas as pd
import streamlit as st

from simulate import CONTROLLERS, run_year
# [RUBRIC #2] Deployed model as a web app with a UI (10 pts): Streamlit dashboard,
# live at https://solar-battery-rl.streamlit.app/
st.set_page_config(page_title="Solar + Battery RL", layout="wide")
st.title("Solar + battery control with reinforcement learning")
st.write(
    "Five buildings with rooftop solar and batteries (CityLearn Challenge 2022). "
    "Each controller decides every hour how much to charge or discharge each battery. "
    "Scores are relative to doing nothing (= 1.000); lower is better."
)


@st.cache_data
def simulate(controller):
    return run_year(controller)


def by_day(frame):
    """Renumber a week of hourly rows so the x-axis shows days (0-7) instead of hours."""
    frame = frame.reset_index(drop=True)
    frame.index = frame.index / 24
    return frame


chosen = st.sidebar.multiselect("Controllers", CONTROLLERS, default=CONTROLLERS)
week = st.sidebar.slider("Week of the year", 1, 52, 26)

if not chosen:
    st.warning("Pick at least one controller.")
    st.stop()

battery_ctrl = st.sidebar.selectbox("Controller for battery plot", chosen, index=len(chosen) - 1)

results = {}
with st.spinner("Simulating one year per controller (about 20 s each, first time only)..."):
    for c in chosen:
        results[c] = simulate(c)

st.subheader("Yearly scores (lower is better)")
table = pd.DataFrame({c: k for c, (df, k) in results.items()}).T
table = table[["C", "G", "D", "score"]].rename(
    columns={"C": "Cost", "G": "Carbon", "D": "Grid shape", "score": "Score"})
st.dataframe(table.style.format("{:.3f}"))

start, end = (week - 1) * 168, week * 168

grid = pd.DataFrame({c: df["grid_kwh"].iloc[start:end].values for c, (df, k) in results.items()})
st.subheader(f"District grid use, week {week} (below 0 = exporting solar)")
st.line_chart(by_day(grid), x_label="Day of the week", y_label="Grid electricity (kWh per hour)")

batt = results[battery_ctrl][0].filter(like="battery").iloc[start:end]
batt.columns = [f"Building {i}" for i in range(1, 6)]
st.subheader(f"Battery charge, all buildings: {battery_ctrl}")
st.line_chart(by_day(batt), x_label="Day of the week", y_label="Battery charge (0 = empty, 1 = full)")

price = results[chosen[0]][0]["price"].iloc[start:end]
st.subheader("Electricity price")
st.line_chart(by_day(price), x_label="Day of the week", y_label="Price ($/kWh)")