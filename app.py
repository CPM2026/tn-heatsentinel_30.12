import os
import pandas as pd
import pydeck as pdk
import streamlit as st
from src.run_pipeline import main as run_pipeline

st.set_page_config(
    page_title="TN-HeatSentinel | NPCCHH HRI Surveillance",
    page_icon="🌡️",
    layout="wide",
)

st.title("🌡️ TN-HeatSentinel: AI-Enabled HRI Early Warning & Surveillance")
st.caption(
    "Hybrid Event-Based Surveillance (Tamil/English NLP) + Open-Meteo WBGT Hazard + Vulnerability Fusion | Modeled for NPCCHH Tamil Nadu"
)

# Ensure data exists on first boot
if not os.path.exists("data/live_alerts.csv"):
    with st.spinner("Running initial weather and Tamil media ingestion..."):
        run_pipeline()

col_btn, col_info = st.columns([1, 4])
with col_btn:
    if st.button("🔄 Refresh Live Feeds"):
        with st.spinner("Fetching live Open-Meteo weather & Tamil news RSS..."):
            run_pipeline()
        st.rerun()

alerts_df = pd.read_csv("data/live_alerts.csv")
media_df = pd.read_csv("data/media_signals.csv") if os.path.exists("data/media_signals.csv") else pd.DataFrame()

with col_info:
    ts = alerts_df["timestamp_ist"].iloc[0] if not alerts_df.empty else "N/A"
    st.info(f"**Last Updated:** {ts} | **Districts Monitored:** {len(alerts_df)} | **Active Media Signals:** {len(media_df)}")

# Top KPI Row
k1, k2, k3, k4 = st.columns(4)
red_orange = alerts_df[alerts_df["hhewi_score"] >= 65.0]
yellow = alerts_df[(alerts_df["hhewi_score"] >= 40.0) & (alerts_df["hhewi_score"] < 65.0)]
max_temp_row = alerts_df.loc[alerts_df["today_max_c"].idxmax()]
max_wbgt_row = alerts_df.loc[alerts_df["wbgt_proxy_c"].idxmax()]

k1.metric("Red / Orange Alert Districts", len(red_orange))
k2.metric("Yellow Watch Districts", len(yellow))
k3.metric("Peak Max Temp (TN)", f"{max_temp_row['today_max_c']} °C", max_temp_row["district"])
k4.metric("Peak WBGT Proxy (TN)", f"{max_wbgt_row['wbgt_proxy_c']} °C", max_wbgt_row["district"])

st.divider()

# Map + Priority District Table
left_col, right_col = st.columns([1.15, 1])

def score_to_rgb(score: float) -> list:
    if score >= 85:
        return [220, 38, 38, 200]     # Red
    elif score >= 65:
        return [234, 88, 12, 200]     # Orange
    elif score >= 40:
        return [234, 179, 8, 200]     # Yellow
    return [22, 163, 74, 180]         # Green

alerts_df["color"] = alerts_df["hhewi_score"].apply(score_to_rgb)
alerts_df["radius"] = alerts_df["hhewi_score"].apply(lambda s: max(12000, s * 280))

with left_col:
    st.subheader("🗺️ Tamil Nadu District HHEWI Risk Map")
    view_state = pdk.ViewState(latitude=10.85, longitude=78.65, zoom=6.2, pitch=0)
    scatter = pdk.Layer(
        "ScatterplotLayer",
        data=alerts_df,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_radius="radius",
        pickable=True,
    )
    tooltip = {
        "html": "<b>{district}</b> ({zone})<br/>"
                "Alert: <b>{alert_level}</b><br/>"
                "HHEWI Score: {hhewi_score}/100<br/>"
                "Max Temp: {today_max_c} °C | WBGT: {wbgt_proxy_c} °C<br/>"
                "Media Signals: {media_mentions}",
        "style": {"backgroundColor": "#1e293b", "color": "white"},
    }
    st.pydeck_chart(pdk.Deck(layers=[scatter], initial_view_state=view_state, tooltip=tooltip))

with right_col:
    st.subheader("📊 District Risk Ranking (HHEWI 0–100)")
    display_cols = [
        "district", "zone", "today_max_c", "wbgt_proxy_c",
        "media_mentions", "hhewi_score", "alert_level"
    ]
    st.dataframe(alerts_df[display_cols], use_container_width=True, height=430)

st.divider()

# Event-Based Media Surveillance Feed
st.subheader("📰 Vernacular Event-Based Surveillance (Tamil & English News Signals)")
if media_df.empty:
    st.write("No active HRI media signals matched in the current RSS window.")
else:
    st.dataframe(
        media_df[["district", "event_category", "severity_score", "matched_keywords", "source", "title", "url"]],
        use_container_width=True,
    )

st.caption("Disclaimer: This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.")
