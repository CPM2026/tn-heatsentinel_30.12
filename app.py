import os
import sys
import json
import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.run_pipeline import main as run_pipeline

st.set_page_config(
    page_title="TN-HeatSentinel | NPCCHH HRI Surveillance",
    page_icon="🌡️",
    layout="wide",
)

st.title("🌡️ TN-HeatSentinel: AI-Enabled HRI Early Warning & Surveillance")
st.caption(
    "Zero-API-Key Hybrid Surveillance: Tamil/English Semantic NLP + Open-Meteo WBGT Hazard + 38-District Polygon Choropleth | NPCCHH Tamil Nadu"
)

alerts_path = os.path.join(ROOT_DIR, "data", "live_alerts.csv")
media_path = os.path.join(ROOT_DIR, "data", "media_signals.csv")
sitrep_path = os.path.join(ROOT_DIR, "data", "daily_sitrep.md")
geojson_path = os.path.join(ROOT_DIR, "data", "boundaries", "tn_districts.geojson")

# Run pipeline on first boot if live_alerts.csv is missing
if not os.path.exists(alerts_path):
    with st.spinner("Running initial weather, Tamil media NLP & risk fusion..."):
        run_pipeline()

col_btn, col_dl, col_info = st.columns([1.1, 1.3, 3.6])
with col_btn:
    if st.button("🔄 Refresh Live Feeds", use_container_width=True):
        with st.spinner("Fetching live Open-Meteo weather & Tamil news RSS..."):
            run_pipeline()
        st.rerun()

alerts_df = pd.read_csv(alerts_path)
media_df = pd.read_csv(media_path) if os.path.exists(media_path) else pd.DataFrame()
sitrep_text = open(sitrep_path, encoding="utf-8").read() if os.path.exists(sitrep_path) else ""

with col_dl:
    st.download_button(
        label="📄 Download NPCCHH SitRep",
        data=sitrep_text,
        file_name="TN_NPCCHH_Heat_SitRep.md",
        mime="text/markdown",
        use_container_width=True,
    )

with col_info:
    ts = alerts_df["timestamp_ist"].iloc[0] if not alerts_df.empty else "N/A"
    st.info(f"**Last Updated:** {ts} | **Districts:** {len(alerts_df)} | **Active Media Signals:** {len(media_df)}")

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

def score_to_rgba(score: float) -> list:
    if score >= 85:
        return [220, 38, 38, 185]     # Red
    elif score >= 65:
        return [234, 88, 12, 185]     # Orange
    elif score >= 40:
        return [234, 179, 8, 175]     # Yellow
    return [22, 163, 74, 150]         # Green

# Merge live risk metrics directly into GeoJSON feature properties for Choropleth rendering
score_lookup = alerts_df.set_index("district").to_dict(orient="index")
with open(geojson_path, "r", encoding="utf-8") as f:
    tn_geojson = json.load(f)

for feat in tn_geojson["features"]:
    dist_name = feat["properties"]["district"]
    info = score_lookup.get(dist_name, {})
    hhewi = float(info.get("hhewi_score", 0.0))
    feat["properties"]["hhewi_score"] = hhewi
    feat["properties"]["alert_level"] = info.get("alert_level", "GREEN (Normal)")
    feat["properties"]["today_max_c"] = info.get("today_max_c", "N/A")
    feat["properties"]["wbgt_proxy_c"] = info.get("wbgt_proxy_c", "N/A")
    feat["properties"]["media_mentions"] = int(info.get("media_mentions", 0))
    feat["properties"]["fill_color"] = score_to_rgba(hhewi)

left_col, right_col = st.columns([1.15, 1])

with left_col:
    st.subheader("🗺️ Tamil Nadu 38-District HHEWI Choropleth Map")
    view_state = pdk.ViewState(latitude=10.85, longitude=78.55, zoom=6.2, pitch=0)

    poly_layer = pdk.Layer(
        "GeoJsonLayer",
        data=tn_geojson,
        pickable=True,
        stroked=True,
        filled=True,
        extruded=False,
        get_fill_color="properties.fill_color",
        get_line_color=[255, 255, 255, 140],
        line_width_min_pixels=1.2,
    )

    tooltip = {
        "html": "<b>{district}</b> ({zone})<br/>"
                "Alert: <b>{alert_level}</b><br/>"
                "HHEWI Score: <b>{hhewi_score}/100</b><br/>"
                "Max Temp: {today_max_c} °C | WBGT: {wbgt_proxy_c} °C<br/>"
                "Media Signals: {media_mentions}",
        "style": {"backgroundColor": "#0f172a", "color": "white"},
    }
    st.pydeck_chart(pdk.Deck(layers=[poly_layer], initial_view_state=view_state, tooltip=tooltip))

with right_col:
    st.subheader("📊 District Risk Ranking (HHEWI 0–100)")
    display_cols = [
        "district", "zone", "today_max_c", "wbgt_proxy_c",
        "media_mentions", "hhewi_score", "alert_level"
    ]
    st.dataframe(alerts_df[display_cols], use_container_width=True, height=430)

st.divider()

tab1, tab2 = st.tabs(["📰 Vernacular Event-Based Surveillance Feed", "📋 Automated NPCCHH Daily SitRep"])

with tab1:
    if media_df.empty:
        st.write("No active HRI media signals matched in the current RSS window.")
    else:
        st.dataframe(
            media_df[["district", "event_category", "severity_score", "semantic_confidence", "matched_keywords", "source", "title", "url"]],
            use_container_width=True,
        )

with tab2:
    st.markdown(sitrep_text)

st.caption("Disclaimer: This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.")
