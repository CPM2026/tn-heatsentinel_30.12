import os
import sys
import json
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.run_pipeline import main as run_pipeline
from src.geo_builder import build_boundaries
from src.backtest_3yr import run_3yr_summer_backtest

st.set_page_config(
    page_title="TN-HeatSentinel v3 | NPCCHH HRI Surveillance",
    page_icon="🌡️",
    layout="wide",
)

st.title("🌡️ TN-HeatSentinel v3: AI-Enabled HRI Early Warning & Surveillance")
st.caption(
    "Zero-API-Key Hybrid Surveillance: District & Block Polygon Choropleth + Tamil/English NLP + 3-Year Summer Backtest (2024–2026)"
)

vuln_path = os.path.join(ROOT_DIR, "data", "static_vulnerability.csv")
boundaries_dir = os.path.join(ROOT_DIR, "data", "boundaries")
alerts_path = os.path.join(ROOT_DIR, "data", "live_alerts.csv")
media_path = os.path.join(ROOT_DIR, "data", "media_signals.csv")
sitrep_path = os.path.join(ROOT_DIR, "data", "daily_sitrep.md")

if not os.path.exists(os.path.join(boundaries_dir, "tn_blocks.geojson")):
    build_boundaries(vuln_path, boundaries_dir)

if not os.path.exists(alerts_path):
    with st.spinner("Initializing weather, Tamil media NLP & polygon boundaries..."):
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
    st.info(f"**Last Updated:** {ts} | **Districts:** 38 | **Sub-District Blocks:** 190 | **Media Signals:** {len(media_df)}")

# KPI Metrics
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
        return [220, 38, 38, 185]
    elif score >= 65:
        return [234, 88, 12, 185]
    elif score >= 40:
        return [234, 179, 8, 175]
    return [22, 163, 74, 150]

tab_live, tab_backtest, tab_media, tab_sitrep = st.tabs([
    "🗺️ Live Choropleth Map (District & Block)",
    "📈 3-Year Historical Backtest (2024–2026)",
    "📰 Vernacular Tamil/English EBS Feed",
    "📋 Automated NPCCHH Daily SitRep",
])

with tab_live:
    granularity = st.radio(
        "Select Map Granularity:",
        ["District Level (38 Districts)", "Sub-District Block Level (190 Blocks)"],
        horizontal=True,
    )

    score_lookup = alerts_df.set_index("district").to_dict(orient="index")
    geo_file = "tn_districts.geojson" if "District Level" in granularity else "tn_blocks.geojson"
    with open(os.path.join(boundaries_dir, geo_file), "r", encoding="utf-8") as f:
        geo_data = json.load(f)

    for feat in geo_data["features"]:
        props = feat["properties"]
        dist_name = props["district"]
        info = score_lookup.get(dist_name, {})
        base_hhewi = float(info.get("hhewi_score", 0.0))

        # Adjust block HHEWI using sub-district local vulnerability delta
        if "block_id" in props:
            dist_vuln = float(info.get("vulnerability_score", 70.0))
            block_vuln = float(props.get("vulnerability_score", dist_vuln))
            hhewi = round(float(np.clip(base_hhewi + 0.25 * (block_vuln - dist_vuln), 0, 100)), 1)
            props["label_title"] = props["block_id"]
        else:
            hhewi = base_hhewi
            props["label_title"] = dist_name

        props["hhewi_score"] = hhewi
        props["alert_level"] = "RED (Emergency)" if hhewi >= 85 else ("ORANGE (Action)" if hhewi >= 65 else ("YELLOW (Watch)" if hhewi >= 40 else "GREEN (Normal)"))
        props["today_max_c"] = info.get("today_max_c", "N/A")
        props["wbgt_proxy_c"] = info.get("wbgt_proxy_c", "N/A")
        props["media_mentions"] = int(info.get("media_mentions", 0))
        props["fill_color"] = score_to_rgba(hhewi)

    left_col, right_col = st.columns([1.15, 1])
    with left_col:
        view_state = pdk.ViewState(latitude=10.85, longitude=78.55, zoom=6.2, pitch=0)
        poly_layer = pdk.Layer(
            "GeoJsonLayer",
            data=geo_data,
            pickable=True,
            stroked=True,
            filled=True,
            extruded=False,
            get_fill_color="properties.fill_color",
            get_line_color=[255, 255, 255, 140],
            line_width_min_pixels=1.0,
        )
        tooltip = {
            "html": "<b>{label_title}</b> ({zone})<br/>"
                    "Alert: <b>{alert_level}</b><br/>"
                    "HHEWI Score: <b>{hhewi_score}/100</b><br/>"
                    "Max Temp: {today_max_c} °C | WBGT: {wbgt_proxy_c} °C<br/>"
                    "Media Signals: {media_mentions}",
            "style": {"backgroundColor": "#0f172a", "color": "white"},
        }
        st.pydeck_chart(pdk.Deck(layers=[poly_layer], initial_view_state=view_state, tooltip=tooltip))

    with right_col:
        st.subheader("📊 District Risk Ranking")
        display_cols = ["district", "zone", "today_max_c", "wbgt_proxy_c", "media_mentions", "hhewi_score", "alert_level"]
        st.dataframe(alerts_df[display_cols], use_container_width=True, height=440)

with tab_backtest:
    st.subheader("📈 3-Year Summer Heatwave Validation (March–June: 2024, 2025 & 2026)")
    st.write("Validates HHEWI alert thresholds against historical Open-Meteo archive data across all 3 summers (zero API keys).")

    sel_dist = st.selectbox("Select Tamil Nadu District to Backtest:", alerts_df["district"].sort_values().tolist(), index=2)
    dist_meta = alerts_df[alerts_df["district"] == sel_dist].iloc[0]

    if st.button("▶️ Run 3-Year Historical Backtest (2024–2026)"):
        with st.spinner(f"Fetching March–June 2024, 2025 & 2026 archive weather for {sel_dist}..."):
            bt_df = run_3yr_summer_backtest(
                district=sel_dist,
                lat=float(dist_meta["lat"]),
                lon=float(dist_meta["lon"]),
                zone=str(dist_meta["zone"]),
                vuln_score=float(dist_meta["vulnerability_score"]),
            )
        if bt_df.empty:
            st.warning("Could not retrieve historical archive data at this moment. Please retry.")
        else:
            summary_rows = []
            for yr, grp in bt_df.groupby("year"):
                summary_rows.append({
                    "Summer Year": yr,
                    "Peak Max Temp (°C)": grp["max_temp_c"].max(),
                    "Peak WBGT Proxy (°C)": grp["wbgt_proxy_c"].max(),
                    "Peak HHEWI Score": grp["hhewi_score"].max(),
                    "Yellow Watch Days (40–64)": int(((grp["hhewi_score"] >= 40) & (grp["hhewi_score"] < 65)).sum()),
                    "Orange/Red Action Days (>=65)": int((grp["hhewi_score"] >= 65).sum()),
                })
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

            bt_df["month_day"] = bt_df["date"].str.slice(5, 10)
            pivot_hhewi = bt_df.pivot(index="month_day", columns="year", values="hhewi_score")
            st.line_chart(pivot_hhewi)

with tab_media:
    if media_df.empty:
        st.write("No active HRI media signals matched in the current RSS window.")
    else:
        st.dataframe(
            media_df[["district", "event_category", "severity_score", "semantic_confidence", "matched_keywords", "source", "title", "url"]],
            use_container_width=True,
        )

with tab_sitrep:
    st.markdown(sitrep_text)

st.caption("Disclaimer: This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.")
