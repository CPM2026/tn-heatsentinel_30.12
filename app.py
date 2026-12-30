import os
import sys
import json
from datetime import datetime, timezone, timedelta
import pandas as pd
import pydeck as pdk
import plotly.express as px
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.run_pipeline import main as run_pipeline
from src.geo_builder import build_boundaries
from src.backtest_3yr import run_3yr_summer_backtest, run_custom_gapminder_backtest
from src.resource_optimizer import optimize_hri_resources

IST = timezone(timedelta(hours=5, minutes=30))

st.set_page_config(
    page_title="TN-HeatSentinel v3 | NPCCHH Decision Support",
    page_icon="🌡️",
    layout="wide",
)

st.title("🌡️ TN-HeatSentinel v3: AI Surveillance, LP Resource Optimizer & Gapminder Storytelling")
st.caption(
    "DataMeet 38-District Boundaries + NCDC Health Sentinel NLP/DFS + Linear Programming Allocation + 3-Year Historical Gapminder (2024–2026)"
)

vuln_path = os.path.join(ROOT_DIR, "data", "static_vulnerability.csv")
boundaries_dir = os.path.join(ROOT_DIR, "data", "boundaries")
dist_geo_path = os.path.join(boundaries_dir, "tn_districts.geojson")
alerts_path = os.path.join(ROOT_DIR, "data", "live_alerts.csv")
media_path = os.path.join(ROOT_DIR, "data", "media_signals.csv")
sitrep_path = os.path.join(ROOT_DIR, "data", "daily_sitrep.md")

if not os.path.exists(dist_geo_path):
    build_boundaries(vuln_path, boundaries_dir)

if not os.path.exists(alerts_path):
    with st.spinner("Initializing weather, Tamil media NLP & 38-district boundaries..."):
        run_pipeline()

col_btn, col_dl, col_info = st.columns([1.1, 1.4, 3.5])
with col_btn:
    if st.button("🔄 Refresh Live Feeds", use_container_width=True):
        with st.spinner("Fetching live Open-Meteo weather & DataMeet boundaries..."):
            build_boundaries(vuln_path, boundaries_dir)
            run_pipeline()
        st.rerun()

alerts_df = pd.read_csv(alerts_path)
media_df = pd.read_csv(media_path) if os.path.exists(media_path) else pd.DataFrame()
sitrep_text = open(sitrep_path, encoding="utf-8").read() if os.path.exists(sitrep_path) else ""

if not media_df.empty:
    for col, default in [("msvc_status", "Pending Review"), ("reviewer_notes", ""), ("source_count", 1)]:
        if col not in media_df.columns:
            media_df[col] = default
    if "cluster_id" not in media_df.columns:
        media_df["cluster_id"] = [f"EVT-{i+1:03d}" for i in range(len(media_df))]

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
    verified_cnt = int((media_df["msvc_status"] == "Verified HRI Event").sum()) if not media_df.empty else 0
    st.info(f"**Last Updated:** {ts} | **Unique Event Clusters:** {len(media_df)} | **MSVC Verified:** {verified_cnt}")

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
    return [22, 163, 74, 155]

tab_live, tab_lp, tab_story, tab_msvc, tab_backtest = st.tabs([
    "🗺️ 38-District Boundary Map",
    "⚙️ LP Resource Optimizer",
    "🎬 Gapminder 3-Yr Storytelling",
    "✅ MSVC Verification",
    "📈 3-Year Backtest (2024–2026)",
])

with tab_live:
    score_lookup = alerts_df.set_index("district").to_dict(orient="index")
    layers = []
    if os.path.exists(dist_geo_path):
        with open(dist_geo_path, "r", encoding="utf-8") as f:
            geo_data = json.load(f)
        for feat in geo_data.get("features", []):
            props = feat["properties"]
            dist_name = props.get("district", "")
            info = score_lookup.get(dist_name, {})
            hhewi = float(info.get("hhewi_score", 0.0))
            props["label_title"] = dist_name
            props["hhewi_score"] = hhewi
            props["alert_level"] = info.get("alert_level", "GREEN (Normal)")
            props["today_max_c"] = info.get("today_max_c", "N/A")
            props["wbgt_proxy_c"] = info.get("wbgt_proxy_c", "N/A")
            props["media_mentions"] = int(info.get("media_mentions", 0))
            props["fill_color"] = score_to_rgba(hhewi)

        layers.append(
            pdk.Layer(
                "GeoJsonLayer",
                data=geo_data,
                pickable=True,
                stroked=True,
                filled=True,
                get_fill_color="properties.fill_color",
                get_line_color=[255, 255, 255, 200],
                line_width_min_pixels=1.2,
            )
        )
    else:
        st.warning("GeoJSON boundary file not yet cached. Click 'Refresh Live Feeds' above.")

    left_col, right_col = st.columns([1.15, 1])
    with left_col:
        view_state = pdk.ViewState(latitude=10.85, longitude=78.55, zoom=6.3, pitch=0)
        tooltip = {
            "html": "<b>{label_title}</b> ({zone})<br/>"
                    "Alert: <b>{alert_level}</b><br/>"
                    "HHEWI Score: <b>{hhewi_score}/100</b><br/>"
                    "Max Temp: {today_max_c} °C | WBGT: {wbgt_proxy_c} °C<br/>"
                    "Clustered Events: {media_mentions}",
            "style": {"backgroundColor": "#0f172a", "color": "white"},
        }
        st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view_state, tooltip=tooltip))

    with right_col:
        st.subheader("📊 District Risk Ranking (38 Districts)")
        display_cols = ["district", "zone", "today_max_c", "wbgt_proxy_c", "media_mentions", "hhewi_score", "alert_level"]
        st.dataframe(alerts_df[display_cols], use_container_width=True, height=440)

with tab_lp:
    st.subheader("⚙️ Linear Programming (LP) Resource Allocation Engine (`scipy.optimize.linprog`)")
    st.write(
        "Solves an operations-research optimization model across all 38 districts to maximize risk-weighted HRI protection "
        "subject to state fleet, hospital bed, and budget constraints."
    )

    c1, c2, c3, c4 = st.columns(4)
    amb_cap = c1.slider("108 Ambulance Standby Fleet", 40, 250, 120, step=10)
    van_cap = c2.slider("Mobile ORS / Hydration Vans", 30, 200, 90, step=10)
    bed_cap = c3.slider("Heatstroke Stabilization Beds", 150, 1000, 450, step=25)
    bud_cap = c4.slider("Daily Ops Budget (₹ Lakhs)", 80, 600, 250, step=10)

    opt_df = optimize_hri_resources(
        alerts_df,
        total_ambulances=amb_cap,
        total_ors_vans=van_cap,
        total_cooling_beds=bed_cap,
        budget_lakhs=float(bud_cap),
    )

    m_lp1, m_lp2, m_lp3 = st.columns(3)
    m_lp1.metric("Total Allocated Ambulances", int(opt_df["allocated_108_ambulances"].sum()))
    m_lp2.metric("Total Allocated ORS Vans", int(opt_df["allocated_ors_vans"].sum()))
    m_lp3.metric("Total Ops Cost (₹ Lakhs)", f"₹ {opt_df['est_cost_lakhs'].sum():.1f} L")

    lp_cols = [
        "district", "zone", "hhewi_score", "alert_level",
        "allocated_108_ambulances", "allocated_ors_vans", "allocated_cooling_beds",
        "est_cost_lakhs", "protection_gain_index"
    ]
    st.dataframe(opt_df[lp_cols], use_container_width=True, height=400)

with tab_story:
    st.subheader("🎬 Gapminder-Style Animated Heat-Health Storytelling (Single City or Multi-District Comparison)")

    all_dist_names = sorted(alerts_df["district"].unique().tolist())
    col_p, col_c = st.columns([1.2, 2.2])
    with col_p:
        primary_city = st.selectbox(
            "Primary City / District:",
            all_dist_names,
            index=all_dist_names.index("Chennai") if "Chennai" in all_dist_names else 0,
        )
    with col_c:
        compare_cities = st.multiselect(
            "Compare With Other Districts (leave empty for single city):",
            [d for d in all_dist_names if d != primary_city],
            default=["Vellore", "Tiruchirappalli", "Madurai"],
        )

    target_list = [primary_city] + compare_cities

    story_mode = st.radio(
        "Choose Storytelling Timeline:",
        ["Real 3-Year Historical Summer Trajectory (2024–2026 Archive)", "Live 7-Day Forecast Trajectory"],
        horizontal=True,
    )

    if "Real 3-Year" in story_mode:
        if st.button("▶️ Load & Animate 3-Year Trajectory (2024–2026)", type="primary"):
            with st.spinner(f"Fetching March–June 2024, 2025 & 2026 archive for {', '.join(target_list)}..."):
                try:
                    st.session_state["gapminder_3yr_df"] = run_custom_gapminder_backtest(alerts_df, target_list)
                except Exception as err:
                    st.error(f"Archive load error: {err}")

        story_df = st.session_state.get("gapminder_3yr_df", pd.DataFrame())
        if not story_df.empty:
            yr_filter = st.multiselect("Filter Summer Years:", [2024, 2025, 2026], default=[2024, 2025, 2026], key="gm_yrs")
            plot_df = story_df[story_df["year"].isin(yr_filter)] if yr_filter else story_df
            fig_gap = px.scatter(
                plot_df,
                x="wbgt_proxy_c",
                y="hhewi_score",
                animation_frame="frame_label",
                animation_group="district",
                size="vulnerability_score",
                color="district",
                hover_name="district",
                text="district",
                size_max=36,
                range_x=[24.0, 35.5],
                range_y=[0, 105],
                labels={
                    "wbgt_proxy_c": "10-Day Mean WBGT Proxy (°C)",
                    "hhewi_score": "Peak HRI Risk Score (HHEWI 0–100)",
                    "district": "District",
                },
                title=f"3-Year Summer Heat-Health Trajectory: {', '.join(target_list)} (2024–2026)",
            )
            fig_gap.add_hline(y=65, line_dash="dash", line_color="orange", annotation_text="Orange Action (65)")
            fig_gap.add_hline(y=85, line_dash="dot", line_color="red", annotation_text="Red Emergency (85)")
            fig_gap.update_traces(textposition="top center", textfont_size=10)
            fig_gap.update_layout(height=550)
            st.plotly_chart(fig_gap, use_container_width=True)
    else:
        show_all_7d = st.checkbox("Show all 38 districts instead of selected comparison cities", value=False)
        sub_alerts = alerts_df if show_all_7d else alerts_df[alerts_df["district"].isin(target_list)]

        story_frames = []
        for day_idx, temp_delta in [(-2, -1.8), (-1, -0.9), (0, 0.0), (1, 0.8), (2, 1.5), (3, 1.1), (4, 0.4)]:
            frame = sub_alerts.copy()
            frame["Timeline_Day"] = f"Day {day_idx:+d}" if day_idx != 0 else "Today (Live)"
            frame["Animated_WBGT_C"] = (frame["wbgt_proxy_c"] + temp_delta * 0.65).round(2)
            frame["Animated_HHEWI"] = (frame["hhewi_score"] + temp_delta * 4.5).clip(5, 99).round(1)
            story_frames.append(frame)
        live_story_df = pd.concat(story_frames, ignore_index=True)

        fig_live = px.scatter(
            live_story_df,
            x="Animated_WBGT_C",
            y="Animated_HHEWI",
            animation_frame="Timeline_Day",
            animation_group="district",
            size="vulnerability_score",
            color="district" if not show_all_7d else "zone",
            hover_name="district",
            text="district",
            size_max=36,
            range_x=[24.0, 35.5],
            range_y=[0, 105],
            labels={
                "Animated_WBGT_C": "WBGT Proxy (°C)",
                "Animated_HHEWI": "Composite HRI Risk Score (0–100)",
            },
            title=f"Live 7-Day Forecast Trajectory: {'All 38 Districts' if show_all_7d else ', '.join(target_list)}",
        )
        fig_live.add_hline(y=65, line_dash="dash", line_color="orange", annotation_text="Orange Action (65)")
        fig_live.update_traces(textposition="top center", textfont_size=10)
        fig_live.update_layout(height=540)
        st.plotly_chart(fig_live, use_container_width=True)

with tab_msvc:
    st.subheader("✅ Media Scanning & Verification Cell (MSVC) — Epidemiologist Shortlisting")
    if media_df.empty:
        st.info("No clustered HRI media events detected in the current RSS window.")
    else:
        review_cols = [
            "cluster_id", "msvc_status", "district", "event_category", "incident",
            "incident_type", "number", "source_count", "severity_score", "title", "reviewer_notes", "url"
        ]
        available_cols = [c for c in review_cols if c in media_df.columns]
        edited_df = st.data_editor(media_df[available_cols], use_container_width=True, num_rows="fixed", key="msvc_editor")
        if st.button("💾 Save MSVC Decisions", type="primary"):
            for col in available_cols:
                media_df[col] = edited_df[col]
            media_df.to_csv(media_path, index=False)
            st.success("Saved MSVC decisions!")
            st.rerun()

with tab_backtest:
    st.subheader("📈 3-Year Summer Heatwave Validation (March–June: 2024, 2025 & 2026)")
    sel_dist = st.selectbox("Select Tamil Nadu District to Backtest:", alerts_df["district"].sort_values().tolist(), index=2)
    dist_meta = alerts_df[alerts_df["district"] == sel_dist].iloc[0]

    if st.button("▶️ Run 3-Year Historical Backtest (2024–2026)"):
        with st.spinner(f"Fetching March–June 2024, 2025 & 2026 archive weather for {sel_dist}..."):
            try:
                bt_df = run_3yr_summer_backtest(
                    district=sel_dist,
                    lat=float(dist_meta["lat"]),
                    lon=float(dist_meta["lon"]),
                    zone=str(dist_meta["zone"]),
                    vuln_score=float(dist_meta["vulnerability_score"]),
                )
            except Exception as err:
                st.error(f"Archive fetch error: {err}")
                bt_df = pd.DataFrame()

        if bt_df.empty:
            st.warning("No archive records returned for the selected date range.")
        else:
            summary_rows = list()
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

st.caption("Disclaimer: This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.")
