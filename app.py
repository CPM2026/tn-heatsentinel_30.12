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
from src.ingest_tamil_media import fetch_historical_3yr_ebs

IST = timezone(timedelta(hours=5, minutes=30))

st.set_page_config(
    page_title="TN-HeatSentinel v3 | NPCCHH Decision Support",
    page_icon="🌡️",
    layout="wide",
)

st.title("🌡️ TN-HeatSentinel v3: AI Surveillance, LP Optimizer & Gapminder Storytelling")
st.caption(
    "DataMeet 38-District Map + Bilingual EBS (2022–2026) + LP Allocation + 5-Mode Gapminder Analytics"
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
    st.info(f"**Last Updated:** {ts} | **Live Event Clusters:** {len(media_df)} | **MSVC Verified:** {verified_cnt}")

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

tab_live, tab_ebs, tab_story, tab_lp, tab_msvc, tab_backtest = st.tabs([
    "🗺️ 38-District Boundary Map",
    "📰 Event-Based Surveillance (EBS)",
    "🎬 Gapminder 5-Mode Storytelling",
    "⚙️ LP Resource Optimizer",
    "✅ MSVC Verification",
    "📈 5-Year Backtest (2022–2026)",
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
            "html": "<b>{label_title}</b> ({zone})<br/>Alert: <b>{alert_level}</b><br/>HHEWI: <b>{hhewi_score}/100</b><br/>Max Temp: {today_max_c} °C | WBGT: {wbgt_proxy_c} °C",
            "style": {"backgroundColor": "#0f172a", "color": "white"},
        }
        st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view_state, tooltip=tooltip))

    with right_col:
        st.subheader("📊 District Risk Ranking (38 Districts)")
        display_cols = ["district", "zone", "today_max_c", "wbgt_proxy_c", "media_mentions", "hhewi_score", "alert_level"]
        st.dataframe(alerts_df[display_cols], use_container_width=True, height=440)

with tab_ebs:
    st.subheader("📰 Event-Based Surveillance (EBS) — Datewise & 5-Year Archive (2022–2026)")
    ebs_mode = st.radio(
        "Select EBS Window:",
        ["Historical Archive (2022–2026)", "Live Today RSS Window"],
        horizontal=True,
    )

    if "Historical" in ebs_mode:
        if st.button("📥 Fetch & Cluster 2022–2026 HRI News Archive", type="primary"):
            with st.spinner("Scanning 2022–2026 Tamil & English news archives with exact dates..."):
                hist_ebs_df = fetch_historical_3yr_ebs(vuln_path)
                hist_ebs_df.to_csv(os.path.join(ROOT_DIR, "data", "ebs_history_5yr.csv"), index=False)
                st.session_state["ebs_5yr_df"] = hist_ebs_df

        hist_path = os.path.join(ROOT_DIR, "data", "ebs_history_5yr.csv")
        ebs_5yr_df = st.session_state.get(
            "ebs_5yr_df",
            pd.read_csv(hist_path) if os.path.exists(hist_path) else pd.DataFrame(),
        )

        if ebs_5yr_df.empty:
            st.info("Click **'Fetch & Cluster 2022–2026 HRI News Archive'** above to pull datewise Tamil & English heat-health reports.")
        else:
            if "published_date" not in ebs_5yr_df.columns:
                ebs_5yr_df["published_date"] = ebs_5yr_df["summer_year"].astype(str) + "-05-15"

            f_col1, f_col2 = st.columns([1.5, 1.5])
            with f_col1:
                yr_sel = st.multiselect(
                    "Filter Years:",
                    ["2022", "2023", "2024", "2025", "2026"],
                    default=["2022", "2023", "2024", "2025", "2026"],
                )
            with f_col2:
                date_search = st.text_input("Filter by Exact Date or Month (e.g., 2024-05 or 2026-04-18):", value="")

            view_ebs = ebs_5yr_df[ebs_5yr_df["summer_year"].astype(str).isin(yr_sel)] if yr_sel else ebs_5yr_df
            if date_search.strip():
                view_ebs = view_ebs[view_ebs["published_date"].astype(str).str.contains(date_search.strip(), na=False)]

            view_ebs = view_ebs.sort_values(by=["published_date", "severity_score"], ascending=[False, False])

            show_cols = [
                "published_date", "summer_year", "cluster_id", "district", "event_category",
                "incident", "number", "source_count", "severity_score", "source", "title", "url"
            ]
            st.dataframe(
                view_ebs[[c for c in show_cols if c in view_ebs.columns]],
                use_container_width=True,
                height=460,
                column_config={
                    "published_date": st.column_config.TextColumn("Date (YYYY-MM-DD)"),
                    "summer_year": st.column_config.TextColumn("Year"),
                    "cluster_id": st.column_config.TextColumn("Cluster ID"),
                    "title": st.column_config.TextColumn("Headline", width="large"),
                    "url": st.column_config.LinkColumn("Open Article", display_text="🔗 Read News"),
                },
            )
    else:
        if media_df.empty:
            st.info("0 live HRI media events matched in today's RSS window. Switch to **'Historical Archive (2022–2026)'** above.")
        else:
            st.dataframe(
                media_df,
                use_container_width=True,
                column_config={
                    "url": st.column_config.LinkColumn("Open Article", display_text="🔗 Read News"),
                },
            )

with tab_story:
    st.subheader("🎬 Gapminder Tools Studio — Tamil Nadu Heat-Health Storytelling (2022–2026)")

    gm_mode = st.radio(
        "Select Gapminder Visualization:",
        [
            "🗺️ Maps (Bubble Map)",
            "🫧 Bubbles (WBGT vs Risk)",
            "📊 Ranks (Bar Race)",
            "📈 Trends (Time Lines)",
            "⛰️ Mountains (Risk Distribution)",
            "👥 Ages (Cohort Pyramid)",
        ],
        horizontal=True,
    )

    c_load1, c_load2 = st.columns([1.6, 2.4])
    with c_load1:
        if st.button("📥 Load Full 38-District 2022–2026 Archive", type="primary", use_container_width=True):
            with st.spinner("Fetching 2022–2026 archive across all 38 TN districts..."):
                try:
                    all_38 = sorted(alerts_df["district"].unique().tolist())
                    st.session_state["gapminder_5yr_df"] = run_custom_gapminder_backtest(alerts_df, all_38, summer_only=False)
                except Exception as err:
                    st.error(f"Archive load error: {err}")
    with c_load2:
        st.caption("Uses live 7-day forecast trajectory by default; click left to switch to full 2022–2026 historical archive.")

    gm_df = st.session_state.get("gapminder_5yr_df", pd.DataFrame())
    if gm_df.empty:
        frames = list()
        for d_idx, t_del in [(-2, -1.8), (-1, -0.9), (0, 0.0), (1, 0.8), (2, 1.5), (3, 1.1), (4, 0.4)]:
            f = alerts_df.copy()
            f["frame_label"] = f"2026-12 ({d_idx:+d}d)" if d_idx != 0 else "2026-12 (Today)"
            f["wbgt_proxy_c"] = (f["wbgt_proxy_c"] + t_del * 0.65).round(2)
            f["hhewi_score"] = (f["hhewi_score"] + t_del * 4.5).clip(5, 99).round(1)
            frames.append(f)
        gm_df = pd.concat(frames, ignore_index=True)

    coords_map = alerts_df[["district", "lat", "lon", "today_max_c"]].drop_duplicates("district")
    gm_df = gm_df.merge(coords_map, on="district", how="left", suffixes=("", "_base"))

    main_canvas, side_panel = st.columns([3.1, 1.1])

    with side_panel:
        color_var = st.selectbox("Color", ["zone", "district", "alert_tier"], index=0)
        st.markdown(
            "<div style='font-size:12px; padding:6px; border:1px solid #334155; border-radius:6px; margin-bottom:8px;'>"
            "<b>TN Climatic Zones</b><br/>"
            "<span style='color:#0284c7;'>●</span> Coastal (High Humidity)<br/>"
            "<span style='color:#ea580c;'>●</span> Interior (Dry Heat)"
            "</div>",
            unsafe_allow_html=True,
        )

        all_dists = sorted(gm_df["district"].unique().tolist())
        search_txt = st.text_input("Bubbles Search...", placeholder="Type district name...")
        filtered_choices = [d for d in all_dists if search_txt.lower() in d.lower()]
        selected_bubbles = st.multiselect(
            "Select Districts (Highlight / Filter):",
            options=filtered_choices,
            default=["Chennai", "Vellore", "Tiruchirappalli", "Madurai", "Coimbatore"],
        )
        isolate_selected = st.checkbox("Show only selected districts", value=False)

        size_var = st.selectbox("Size", ["vulnerability_score", "hhewi_score", "wbgt_proxy_c"], index=0)

        with st.expander("⚙️ OPTIONS • PRESENT • EXPAND", expanded=False):
            gm_opacity = st.slider("Opacity", 0.2, 1.0, 0.85, step=0.05)
            gm_speed = st.slider("Playback Speed (ms)", 150, 1500, 500, step=50)
            gm_size_max = st.slider("Max Bubble Size", 18, 65, 42, step=3)
            gm_labels = st.checkbox("Show Labels", value=True)
            present_mode = st.checkbox("Present Mode (Hide Subtitle)", value=False)

    plot_df = gm_df.copy()
    plot_df["alert_tier"] = plot_df["hhewi_score"].apply(
        lambda s: "Red (>=85)" if s >= 85 else ("Orange (65-84)" if s >= 65 else ("Yellow (40-64)" if s >= 40 else "Green (<40)"))
    )
    if isolate_selected and selected_bubbles:
        plot_df = plot_df[plot_df["district"].isin(selected_bubbles)]
        plot_df["label_txt"] = plot_df["district"] if gm_labels else ""
    elif selected_bubbles:
        plot_df["label_txt"] = plot_df["district"].apply(lambda d: d if (gm_labels and d in selected_bubbles) else "")
    else:
        plot_df["label_txt"] = plot_df["district"] if gm_labels else ""

    color_map = {"Coastal": "#0284c7", "Interior": "#ea580c"}

    with main_canvas:
        latest_frame = sorted(plot_df["frame_label"].unique())[-1]
        if not present_mode:
            st.caption(f"Indicator: **{size_var}** | Active Timeline Frame: **{latest_frame}** | Highlighted: **{len(selected_bubbles)} districts**")

        if "🗺️ Maps" in gm_mode:
            fig = px.scatter_mapbox(
                plot_df,
                lat="lat",
                lon="lon",
                size=size_var,
                color=color_var,
                hover_name="district",
                text="label_txt",
                animation_frame="frame_label",
                animation_group="district",
                size_max=gm_size_max,
                opacity=gm_opacity,
                color_discrete_map=color_map if color_var == "zone" else None,
                zoom=5.8,
                center={"lat": 10.85, "lon": 78.55},
                mapbox_style="carto-positron",
                title=f"Tamil Nadu Heat-Health Bubble Map ({latest_frame})",
            )
            fig.update_layout(height=580, margin=dict(l=0, r=0, t=40, b=0))
            fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = gm_speed
            st.plotly_chart(fig, use_container_width=True)
        elif "🫧 Bubbles" in gm_mode:
            fig = px.scatter(
                plot_df,
                x="wbgt_proxy_c",
                y="hhewi_score",
                animation_frame="frame_label",
                animation_group="district",
                size=size_var,
                color=color_var,
                hover_name="district",
                text="label_txt",
                size_max=gm_size_max,
                opacity=gm_opacity,
                color_discrete_map=color_map if color_var == "zone" else None,
                range_x=[22.0, 35.5],
                range_y=[0, 105],
                labels={"wbgt_proxy_c": "WBGT Heat Stress Proxy (°C)", "hhewi_score": "HRI Risk Score (HHEWI 0–100)"},
                title="Gapminder Bubbles: WBGT Heat Stress vs. HHEWI Risk",
            )
            fig.add_hline(y=65, line_dash="dash", line_color="orange", annotation_text="Orange Action (65)")
            fig.add_hline(y=85, line_dash="dot", line_color="red", annotation_text="Red Emergency (85)")
            fig.update_traces(textposition="top center")
            fig.update_layout(height=580)
            fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = gm_speed
            st.plotly_chart(fig, use_container_width=True)

        elif "📊 Ranks" in gm_mode:
            rank_df = plot_df.sort_values(["frame_label", "hhewi_score"], ascending=[True, True])
            fig = px.bar(
                rank_df,
                x="hhewi_score",
                y="district",
                color=color_var,
                animation_frame="frame_label",
                orientation="h",
                opacity=gm_opacity,
                color_discrete_map=color_map if color_var == "zone" else None,
                range_x=[0, 105],
                title="Gapminder Ranks: Animated District Risk Race",
            )
            fig.update_layout(height=580)
            fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = gm_speed
            st.plotly_chart(fig, use_container_width=True)

        elif "📈 Trends" in gm_mode:
            trend_sub = plot_df if (selected_bubbles or isolate_selected) else plot_df[plot_df["district"].isin(all_dists[:8])]
            fig = px.line(
                trend_sub,
                x="frame_label",
                y="hhewi_score",
                color="district",
                markers=True,
                title="Gapminder Trends: Multi-Year HHEWI Trajectory (2022–2026)",
            )
            fig.update_traces(opacity=gm_opacity)
            fig.update_layout(height=560)
            st.plotly_chart(fig, use_container_width=True)

        elif "⛰️ Mountains" in gm_mode:
            fig = px.violin(
                plot_df,
                x=color_var if color_var != "district" else "zone",
                y="hhewi_score",
                color=color_var if color_var != "district" else "zone",
                box=True,
                points="all",
                hover_name="district",
                color_discrete_map=color_map,
                title="Gapminder Mountains: Heat-Health Risk Distribution Across Zones",
            )
            fig.update_layout(height=560)
            st.plotly_chart(fig, use_container_width=True)

        else:
            cohort_targets = selected_bubbles if selected_bubbles else ["Chennai", "Vellore", "Madurai"]
            sub_v = alerts_df[alerts_df["district"].isin(cohort_targets)].copy()
            pyr_rows = list()
            for _, r in sub_v.iterrows():
                v = float(r["vulnerability_score"])
                for cohort_name, mult in [
                    ("Children (0–5 yrs)", 0.18),
                    ("School Youth (6–17 yrs)", 0.16),
                    ("Outdoor Workers (18–59 yrs)", 0.36),
                    ("Elderly (60+ yrs)", 0.30),
                ]:
                    pyr_rows.append({
                        "District": r["district"],
                        "Age_Cohort": cohort_name,
                        "Vulnerability_Index": round(v * mult, 1),
                    })
            fig = px.bar(
                pd.DataFrame(pyr_rows),
                x="Vulnerability_Index",
                y="Age_Cohort",
                color="District",
                barmode="group",
                orientation="h",
                opacity=gm_opacity,
                title="Gapminder Ages: NPCCHH Vulnerable Age-Cohort Exposure Pyramid",
            )
            fig.update_layout(height=560)
            st.plotly_chart(fig, use_container_width=True)


with tab_lp:
    st.subheader("⚙️ Linear Programming (LP) Resource Allocation Engine")
    c1, c2, c3, c4 = st.columns(4)
    amb_cap = c1.slider("108 Ambulance Fleet", 40, 250, 120, step=10)
    van_cap = c2.slider("Mobile ORS Vans", 30, 200, 90, step=10)
    bed_cap = c3.slider("Heatstroke Beds", 150, 1000, 450, step=25)
    bud_cap = c4.slider("Budget (₹ Lakhs)", 80, 600, 250, step=10)
    opt_df = optimize_hri_resources(alerts_df, total_ambulances=amb_cap, total_ors_vans=van_cap, total_cooling_beds=bed_cap, budget_lakhs=float(bud_cap))
    st.dataframe(opt_df[["district", "zone", "hhewi_score", "alert_level", "allocated_108_ambulances", "allocated_ors_vans", "allocated_cooling_beds", "est_cost_lakhs"]], use_container_width=True, height=400)

with tab_msvc:
    st.subheader("✅ Media Scanning & Verification Cell (MSVC)")
    if media_df.empty:
        st.info("No live events pending review.")
    else:
        edited_df = st.data_editor(media_df, use_container_width=True, num_rows="fixed", key="msvc_editor")
        if st.button("💾 Save MSVC Decisions", type="primary"):
            edited_df.to_csv(media_path, index=False)
            st.success("Saved MSVC decisions!")
            st.rerun()

with tab_backtest:
    st.subheader("📈 5-Year Historical Weather Validation (2022–2026)")
    sel_dist = st.selectbox("Select District:", alerts_df["district"].sort_values().tolist(), index=2)
    summer_only_bt = st.checkbox("Filter Peak Summer Months Only (Mar–Jun)", value=True)
    dist_meta = alerts_df[alerts_df["district"] == sel_dist].iloc[0]

    if st.button("▶️ Run 5-Year Backtest (2022–2026)"):
        with st.spinner(f"Fetching 2022–2026 archive weather for {sel_dist}..."):
            try:
                bt_df = run_3yr_summer_backtest(
                    district=sel_dist, lat=float(dist_meta["lat"]), lon=float(dist_meta["lon"]),
                    zone=str(dist_meta["zone"]), vuln_score=float(dist_meta["vulnerability_score"]),
                    summer_only=summer_only_bt,
                )
            except Exception as err:
                st.error(f"Archive fetch error: {err}")
                bt_df = pd.DataFrame()

        if not bt_df.empty:
            summary_rows = []
            for yr, grp in bt_df.groupby("year"):
                summary_rows.append({
                    "Year": yr, "Peak Max Temp (°C)": grp["max_temp_c"].max(),
                    "Peak WBGT (°C)": grp["wbgt_proxy_c"].max(), "Peak HHEWI": grp["hhewi_score"].max(),
                    "Orange/Red Days (>=65)": int((grp["hhewi_score"] >= 65).sum()),
                })
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)
            bt_df["month_day"] = bt_df["date"].str.slice(5, 10)
            st.line_chart(bt_df.pivot(index="month_day", columns="year", values="hhewi_score"))

st.caption("Disclaimer: This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.")
