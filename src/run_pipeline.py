import sys
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.ingest_weather import fetch_tn_weather
from src.ingest_tamil_media import fetch_tamil_media_signals
from src.event_clusterer import cluster_events_dfs
from src.risk_engine import fuse_risk_scores
from src.alert_dispatcher import generate_daily_sitrep, generate_rss_feed, dispatch_optional_ntfy
from src.geo_builder import build_boundaries

def main():
    vuln_path = os.path.join(ROOT_DIR, "data", "static_vulnerability.csv")
    boundaries_dir = os.path.join(ROOT_DIR, "data", "boundaries")
    weather_out = os.path.join(ROOT_DIR, "data", "weather_latest.csv")
    media_out = os.path.join(ROOT_DIR, "data", "media_signals.csv")
    alerts_out = os.path.join(ROOT_DIR, "data", "live_alerts.csv")
    sitrep_out = os.path.join(ROOT_DIR, "data", "daily_sitrep.md")
    rss_out = os.path.join(ROOT_DIR, "data", "alerts_feed.xml")

    if not os.path.exists(os.path.join(boundaries_dir, "tn_blocks.geojson")):
        build_boundaries(vuln_path, boundaries_dir)

    weather_df = fetch_tn_weather(vuln_path)
    weather_df.to_csv(weather_out, index=False)

    raw_media_df = fetch_tamil_media_signals(vuln_path)
    # Apply Health Sentinel Section 3.7 DFS Event Clustering
    clustered_media_df = cluster_events_dfs(raw_media_df)
    clustered_media_df.to_csv(media_out, index=False)

    alerts_df = fuse_risk_scores(weather_df, clustered_media_df, vuln_path)
    alerts_df.to_csv(alerts_out, index=False)

    sitrep_md = generate_daily_sitrep(alerts_df, clustered_media_df)
    with open(sitrep_out, "w", encoding="utf-8") as f:
        f.write(sitrep_md)
    generate_rss_feed(alerts_df, rss_out)
    dispatch_optional_ntfy(alerts_df)

    return alerts_df, clustered_media_df, sitrep_md

if __name__ == "__main__":
    main()
