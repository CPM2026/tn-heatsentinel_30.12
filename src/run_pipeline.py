import sys
import os

# Ensure repository root is on sys.path regardless of working directory
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.ingest_weather import fetch_tn_weather
from src.ingest_tamil_media import fetch_tamil_media_signals
from src.risk_engine import fuse_risk_scores
from src.alert_dispatcher import generate_daily_sitrep, generate_rss_feed, dispatch_optional_ntfy

def main():
    vuln_path = os.path.join(ROOT_DIR, "data", "static_vulnerability.csv")
    weather_out = os.path.join(ROOT_DIR, "data", "weather_latest.csv")
    media_out = os.path.join(ROOT_DIR, "data", "media_signals.csv")
    alerts_out = os.path.join(ROOT_DIR, "data", "live_alerts.csv")
    sitrep_out = os.path.join(ROOT_DIR, "data", "daily_sitrep.md")
    rss_out = os.path.join(ROOT_DIR, "data", "alerts_feed.xml")

    print("1/4 Fetching Open-Meteo weather & computing WBGT for 38 TN districts...")
    weather_df = fetch_tn_weather(vuln_path)
    weather_df.to_csv(weather_out, index=False)

    print("2/4 Scanning Tamil & English news RSS feeds with semantic classifier...")
    media_df = fetch_tamil_media_signals(vuln_path)
    media_df.to_csv(media_out, index=False)

    print("3/4 Fusing Hazard, Media EBS, Vulnerability & Persistence into HHEWI...")
    alerts_df = fuse_risk_scores(weather_df, media_df, vuln_path)
    alerts_df.to_csv(alerts_out, index=False)

    print("4/4 Generating NPCCHH Daily SitRep & RSS Alert Feed...")
    sitrep_md = generate_daily_sitrep(alerts_df, media_df)
    with open(sitrep_out, "w", encoding="utf-8") as f:
        f.write(sitrep_md)
    generate_rss_feed(alerts_df, rss_out)
    status = dispatch_optional_ntfy(alerts_df)
    print(status)

    return alerts_df, media_df, sitrep_md

if __name__ == "__main__":
    main()
