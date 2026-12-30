from ingest_weather import fetch_tn_weather
from ingest_tamil_media import fetch_tamil_media_signals
from risk_engine import fuse_risk_scores

def main():
    print("1/3 Fetching Open-Meteo weather & computing WBGT for 38 TN districts...")
    weather_df = fetch_tn_weather("data/static_vulnerability.csv")
    weather_df.to_csv("data/weather_latest.csv", index=False)

    print("2/3 Scanning Tamil & English news RSS feeds for HRI signals...")
    media_df = fetch_tamil_media_signals("data/static_vulnerability.csv")
    media_df.to_csv("data/media_signals.csv", index=False)

    print("3/3 Fusing Hazard, Media EBS, Vulnerability & Persistence into HHEWI...")
    alerts_df = fuse_risk_scores(weather_df, media_df, "data/static_vulnerability.csv")
    alerts_df.to_csv("data/live_alerts.csv", index=False)

    print("Pipeline completed successfully.")
    print(alerts_df[["district", "today_max_c", "wbgt_proxy_c", "media_mentions", "hhewi_score", "alert_level"]].head(5))

if __name__ == "__main__":
    main()
