import os
import requests
import pandas as pd
from datetime import datetime, timezone
from xml.sax.saxutils import escape

def generate_daily_sitrep(alerts_df: pd.DataFrame, media_df: pd.DataFrame) -> str:
    """Creates an official-style NPCCHH Daily Heat-Health Situation Report (SitRep) in Markdown."""
    ts = alerts_df["timestamp_ist"].iloc[0] if not alerts_df.empty else "N/A"
    red_df = alerts_df[alerts_df["hhewi_score"] >= 85.0]
    orange_df = alerts_df[(alerts_df["hhewi_score"] >= 65.0) & (alerts_df["hhewi_score"] < 85.0)]
    yellow_df = alerts_df[(alerts_df["hhewi_score"] >= 40.0) & (alerts_df["hhewi_score"] < 65.0)]

    lines = [
        "# TAMIL NADU NPCCHH — DAILY HEAT-HEALTH SURVEILLANCE SITREP",
        f"**Generated At:** {ts}",
        f"**Summary:** {len(red_df)} RED | {len(orange_df)} ORANGE | {len(yellow_df)} YELLOW Districts",
        "",
        "## 1. Priority Action Districts (HHEWI >= 65)",
    ]

    priority = alerts_df[alerts_df["hhewi_score"] >= 65.0]
    if priority.empty:
        lines.append("- No districts currently in ORANGE or RED emergency threshold.")
    else:
        for _, r in priority.iterrows():
            lines.append(
                f"- **{r['district']} ({r['zone']})**: {r['alert_level']} | "
                f"HHEWI: **{r['hhewi_score']}/100** | Max Temp: {r['today_max_c']}°C | "
                f"WBGT: {r['wbgt_proxy_c']}°C | Media Signals: {r['media_mentions']}"
            )

    lines.append("")
    lines.append("## 2. Top 5 Hottest Districts by WBGT Proxy")
    top_wbgt = alerts_df.sort_values("wbgt_proxy_c", ascending=False).head(5)
    for _, r in top_wbgt.iterrows():
        lines.append(
            f"- **{r['district']}**: WBGT {r['wbgt_proxy_c']}°C (Max {r['today_max_c']}°C, RH {r['relative_humidity_pct']}%)"
        )

    lines.append("")
    lines.append("## 3. Verified Vernacular Event-Based Signals (Tamil & English)")
    if media_df.empty:
        lines.append("- No HRI media incidents detected in the current window.")
    else:
        for _, m in media_df.head(10).iterrows():
            lines.append(f"- **[{m['district']}]** ({m['event_category']}): {m['title']} — *{m['source']}*")

    lines.append("")
    lines.append("---")
    lines.append("*This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.*")
    return "\n".join(lines)

def generate_rss_feed(alerts_df: pd.DataFrame, output_path: str = "data/alerts_feed.xml") -> None:
    """Generates a standard RSS 2.0 XML feed for Orange/Red alerts (zero API keys needed)."""
    now_rfc = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S +0000")
    priority = alerts_df[alerts_df["hhewi_score"] >= 40.0].head(15)

    items_xml = []
    for _, r in priority.iterrows():
        title = escape(f"[{r['alert_level']}] {r['district']} — HHEWI {r['hhewi_score']}/100")
        desc = escape(
            f"Max Temp: {r['today_max_c']}C | WBGT Proxy: {r['wbgt_proxy_c']}C | "
            f"Humidity: {r['relative_humidity_pct']}% | Media Signals: {r['media_mentions']}"
        )
        guid = escape(f"tn-heatsentinel-{r['district']}-{r['timestamp_ist']}")
        items_xml.append(
            f"    <item>\n"
            f"      <title>{title}</title>\n"
            f"      <description>{desc}</description>\n"
            f"      <guid isPermaLink=\"false\">{guid}</guid>\n"
            f"      <pubDate>{now_rfc}</pubDate>\n"
            f"    </item>"
        )

    rss = (
        '<?xml version="1.0" encoding="UTF-8" ?>\n'
        '<rss version="2.0">\n'
        '  <channel>\n'
        '    <title>TN-HeatSentinel NPCCHH Alerts</title>\n'
        '    <link>https://github.com/tn-heatsentinel</link>\n'
        '    <description>Automated Heat-Related Illness Early Warning Feed for Tamil Nadu</description>\n'
        f'    <lastBuildDate>{now_rfc}</lastBuildDate>\n'
        + "\n".join(items_xml)
        + '\n  </channel>\n</rss>\n'
    )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(rss)

def dispatch_optional_ntfy(alerts_df: pd.DataFrame) -> str:
    """Optional zero-key push notification via ntfy.sh if NTFY_TOPIC env var is set."""
    topic = os.getenv("NTFY_TOPIC", "").strip()
    if not topic:
        return "SitRep & RSS XML updated locally (no external webhook configured)."

    urgent = alerts_df[alerts_df["hhewi_score"] >= 65.0]
    if urgent.empty:
        return "No Orange/Red alerts to push."

    summary = ", ".join([f"{r['district']} ({r['hhewi_score']})" for _, r in urgent.iterrows()])
    try:
        requests.post(
            f"https://ntfy.sh/{topic}",
            data=f"TN-HeatSentinel Alert: {summary}".encode("utf-8"),
            headers={"Title": "NPCCHH Heat-Health Alert", "Priority": "high"},
            timeout=10,
        )
        return f"Pushed alert to ntfy.sh/{topic}"
    except Exception as e:
        return f"ntfy push skipped: {e}"
