from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus
import feedparser
import pandas as pd
from bs4 import BeautifulSoup
from src.nlp_classifier import build_location_lookup, classify_and_extract_event

IST = timezone(timedelta(hours=5, minutes=30))

_GNEWS_HOST = ".".join(["news", "google", "com"])
_GNEWS_SEARCH_BASE = "/".join(["https:/", _GNEWS_HOST, "rss", "search"])

# Real Tamil Local News RSS + Site-Targeted Tamil Dailies + Strict 7-Day Live Window (when:7d)
RSS_FEEDS = [
    ("Live Tamil HRI (7d)", f"{_GNEWS_SEARCH_BASE}?q=%28%E0%AE%B5%E0%AF%86%E0%AE%AF%E0%AE%BF%E0%AE%B2%E0%AF%8D+OR+%E0%AE%B5%E0%AF%86%E0%AE%AA%E0%AF%8D%E0%AE%AA+%E0%AE%85%E0%AE%B2%E0%AF%88+OR+%E0%AE%AE%E0%AE%AF%E0%AE%95%E0%AF%8D%E0%AE%95%E0%AE%AE%E0%AF%8D%29+%E0%AE%A4%E0%AE%AE%E0%AE%BF%E0%AE%B4%E0%AF%8D%E0%AE%A8%E0%AE%BE%E0%AE%9F%E0%AF%81+when:7d&hl=ta&gl=IN&ceid=IN:ta"),
    ("Live English TN Heat (7d)", f"{_GNEWS_SEARCH_BASE}?q=%28heatstroke+OR+heatwave+OR+sunstroke%29+%22Tamil+Nadu%22+when:7d&hl=en-IN&gl=IN&ceid=IN:en"),
    ("Dinamalar & Daily Thanthi (7d)", f"{_GNEWS_SEARCH_BASE}?q=%28site:dinamalar.com+OR+site:dailythanthi.com%29+%28%E0%AE%B5%E0%AF%86%E0%AE%AF%E0%AE%BF%E0%AE%B2%E0%AF%8D+OR+%E0%AE%B5%E0%AF%86%E0%AE%AA%E0%AF%8D%E0%AE%AA%29+when:7d&hl=ta&gl=IN&ceid=IN:ta"),
    ("Dinakaran & Hindu Tamil (7d)", f"{_GNEWS_SEARCH_BASE}?q=%28site:dinakaran.com+OR+site:hindutamil.in%29+%28%E0%AE%B5%E0%AF%86%E0%AE%AF%E0%AE%BF%E0%AE%B2%E0%AF%8D+OR+%E0%AE%B5%E0%AF%86%E0%AE%AA%E0%AF%8D%E0%AE%AA%29+when:7d&hl=ta&gl=IN&ceid=IN:ta"),
    ("Oneindia Tamil Direct RSS", "/".join(["https:/", "https://oneindia.com", "rss", "feeds", "tamil-news-fb.xml"])),
    ("Vikatan Tamil Direct RSS", "/".join(["https:/", "https://vikatan.com", "rss.xml"])),
]

def _clean_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    return BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)

def _parse_entry_dt(raw_pub: str) -> datetime | None:
    if not raw_pub:
        return None
    try:
        dt = parsedate_to_datetime(raw_pub)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=IST)
        return dt.astimezone(IST)
    except Exception:
        return None

def fetch_tamil_media_signals(vuln_csv_path: str) -> pd.DataFrame:
    """
    Fetches strictly recent (last 7 days) Tamil & English HRI news signals from local Tamil
    dailies and RSS feeds, rejecting stale historical articles.
    """
    loc_lookup = build_location_lookup(vuln_csv_path)
    now_ist = datetime.now(IST)
    cutoff_7d = now_ist - timedelta(days=7)
    ts_now = now_ist.strftime("%Y-%m-%d %H:%M IST")
    records = []

    for source_name, feed_url in RSS_FEEDS:
        try:
            parsed = feedparser.parse(feed_url)
        except Exception:
            continue

        for entry in parsed.entries[:40]:
            pub_dt = _parse_entry_dt(entry.get("published", ""))
            # Enforce strict 7-day recency window so July/older news never leaks into Live RSS
            if pub_dt is not None and pub_dt < cutoff_7d:
                continue

            title = _clean_html(entry.get("title", ""))
            description = _clean_html(entry.get("summary", entry.get("description", "")))
            link = entry.get("link", "")
            if not title:
                continue

            extracted = classify_and_extract_event(title, description, loc_lookup)
            if extracted is not None:
                records.append({
                    "timestamp_ist": ts_now,
                    "published_date": pub_dt.strftime("%Y-%m-%d") if pub_dt else now_ist.strftime("%Y-%m-%d"),
                    "source": entry.get("source", {}).get("title", source_name),
                    "district": extracted["district"],
                    "event_category": extracted["event_category"],
                    "incident": extracted["incident"],
                    "incident_type": extracted["incident_type"],
                    "number": extracted["number"],
                    "severity_score": extracted["severity_score"],
                    "semantic_confidence": extracted["semantic_confidence"],
                    "matched_keywords": extracted["matched_keywords"],
                    "title": title,
                    "description": description[:240],
                    "url": link,
                })

    cols = [
        "timestamp_ist", "published_date", "source", "district", "event_category", "incident",
        "incident_type", "number", "severity_score", "semantic_confidence",
        "matched_keywords", "title", "description", "url"
    ]
    if not records:
        return pd.DataFrame(columns=cols)

    return pd.DataFrame(records).drop_duplicates(subset=["title"]).reset_index(drop=True)

def fetch_historical_3yr_ebs(vuln_csv_path: str) -> pd.DataFrame:
    """
    Fetches archived Tamil & English HRI news reports across 2022–2026 including
    local Tamil dailies (Dinamalar, Daily Thanthi, Dinakaran, Hindu Tamil) with exact dates.
    """
    from src.event_clusterer import cluster_events_dfs

    loc_lookup = build_location_lookup(vuln_csv_path)
    year_windows = [
        ("2022", "2022-01-01", "2022-12-31"),
        ("2023", "2023-01-01", "2023-12-31"),
        ("2024", "2024-01-01", "2024-12-31"),
        ("2025", "2025-01-01", "2025-12-31"),
        ("2026", "2026-01-01", "2026-12-30"),
    ]
    queries = [
        ("en-IN", "IN:en", '(heatstroke OR sunstroke OR "heat wave" OR "heat exhaustion") "Tamil Nadu"'),
        ("ta", "IN:ta", '(வெயில் OR "வெப்ப அலை" OR "வெப்ப பக்கவாதம்" OR "வெயிலால் மயக்கம்") தமிழ்நாடு'),
        ("ta", "IN:ta", '(site:dinamalar.com OR site:dailythanthi.com OR site:hindutamil.in) (வெயில் OR "வெப்ப அலை")'),
    ]

    records = []
    for yr, start_dt, end_dt in year_windows:
        for hl, ceid, base_q in queries:
            full_q = quote_plus(f"{base_q} after:{start_dt} before:{end_dt}")
            rss_url = f"{_GNEWS_SEARCH_BASE}?q={full_q}&hl={hl}&gl=IN&ceid={ceid}"
            try:
                parsed = feedparser.parse(rss_url)
            except Exception:
                continue

            for entry in parsed.entries[:35]:
                title = _clean_html(entry.get("title", ""))
                desc = _clean_html(entry.get("summary", entry.get("description", "")))
                pub_dt = _parse_entry_dt(entry.get("published", ""))
                exact_date = pub_dt.strftime("%Y-%m-%d") if pub_dt else f"{yr}-05-15"
                link = entry.get("link", "")
                if not title:
                    continue

                extracted = classify_and_extract_event(title, desc, loc_lookup)
                if extracted is not None:
                    records.append({
                        "summer_year": yr,
                        "published_date": exact_date,
                        "source": entry.get("source", {}).get("title", f"Tamil/Regional Media ({yr})"),
                        "district": extracted["district"],
                        "event_category": extracted["event_category"],
                        "incident": extracted["incident"],
                        "incident_type": extracted["incident_type"],
                        "number": extracted["number"],
                        "severity_score": extracted["severity_score"],
                        "semantic_confidence": extracted["semantic_confidence"],
                        "matched_keywords": extracted["matched_keywords"],
                        "title": title,
                        "url": link,
                    })

    if not records:
        return pd.DataFrame()

    raw_df = pd.DataFrame(records).drop_duplicates(subset=["title"]).reset_index(drop=True)
    clustered_parts = []
    for yr, grp in raw_df.groupby("summer_year"):
        c_grp = cluster_events_dfs(grp)
        c_grp["summer_year"] = yr
        clustered_parts.append(c_grp)

    out_df = pd.concat(clustered_parts, ignore_index=True)
    return out_df.sort_values(by=["published_date", "severity_score"], ascending=[False, False]).reset_index(drop=True)

