from datetime import datetime, timezone, timedelta
import feedparser
import pandas as pd
from bs4 import BeautifulSoup
from src.nlp_classifier import build_location_lookup, classify_and_extract_event

IST = timezone(timedelta(hours=5, minutes=30))

RSS_FEEDS = [
    ("Google News Tamil - HRI", "https://google.com"),
    ("Google News English - TN Heat", "https://google.com"),
    ("Dinamalar Tamil News", "https://dinamalar.com"),
    ("Daily Thanthi", "https://dailythanthi.com"),
    ("The Hindu Tamil Nadu", "https://thehindu.com"),
    ("Indian Express Chennai", "https://indianexpress.com"),
]

def _clean_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    return BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)

def fetch_tamil_media_signals(vuln_csv_path: str) -> pd.DataFrame:
    """
    Implements Health Sentinel Section 3.1 & 3.5:
    Extracts 'title' and 'description' tags cleanly from RSS/news feeds and runs
    5-tuple bilingual HRI event extraction.
    """
    loc_lookup = build_location_lookup(vuln_csv_path)
    ts_now = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    records = []

    for source_name, feed_url in RSS_FEEDS:
        try:
            parsed = feedparser.parse(feed_url)
        except Exception:
            continue

        for entry in parsed.entries[:40]:
            title = _clean_html(entry.get("title", ""))
            description = _clean_html(entry.get("summary", entry.get("description", "")))
            link = entry.get("link", "")

            if not title:
                continue

            extracted = classify_and_extract_event(title, description, loc_lookup)
            if extracted is not None:
                records.append({
                    "timestamp_ist": ts_now,
                    "source": source_name,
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
        "timestamp_ist", "source", "district", "event_category", "incident",
        "incident_type", "number", "severity_score", "semantic_confidence",
        "matched_keywords", "title", "description", "url"
    ]
    if not records:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(records).drop_duplicates(subset=["title"]).reset_index(drop=True)
    return df

