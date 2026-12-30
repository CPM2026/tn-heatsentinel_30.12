import feedparser
import pandas as pd
from datetime import datetime, timezone, timedelta
from urllib.parse import quote
from src.nlp_classifier import BilingualHRISemanticClassifier

IST = timezone(timedelta(hours=5, minutes=30))

# Public Google News RSS feeds (Zero API key required)
QUERIES = [
    ("Tamil HRI", "வெயில் OR வெப்ப அலை OR மயக்கம் தமிழ்நாடு", "ta", "IN", "IN:ta"),
    ("Tamil Heat Death", "வெப்ப பக்கவாதம் OR வெயிலுக்கு பலி", "ta", "IN", "IN:ta"),
    ("Tamil Civic Stress", "குடிநீர் தட்டுப்பாடு OR மின் தடை வெயில் தமிழ்நாடு", "ta", "IN", "IN:ta"),
    ("English TN Heat", "heatwave OR heatstroke OR dehydration Tamil Nadu", "en", "IN", "IN:en"),
]

def build_rss_url(query: str, hl: str, gl: str, ceid: str) -> str:
    return f"https://news.google.com/rss/search?q={quote(query)}&hl={hl}&gl={gl}&ceid={ceid}"

def fetch_tamil_media_signals(vuln_csv_path: str = "data/static_vulnerability.csv") -> pd.DataFrame:
    classifier = BilingualHRISemanticClassifier(vuln_csv_path)
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")

    seen_links = set()
    rows = []

    for feed_label, q, hl, gl, ceid in QUERIES:
        url = build_rss_url(q, hl, gl, ceid)
        try:
            feed = feedparser.parse(url)
        except Exception:
            continue

        for entry in feed.entries[:30]:
            link = entry.get("link", "")
            if not link or link in seen_links:
                continue
            seen_links.add(link)

            title = entry.get("title", "")
            summary = entry.get("summary", "")
            published = entry.get("published", now_ist)
            source = entry.get("source", {}).get("title", feed_label)

            cls = classifier.classify(title, summary)
            if not cls["is_hri_relevant"]:
                continue

            for dist in cls["districts"]:
                rows.append({
                    "ingested_at_ist": now_ist,
                    "published": published,
                    "district": dist,
                    "event_category": cls["event_category"],
                    "severity_score": cls["severity_score"],
                    "semantic_confidence": cls["semantic_confidence"],
                    "matched_keywords": cls["matched_keywords"],
                    "source": source,
                    "title": title,
                    "url": link,
                })

    columns = [
        "ingested_at_ist", "published", "district", "event_category",
        "severity_score", "semantic_confidence", "matched_keywords",
        "source", "title", "url"
    ]
    return pd.DataFrame(rows, columns=columns)
