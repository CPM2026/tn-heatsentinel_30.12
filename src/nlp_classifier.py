import re
import pandas as pd

# Bilingual Tamil + English HRI & Heat-Distress Lexicon with severity weights
HRI_LEXICON = {
    # Critical / Severe Clinical Signals (Weight: 45-50)
    "heatstroke": ("Severe HRI", 50),
    "heat stroke": ("Severe HRI", 50),
    "sunstroke": ("Severe HRI", 50),
    "வெப்ப பக்கவாதம்": ("Severe HRI", 50),
    "வெயில் தாக்கி பலி": ("Severe HRI", 50),
    "வெயிலுக்கு பலி": ("Severe HRI", 50),
    "heat death": ("Severe HRI", 50),
    # Moderate Syndromic / Community Collapse Signals (Weight: 30)
    "மயக்கம்": ("Syncope/Collapse", 30),
    "மயங்கி விழுந்த": ("Syncope/Collapse", 30),
    "fainted": ("Syncope/Collapse", 30),
    "dehydration": ("Dehydration/Exhaustion", 30),
    "நீர்ச்சத்து குறைபாடு": ("Dehydration/Exhaustion", 30),
    "heat exhaustion": ("Dehydration/Exhaustion", 30),
    "அனல் காற்று": ("Heatwave Alert", 25),
    # Environmental / Civic Stress Signals (Weight: 15-20)
    "வெப்ப அலை": ("Heatwave Alert", 20),
    "heatwave": ("Heatwave Alert", 20),
    "heat wave": ("Heatwave Alert", 20),
    "வெயில் தாக்கம்": ("Heat Stress", 20),
    "கடும் வெயில்": ("Heat Stress", 15),
    "சுட்டெரிக்கும் வெயில்": ("Heat Stress", 15),
    "குடிநீர் தட்டுப்பாடு": ("Water Scarcity", 15),
    "water scarcity": ("Water Scarcity", 15),
    "மின் தடை": ("Power Outage", 15),
    "power cut": ("Power Outage", 15),
}

def load_district_matcher(vuln_csv_path: str = "data/static_vulnerability.csv") -> dict:
    df = pd.read_csv(vuln_csv_path)
    matcher = {}
    for _, row in df.iterrows():
        aliases = [a.strip().lower() for a in str(row["tamil_aliases"]).split("|") if a.strip()]
        matcher[row["district"]] = aliases
    return matcher

def classify_article(title: str, summary: str, district_matcher: dict) -> dict:
    """Extracts HRI event category, severity score, and Tamil Nadu district NER."""
    text = f"{title} {summary}".lower()

    matched_keywords = []
    max_severity = 0
    event_category = "None"

    for kw, (cat, weight) in HRI_LEXICON.items():
        if kw.lower() in text:
            matched_keywords.append(kw)
            if weight > max_severity:
                max_severity = weight
                event_category = cat

    matched_districts = []
    for district, aliases in district_matcher.items():
        for alias in aliases:
            if alias in text:
                matched_districts.append(district)
                break

    if not matched_districts:
        matched_districts = ["Statewide / Unspecified"]

    return {
        "is_hri_relevant": len(matched_keywords) > 0,
        "event_category": event_category,
        "severity_score": max_severity,
        "matched_keywords": ", ".join(matched_keywords),
        "districts": matched_districts,
    }
