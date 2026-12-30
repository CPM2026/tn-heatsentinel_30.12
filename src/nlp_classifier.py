import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Section 3.2: Filter out general health tips / non-actionable summer advice
NON_EVENT_PATTERNS = [
    r"\b(tips|ways to stay|how to prevent|summer diet|drinks to beat|skin care|precautions|advisory issued|forecast)\b",
    r"(தவிர்ப்பது எப்படி|குறிப்புகள்|உணவு முறை|பாதுகாப்பு வழிமுறைகள்|வானிலை அறிக்கை)",
]

# Section 3.5: Bilingual HRI Categories
HRI_LEXICON = {
    "Heatstroke / Fatality": {
        "weight": 50,
        "terms": [
            "heatstroke", "heat stroke", "sunstroke", "sun stroke", "died of heat",
            "heat death", "succumbed to heat", "வெப்ப பக்கவாதம்", "சூரிய தாக்குதல்",
            "வெயிலுக்கு பலி", "வெயில் தாக்கி உயிரிழப்பு", "வெப்பத்தால் மரணம்"
        ],
    },
    "Acute Syncope / Collapse": {
        "weight": 35,
        "terms": [
            "fainted", "collapsed", "heat exhaustion", "dehydration", "hospitalized due to heat",
            "மயக்கம்", "மயங்கி விழுந்தனர்", "நீர்ச்சத்து குறைபாடு", "வெயில் தாக்கம்",
            "மருத்துவமனையில் அனுமதி"
        ],
    },
    "Occupational / School Exposure": {
        "weight": 25,
        "terms": [
            "workers collapsed", "students fainted", "rally fainted", "outdoor workers",
            "தொழிலாளர்கள் மயக்கம்", "மாணவர்கள் மயக்கம்", "கட்டுமான தொழிலாளர்கள்"
        ],
    },
    "Infrastructure / Water & Power Stress": {
        "weight": 15,
        "terms": [
            "severe water scarcity", "power outage heat", "drinking water shortage",
            "குடிநீர் தட்டுப்பாடு", "மின்வெட்டு", "கடும் வெப்ப அலை", "heatwave", "வெப்ப அலை"
        ],
    },
}

# Section 3.6 & Fig 3: Sub-district / ULB -> District backward mapping
TN_ULB_TO_DISTRICT = {
    "ambattur": "Chennai", "adyar": "Chennai", "anna nagar": "Chennai", "t nagar": "Chennai",
    "tambaram": "Chengalpattu", "pallavaram": "Chengalpattu", "mahabalipuram": "Chengalpattu",
    "avadi": "Tiruvallur", "poonamallee": "Tiruvallur", "ennore": "Tiruvallur",
    "hosur": "Krishnagiri", "denkanikottai": "Krishnagiri",
    "pollachi": "Coimbatore", "mettupalayam": "Coimbatore",
    "palani": "Dindigul", "kodaikanal": "Dindigul",
    "neyveli": "Cuddalore", "chidambaram": "Cuddalore", "virudhachalam": "Cuddalore",
    "kovilpatti": "Thoothukudi", "tiruchendur": "Thoothukudi",
    "kumbakonam": "Thanjavur", "pattukkottai": "Thanjavur",
    "ambur": "Tirupattur", "vaniyambadi": "Tirupattur",
    "arakkonam": "Ranipet", "walajapet": "Ranipet",
    "sivakasi": "Virudhunagar", "rajapalayam": "Virudhunagar",
    "nagercoil": "Kanniyakumari", "marthandam": "Kanniyakumari",
    "ooty": "The Nilgiris", "coonoor": "The Nilgiris",
    "karaikudi": "Sivaganga", "paramakudi": "Ramanathapuram",
    "srirangam": "Tiruchirappalli", "manapparai": "Tiruchirappalli",
}

REFERENCE_CORPUS = [
    "outdoor workers collapsed due to severe heatstroke in Tamil Nadu",
    "school students fainted during assembly amid extreme heatwave",
    "elderly person died of sunstroke dehydration hospital admission",
    "வெயில் தாக்கி தொழிலாளர்கள் மயங்கி விழுந்து மருத்துவமனையில் அனுமதி",
    "வெப்ப பக்கவாதம் காரணமாக உயிரிழப்பு நீர்ச்சத்து குறைபாடு",
]

_VECTORIZER = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
_REF_MATRIX = _VECTORIZER.fit_transform(REFERENCE_CORPUS)

def _is_general_health_info(text_lower: str) -> bool:
    for pat in NON_EVENT_PATTERNS:
        if re.search(pat, text_lower):
            return True
    return False

def _extract_5_tuple_fields(text: str, category: str) -> dict:
    t_low = text.lower()
    # Incident: Death vs Case
    death_markers = ["die", "died", "death", "dead", "succumbed", "claimed", "பலி", "உயிரிழப்பு", "மரணம்"]
    incident = "Death" if any(m in t_low for m in death_markers) else "Case"

    # Incident Type: Total vs New
    total_markers = ["total", "so far", "cumulative", "tally", "இதுவரை", "மொத்தம்"]
    incident_type = "Total" if any(m in t_low for m in total_markers) else "New"

    # Number extraction (excludes years 2020-2029 and temperatures like 40C)
    nums = re.findall(r"\b(\d{1,4})\b(?!\s*(?:°|deg|c\b|f\b|km|hrs|hours|am|pm))", t_low)
    valid_nums = [int(n) for n in nums if not (2020 <= int(n) <= 2030)]
    count_val = valid_nums[0] if valid_nums else 1

    return {
        "disease_event": category,
        "incident": incident,
        "incident_type": incident_type,
        "number": count_val,
    }

def build_location_lookup(vuln_csv_path: str) -> dict:
    df = pd.read_csv(vuln_csv_path)
    lookup = dict(TN_ULB_TO_DISTRICT)
    for _, row in df.iterrows():
        dist = str(row["district"]).strip()
        lookup[dist.lower()] = dist
        for alias in str(row.get("aliases", "")).split("|"):
            if alias.strip():
                lookup[alias.strip().lower()] = dist
    return lookup

def classify_and_extract_event(title: str, description: str, location_lookup: dict) -> dict | None:
    # Section 3.1: Concatenate title + description
    combined = f"{title.strip()}. {description.strip()}".strip()
    t_low = combined.lower()

    # Section 3.2: Soft filter out general awareness articles
    if _is_general_health_info(t_low):
        return None

    # Lexicon + Semantic Similarity
    matched_terms = []
    best_cat = None
    best_weight = 0
    for cat, cfg in HRI_LEXICON.items():
        hits = [kw for kw in cfg["terms"] if kw.lower() in t_low]
        if hits:
            matched_terms.extend(hits)
            if cfg["weight"] > best_weight:
                best_weight = cfg["weight"]
                best_cat = cat

    vec = _VECTORIZER.transform([t_low])
    sem_score = float(cosine_similarity(vec, _REF_MATRIX).max())

    if not matched_terms and sem_score < 0.24:
        return None

    # Section 3.6: Location Mapping (ULB -> District backward mapping)
    matched_districts = set()
    for alias, dist in location_lookup.items():
        if alias in t_low:
            matched_districts.add(dist)

    # Discard ambiguous multi-district articles unless single clear location (Fig. 3 rule)
    if len(matched_districts) == 1:
        district = list(matched_districts)[0]
    elif len(matched_districts) > 1:
        district = list(matched_districts)[0]
    else:
        district = "Statewide / Unspecified"

    category = best_cat if best_cat else "Suspected Heat Distress (Semantic)"
    base_sev = best_weight if best_weight > 0 else round(sem_score * 45, 1)
    tuples = _extract_5_tuple_fields(combined, category)

    # Boost severity if fatality or multiple cases reported
    sev_boost = 15 if tuples["incident"] == "Death" else min(15, tuples["number"] * 2)
    final_sev = min(100.0, round(base_sev + sev_boost, 1))

    return {
        "district": district,
        "event_category": category,
        "incident": tuples["incident"],
        "incident_type": tuples["incident_type"],
        "number": tuples["number"],
        "severity_score": final_sev,
        "semantic_confidence": round(sem_score, 3),
        "matched_keywords": ", ".join(sorted(set(matched_terms))) if matched_terms else "semantic_match",
    }
