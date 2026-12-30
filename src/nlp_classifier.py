import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NON_EVENT_PATTERNS = [
    r"\b(tips|ways to stay|how to prevent|summer diet|drinks to beat|skin care|precautions|advisory issued|forecast)\b",
    r"\b(ammonia|gas leak|chemical leak|food poisoning|teargas|fire accident|movie|cinema|actor|trailer)\b",
    r"(தவிர்ப்பது எப்படி|குறிப்புகள்|உணவு முறை|பாதுகாப்பு வழிமுறைகள்|வானிலை அறிக்கை|அம்மோனியா|வாயு கசிவு|சோழர்|சினிமா|நடிகர்)",
]

OTHER_STATES = [
    "odisha", "orissa", "uttar pradesh", "telangana", "andhra pradesh",
    "kerala", "karnataka", "maharashtra", "delhi", "rajasthan", "bihar",
    "gujarat", "madhya pradesh", "west bengal", "punjab", "haryana",
]

# Explicit thermal/heat anchors required so generic fainting (gas leak/cinema) never triggers HRI
THERMAL_ANCHORS = [
    "heat", "sunstroke", "sun stroke", "summer", "temperature", "hot", "dehydration", "scorching", "mercury",
    "வெயில்", "வெப்ப", "சூரிய", "கோடை", "நீர்ச்சத்து", "அனல்",
]

HRI_LEXICON = {
    "Heatstroke / Fatality": {
        "weight": 50,
        "terms": [
            "heatstroke", "heat stroke", "sunstroke", "sun stroke", "died of heat",
            "heat death", "succumbed to heat", "வெப்ப பக்கவாதம்", "சூரிய தாக்குதல்",
            "வெயிலுக்கு பலி", "வெயில் தாக்கி உயிரிழப்பு", "வெப்பத்தால் மரணம்",
        ],
    },
    "Acute Syncope / Collapse": {
        "weight": 35,
        "terms": [
            "heat exhaustion", "dehydration", "fainted due to heat", "collapsed due to heat",
            "மயக்கம்", "மயங்கி விழுந்தனர்", "நீர்ச்சத்து குறைபாடு", "வெயில் தாக்கம்",
            "வெயிலால் மயக்கம்",
        ],
    },
    "Occupational / School Exposure": {
        "weight": 25,
        "terms": [
            "workers collapsed", "students fainted", "outdoor workers", "heat stress",
            "தொழிலாளர்கள் மயக்கம்", "மாணவர்கள் மயக்கம்", "கட்டுமான தொழிலாளர்கள்",
        ],
    },
    "Heatwave Alert / Infrastructure Stress": {
        "weight": 15,
        "terms": [
            "heatwave", "heat wave", "severe heat", "water scarcity",
            "குடிநீர் தட்டுப்பாடு", "கடும் வெப்ப அலை", "வெப்ப அலை", "அனல் காற்று",
        ],
    },
}

TN_ULB_TO_DISTRICT = {
    "ambattur": "Chennai", "adyar": "Chennai", "anna nagar": "Chennai", "t nagar": "Chennai",
    "tambaram": "Chengalpattu", "pallavaram": "Chengalpattu", "mahabalipuram": "Chengalpattu",
    "avadi": "Tiruvallur", "poonamallee": "Tiruvallur", "ennore": "Tiruvallur", "tiruttani": "Tiruvallur",
    "திருத்தணி": "Tiruvallur", "தாம்பரம்": "Chengalpattu", "ஆவடி": "Tiruvallur",
    "hosur": "Krishnagiri", "ஓசூர்": "Krishnagiri",
    "pollachi": "Coimbatore", "mettupalayam": "Coimbatore", "பொள்ளாச்சி": "Coimbatore",
    "palani": "Dindigul", "kodaikanal": "Dindigul", "பழனி": "Dindigul",
    "neyveli": "Cuddalore", "chidambaram": "Cuddalore", "நெய்வேலி": "Cuddalore", "சிதம்பரம்": "Cuddalore",
    "kovilpatti": "Thoothukudi", "tiruchendur": "Thoothukudi", "கோவில்பட்டி": "Thoothukudi",
    "kumbakonam": "Thanjavur", "pattukkottai": "Thanjavur", "கும்பகோணம்": "Thanjavur",
    "ambur": "Tirupattur", "vaniyambadi": "Tirupattur", "ஆம்பூர்": "Tirupattur",
    "arakkonam": "Ranipet", "walajapet": "Ranipet", "அரக்கோணம்": "Ranipet",
    "sivakasi": "Virudhunagar", "rajapalayam": "Virudhunagar", "சிவகாசி": "Virudhunagar",
    "nagercoil": "Kanniyakumari", "நாகர்கோவில்": "Kanniyakumari",
    "ooty": "The Nilgiris", "coonoor": "The Nilgiris", "ஊட்டி": "The Nilgiris",
    "karaikudi": "Sivaganga", "paramakudi": "Ramanathapuram",
    "srirangam": "Tiruchirappalli", "manapparai": "Tiruchirappalli", "ஸ்ரீரங்கம்": "Tiruchirappalli",
}

REFERENCE_CORPUS = [
    "outdoor workers collapsed due to severe heatstroke in Tamil Nadu",
    "school students fainted during assembly amid extreme heatwave in Chennai",
    "elderly person died of sunstroke dehydration hospital admission in Vellore",
    "வெயில் தாக்கி தொழிலாளர்கள் மயங்கி விழுந்து மருத்துவமனையில் அனுமதி",
    "வெப்ப பக்கவாதம் காரணமாக உயிரிழப்பு நீர்ச்சத்து குறைபாடு",
]

_VECTORIZER = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
_REF_MATRIX = _VECTORIZER.fit_transform(REFERENCE_CORPUS)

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

def _extract_5_tuple_fields(text: str, category: str) -> dict:
    t_low = text.lower()
    death_markers = ["die", "died", "death", "dead", "succumbed", "claimed", "பலி", "உயிரிழப்பு", "மரணம்"]
    incident = "Death" if any(m in t_low for m in death_markers) else "Case"

    total_markers = ["total", "so far", "cumulative", "tally", "இதுவரை", "மொத்தம்"]
    incident_type = "Total" if any(m in t_low for m in total_markers) else "New"

    # Exclude age patterns ("14-year-old", "25, dies") and temperatures ("42.5 d", "109 டிகிரி")
    cleaned = re.sub(r"\b\d{1,3}\s*[- ]?year[- ]?old\b", "", t_low)
    cleaned = re.sub(r"\b\d{1,3}(\.\d+)?\s*(°|deg|c\b|f\b|டிகிரி)", "", cleaned)
    nums = re.findall(r"\b(\d{1,3})\b", cleaned)
    valid_nums = [int(n) for n in nums if 1 <= int(n) <= 500]
    count_val = valid_nums[0] if valid_nums else 1

    return {
        "disease_event": category,
        "incident": incident,
        "incident_type": incident_type,
        "number": count_val,
    }

def classify_and_extract_event(title: str, description: str, location_lookup: dict) -> dict | None:
    combined = f"{title.strip()}. {description.strip()}".strip()
    t_low = combined.lower()
    title_low = title.lower()

    # 1. Non-event / chemical / movie guard
    for pat in NON_EVENT_PATTERNS:
        if re.search(pat, t_low):
            return None

    # 2. Must contain at least one explicit thermal/heat anchor
    if not any(anchor in t_low for anchor in THERMAL_ANCHORS):
        return None

    # 3. Map Tamil Nadu District / ULB
    matched_districts = set()
    for alias, dist in location_lookup.items():
        if alias in t_low:
            matched_districts.add(dist)

    has_tn_mention = ("tamil nadu" in t_low) or ("tamilnadu" in t_low) or ("தமிழ்நாடு" in t_low) or ("தமிழக" in t_low) or bool(matched_districts)

    # Reject articles primarily about other Indian states (e.g., Odisha, UP)
    if any(st_name in title_low for st_name in OTHER_STATES) and not matched_districts:
        return None
    if not has_tn_mention:
        return None

    # 4. Lexicon + Semantic Scoring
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

    if not matched_terms and sem_score < 0.25:
        return None

    district = sorted(matched_districts)[0] if matched_districts else "Tamil Nadu (Statewide)"
    category = best_cat if best_cat else "Suspected Heat Distress (Semantic)"
    base_sev = best_weight if best_weight > 0 else round(sem_score * 45, 1)
    tuples = _extract_5_tuple_fields(combined, category)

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

