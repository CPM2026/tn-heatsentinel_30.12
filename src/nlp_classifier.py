import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Bilingual Tamil + English HRI & Heat-Distress Lexicon with severity weights
HRI_LEXICON = {
    "heatstroke": ("Severe HRI", 50),
    "heat stroke": ("Severe HRI", 50),
    "sunstroke": ("Severe HRI", 50),
    "வெப்ப பக்கவாதம்": ("Severe HRI", 50),
    "வெயில் தாக்கி பலி": ("Severe HRI", 50),
    "வெயிலுக்கு பலி": ("Severe HRI", 50),
    "heat death": ("Severe HRI", 50),
    "மயக்கம்": ("Syncope/Collapse", 30),
    "மயங்கி விழுந்த": ("Syncope/Collapse", 30),
    "fainted": ("Syncope/Collapse", 30),
    "collapsed": ("Syncope/Collapse", 28),
    "dehydration": ("Dehydration/Exhaustion", 30),
    "நீர்ச்சத்து குறைபாடு": ("Dehydration/Exhaustion", 30),
    "heat exhaustion": ("Dehydration/Exhaustion", 30),
    "அனல் காற்று": ("Heatwave Alert", 25),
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

# Reference semantic prototypes (Tamil + English) for fuzzy morphological matching without API keys
SEMANTIC_PROTOTYPES = [
    "கடும் வெயில் தாக்கத்தால் தொழிலாளர்கள் மயங்கி விழுந்தனர் மருத்துவமனையில் அனுமதி",
    "வெப்ப அலை எச்சரிக்கை வெப்ப பக்கவாதம் உயிரிழப்பு தமிழ்நாடு",
    "workers fainted due to extreme heatwave dehydration hospital admission tamil nadu",
    "sunstroke heatstroke death severe heat stress alert district",
    "குடிநீர் தட்டுப்பாடு மற்றும் மின் தடையால் பொதுமக்கள் அவதி வெயில்",
]

class BilingualHRISemanticClassifier:
    def __init__(self, vuln_csv_path: str = "data/static_vulnerability.csv"):
        self.district_matcher = self._load_district_matcher(vuln_csv_path)
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.proto_matrix = self.vectorizer.fit_transform(SEMANTIC_PROTOTYPES)

    @staticmethod
    def _load_district_matcher(vuln_csv_path: str) -> dict:
        df = pd.read_csv(vuln_csv_path)
        matcher = {}
        for _, row in df.iterrows():
            aliases = [a.strip().lower() for a in str(row["tamil_aliases"]).split("|") if a.strip()]
            matcher[row["district"]] = aliases
        return matcher

    def semantic_similarity(self, text: str) -> float:
        vec = self.vectorizer.transform([text.lower()])
        sims = cosine_similarity(vec, self.proto_matrix)
        return round(float(sims.max()), 3)

    def classify(self, title: str, summary: str) -> dict:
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

        sem_score = self.semantic_similarity(text)
        # Boost or catch morphological variants via character n-gram semantic similarity
        if not matched_keywords and sem_score >= 0.16:
            event_category = "Semantic Heat Signal"
            max_severity = 18
            matched_keywords.append(f"semantic_match({sem_score})")
        elif matched_keywords:
            max_severity = min(50, int(max_severity + sem_score * 15))

        matched_districts = []
        for district, aliases in self.district_matcher.items():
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
            "semantic_confidence": sem_score,
            "matched_keywords": ", ".join(matched_keywords),
            "districts": matched_districts,
        }
