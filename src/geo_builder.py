import os
import json
import requests
import pandas as pd

DATAMEET_DISTRICT_URL = "/".join([
    "https://githubusercontent.com",
    "geohacker",
    "india",
    "master",
    "district",
    "india_district.geojson",
])

NAME_NORMALIZE = {
    "kancheepuram": "Kanchipuram",
    "tiruvallur": "Tiruvallur",
    "thiruvallur": "Tiruvallur",
    "viluppuram": "Villupuram",
    "villupuram": "Villupuram",
    "tiruchirappalli": "Tiruchirappalli",
    "thoothukkudi": "Thoothukudi",
    "tuticorin": "Thoothukudi",
    "kanniyakumari": "Kanniyakumari",
    "kanyakumari": "Kanniyakumari",
    "the nilgiris": "The Nilgiris",
    "nilgiris": "The Nilgiris",
    "sivaganga": "Sivaganga",
    "sivagangai": "Sivaganga",
    "virudhunagar": "Virudhunagar",
    "tirunelveli": "Tirunelveli",
    "ramanathapuram": "Ramanathapuram",
    "nagapattinam": "Nagapattinam",
    "thanjavur": "Thanjavur",
    "thiruvarur": "Tiruvarur",
    "tiruvarur": "Tiruvarur",
    "pudukkottai": "Pudukkottai",
    "ariyalur": "Ariyalur",
    "perambalur": "Perambalur",
    "cuddalore": "Cuddalore",
    "tiruvannamalai": "Tiruvannamalai",
    "vellore": "Vellore",
    "krishnagiri": "Krishnagiri",
    "dharmapuri": "Dharmapuri",
    "salem": "Salem",
    "namakkal": "Namakkal",
    "erode": "Erode",
    "tiruppur": "Tiruppur",
    "coimbatore": "Coimbatore",
    "karur": "Karur",
    "dindigul": "Dindigul",
    "madurai": "Madurai",
    "theni": "Theni",
    "chennai": "Chennai",
}

def build_boundaries(vuln_csv_path: str, out_dir: str):
    """
    Downloads official DataMeet / open-source India district GeoJSON boundaries
    and extracts Tamil Nadu districts with zero synthetic polygons.
    """
    os.makedirs(out_dir, exist_ok=True)
    dist_path = os.path.join(out_dir, "tn_districts.geojson")
    df_v = pd.read_csv(vuln_csv_path)
    meta_lookup = df_v.set_index("district").to_dict(orient="index")

    try:
        resp = requests.get(DATAMEET_DISTRICT_URL, timeout=25)
        resp.raise_for_status()
        india_geo = resp.json()
    except Exception:
        return dist_path, None

    tn_features = []
    for feat in india_geo.get("features", []):
        props = feat.get("properties", {})
        state_val = str(props.get("NAME_1") or props.get("ST_NM") or props.get("state") or "").strip().lower()
        if "tamil" not in state_val:
            continue

        raw_dist = str(props.get("NAME_2") or props.get("DISTRICT") or props.get("district") or "").strip()
        norm_dist = NAME_NORMALIZE.get(raw_dist.lower(), raw_dist)
        info = meta_lookup.get(norm_dist, {})

        tn_features.append({
            "type": "Feature",
            "properties": {
                "district": norm_dist,
                "zone": info.get("zone", "Interior"),
                "vulnerability_score": int(info.get("vulnerability_score", 70)),
            },
            "geometry": feat["geometry"],
        })

    if tn_features:
        with open(dist_path, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": tn_features}, f)

    return dist_path, None
