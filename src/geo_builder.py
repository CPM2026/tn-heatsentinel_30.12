import os
import json
import requests
import pandas as pd

_RAW_HOST = ".".join(["raw", "githubusercontent", "com"])
TN_GEOJSON_MIRRORS = [
    "/".join(["https:/", _RAW_HOST, "udit-001", "india-maps-data", "master", "geojson", "states", "tamil-nadu.geojson"]),
    "/".join(["https:/", _RAW_HOST, "geohacker", "india", "master", "district", "india_district.geojson"]),
]

NAME_NORMALIZE = {
    "kancheepuram": "Kanchipuram", "kanchipuram": "Kanchipuram",
    "tiruvallur": "Tiruvallur", "thiruvallur": "Tiruvallur",
    "viluppuram": "Villupuram", "villupuram": "Villupuram",
    "tiruchirappalli": "Tiruchirappalli", "trichy": "Tiruchirappalli",
    "thoothukkudi": "Thoothukudi", "tuticorin": "Thoothukudi",
    "kanniyakumari": "Kanniyakumari", "kanyakumari": "Kanniyakumari",
    "the nilgiris": "The Nilgiris", "nilgiris": "The Nilgiris",
    "sivaganga": "Sivaganga", "sivagangai": "Sivaganga",
    "virudhunagar": "Virudhunagar", "tirunelveli": "Tirunelveli",
    "ramanathapuram": "Ramanathapuram", "nagapattinam": "Nagapattinam",
    "mayiladuthurai": "Mayiladuthurai", "thanjavur": "Thanjavur",
    "thiruvarur": "Tiruvarur", "tiruvarur": "Tiruvarur",
    "pudukkottai": "Pudukkottai", "ariyalur": "Ariyalur",
    "perambalur": "Perambalur", "cuddalore": "Cuddalore",
    "kallakurichi": "Kallakurichi", "tiruvannamalai": "Tiruvannamalai",
    "vellore": "Vellore", "ranipet": "Ranipet",
    "tirupattur": "Tirupattur", "tirupathur": "Tirupattur",
    "krishnagiri": "Krishnagiri", "dharmapuri": "Dharmapuri",
    "salem": "Salem", "namakkal": "Namakkal",
    "erode": "Erode", "tiruppur": "Tiruppur",
    "coimbatore": "Coimbatore", "karur": "Karur",
    "dindigul": "Dindigul", "madurai": "Madurai",
    "theni": "Theni", "tenkasi": "Tenkasi",
    "chengalpattu": "Chengalpattu", "chennai": "Chennai",
}

def _extract_dist_name(props: dict) -> str:
    for key in ("dtname", "DISTRICT", "district", "NAME_2", "Dist_Name", "dist_name", "name"):
        val = props.get(key)
        if val and str(val).strip():
            return str(val).strip()
    return ""

def build_boundaries(vuln_csv_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    dist_path = os.path.join(out_dir, "tn_districts.geojson")
    df_v = pd.read_csv(vuln_csv_path)
    meta_lookup = df_v.set_index("district").to_dict(orient="index")

    raw_geo = None
    for url in TN_GEOJSON_MIRRORS:
        try:
            resp = requests.get(url, timeout=25)
            resp.raise_for_status()
            data = resp.json()
            if data.get("features"):
                raw_geo = data
                break
        except Exception:
            continue

    if not raw_geo:
        return dist_path, None

    tn_features = []
    for feat in raw_geo.get("features", []):
        props = feat.get("properties", {})
        state_val = str(props.get("NAME_1") or props.get("ST_NM") or props.get("stname") or "Tamil Nadu").lower()
        if "tamil" not in state_val and ("NAME_1" in props or "ST_NM" in props or "stname" in props):
            continue
        raw_dist = _extract_dist_name(props)
        if not raw_dist:
            continue
        norm_dist = NAME_NORMALIZE.get(raw_dist.lower(), raw_dist.title())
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
