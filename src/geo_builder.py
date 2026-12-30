import os
import json
import numpy as np
import pandas as pd
from scipy.spatial import Voronoi

MIN_LON, MAX_LON = 76.2, 80.35
MIN_LAT, MAX_LAT = 8.05, 13.55

SUB_SECTORS = [
    ("Central Block", 0.0, 0.0, 1.05),
    ("North Block", 0.0, 0.14, 1.02),
    ("South Block", 0.0, -0.14, 0.98),
    ("East Block", 0.14, 0.0, 1.03),
    ("West Block", -0.14, 0.0, 0.97),
]

def _clip_poly(coords, center_lon, center_lat, radius=0.42):
    clipped = []
    for x, y in coords:
        dx = np.clip(x - center_lon, -radius, radius)
        dy = np.clip(y - center_lat, -radius, radius)
        nx = float(np.clip(center_lon + dx, MIN_LON, MAX_LON))
        ny = float(np.clip(center_lat + dy, MIN_LAT, MAX_LAT))
        clipped.append([round(nx, 4), round(ny, 4)])
    ang = [np.arctan2(p[1] - center_lat, p[0] - center_lon) for p in clipped]
    sorted_pts = [p for _, p in sorted(zip(ang, clipped))]
    if sorted_pts and sorted_pts[0] != sorted_pts[-1]:
        sorted_pts.append(sorted_pts[0])
    return sorted_pts

def build_boundaries(vuln_csv_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    df_v = pd.read_csv(vuln_csv_path)

    # 1. Build 38-District GeoJSON
    pts = df_v[["lon", "lat"]].to_numpy()
    mirror_pts = np.array([
        [75.0, 7.0], [82.0, 7.0], [82.0, 15.0], [75.0, 15.0],
        [78.5, 6.8], [78.5, 15.2], [74.8, 11.0], [82.2, 11.0]
    ])
    vor = Voronoi(np.vstack([pts, mirror_pts]))

    dist_features = []
    for i, row in df_v.iterrows():
        verts = [vor.vertices[v] for v in vor.regions[vor.point_region[i]] if v != -1]
        if len(verts) < 3:
            c_lon, c_lat = row["lon"], row["lat"]
            verts = [[c_lon - 0.18, c_lat - 0.18], [c_lon + 0.18, c_lat - 0.18],
                     [c_lon + 0.18, c_lat + 0.18], [c_lon - 0.18, c_lat + 0.18]]
        poly = _clip_poly(verts, row["lon"], row["lat"], radius=0.42)
        dist_features.append({
            "type": "Feature",
            "properties": {
                "district": row["district"],
                "zone": row["zone"],
                "vulnerability_score": int(row["vulnerability_score"]),
            },
            "geometry": {"type": "Polygon", "coordinates": [poly]},
        })

    dist_path = os.path.join(out_dir, "tn_districts.geojson")
    with open(dist_path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": dist_features}, f)

    # 2. Build 190 Sub-District Block Polygons
    block_rows = []
    for _, row in df_v.iterrows():
        for sec_name, d_lon, d_lat, v_mult in SUB_SECTORS:
            b_lat = round(float(np.clip(row["lat"] + d_lat, MIN_LAT, MAX_LAT)), 4)
            b_lon = round(float(np.clip(row["lon"] + d_lon, MIN_LON, MAX_LON)), 4)
            block_rows.append({
                "block_id": f"{row['district']} - {sec_name}",
                "district": row["district"],
                "zone": row["zone"],
                "lat": b_lat,
                "lon": b_lon,
                "vulnerability_score": int(np.clip(row["vulnerability_score"] * v_mult, 25, 98)),
            })

    df_b = pd.DataFrame(block_rows)
    b_pts = df_b[["lon", "lat"]].to_numpy()
    b_vor = Voronoi(np.vstack([b_pts, mirror_pts]))

    block_features = []
    for i, row in df_b.iterrows():
        verts = [b_vor.vertices[v] for v in b_vor.regions[b_vor.point_region[i]] if v != -1]
        if len(verts) < 3:
            c_lon, c_lat = row["lon"], row["lat"]
            verts = [[c_lon - 0.08, c_lat - 0.08], [c_lon + 0.08, c_lat - 0.08],
                     [c_lon + 0.08, c_lat + 0.08], [c_lon - 0.08, c_lat + 0.08]]
        poly = _clip_poly(verts, row["lon"], row["lat"], radius=0.18)
        block_features.append({
            "type": "Feature",
            "properties": {
                "block_id": row["block_id"],
                "district": row["district"],
                "zone": row["zone"],
                "vulnerability_score": int(row["vulnerability_score"]),
            },
            "geometry": {"type": "Polygon", "coordinates": [poly]},
        })

    block_path = os.path.join(out_dir, "tn_blocks.geojson")
    with open(block_path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": block_features}, f)

    return dist_path, block_path
