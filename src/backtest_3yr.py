from urllib.parse import urlunparse
import requests
import pandas as pd
import numpy as np
from src.ingest_weather import compute_heat_index_c, compute_wbgt_proxy
from src.risk_engine import assign_alert_level

ARCHIVE_ENDPOINT = urlunparse(("https", "https://open-meteo.com", "/v1/archive", "", "", ""))

STORY_DISTRICTS = [
    "Chennai", "Vellore", "Tiruchirappalli", "Madurai", "Coimbatore", "Salem",
    "Thoothukudi", "Cuddalore", "Erode", "Karur", "Tirunelveli", "Dharmapuri",
    "Thanjavur", "Kanchipuram", "Tiruvallur", "Villupuram", "Dindigul", "Krishnagiri"
]

def _parse_daily_records(daily: dict, district: str, zone: str, vuln_score: float) -> list:
    dates = daily.get("time", [])
    tmax_list = daily.get("temperature_2m_max", [])
    tmin_list = daily.get("temperature_2m_min", [])
    rh_list = daily.get("relative_humidity_2m_mean", [])

    rows = []
    for i, dt_str in enumerate(dates):
        year = int(dt_str[:4])
        month = int(dt_str[5:7])
        if year not in (2024, 2025, 2026) or month not in (3, 4, 5, 6):
            continue
        if tmax_list[i] is None or rh_list[i] is None:
            continue

        tmax = float(tmax_list[i])
        tmin = float(tmin_list[i]) if tmin_list[i] is not None else 25.0
        rh = float(rh_list[i])

        hi_c = compute_heat_index_c(tmax, rh)
        wbgt = compute_wbgt_proxy(tmax, rh)

        prev_slice = [float(x) for x in tmax_list[max(0, i - 2):i] if x is not None]
        prev_avg = float(np.mean(prev_slice)) if prev_slice else tmax

        if zone == "Coastal":
            wbgt_s = np.clip((wbgt - 26.0) / (33.5 - 26.0) * 100.0, 0, 100)
            temp_s = np.clip((tmax - 32.0) / (41.0 - 32.0) * 100.0, 0, 100)
        else:
            wbgt_s = np.clip((wbgt - 25.5) / (33.0 - 25.5) * 100.0, 0, 100)
            temp_s = np.clip((tmax - 34.0) / (43.0 - 34.0) * 100.0, 0, 100)

        hazard = 0.65 * wbgt_s + 0.35 * temp_s
        persist = 0.6 * np.clip((prev_avg - 33.0) / 8.0 * 100.0, 0, 100) + 0.4 * np.clip((tmin - 24.0) / 6.0 * 100.0, 0, 100)
        hhewi = round(float(0.55 * hazard + 0.25 * vuln_score + 0.20 * persist), 1)

        rows.append({
            "year": year,
            "date": dt_str,
            "district": district,
            "zone": zone,
            "vulnerability_score": vuln_score,
            "max_temp_c": round(tmax, 1),
            "min_temp_c": round(tmin, 1),
            "humidity_pct": round(rh, 1),
            "heat_index_c": hi_c,
            "wbgt_proxy_c": wbgt,
            "hhewi_score": hhewi,
            "alert_level": assign_alert_level(hhewi),
        })
    return rows

def run_3yr_summer_backtest(district: str, lat: float, lon: float, zone: str, vuln_score: float) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": "2024-03-01",
        "end_date": "2026-06-30",
        "daily": "temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean",
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(ARCHIVE_ENDPOINT, params=params, timeout=30)
    resp.raise_for_status()
    daily = resp.json().get("daily", {})
    return pd.DataFrame(_parse_daily_records(daily, district, zone, vuln_score))

def run_multi_district_gapminder_backtest(alerts_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fetches real 2024–2026 summer archive data for 18 representative TN districts in a single
    batch request and aggregates into 10-day (dekadal) frames for Gapminder animation.
    """
    sub = alerts_df[alerts_df["district"].isin(STORY_DISTRICTS)].reset_index(drop=True)
    if sub.empty:
        sub = alerts_df.head(15).reset_index(drop=True)

    lats = ",".join(sub["lat"].astype(str).tolist())
    lons = ",".join(sub["lon"].astype(str).tolist())
    params = {
        "latitude": lats,
        "longitude": lons,
        "start_date": "2024-03-01",
        "end_date": "2026-06-30",
        "daily": "temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean",
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(ARCHIVE_ENDPOINT, params=params, timeout=45)
    resp.raise_for_status()
    payload = resp.json()
    if isinstance(payload, dict):
        payload = [payload]

    all_rows = []
    for idx, item in enumerate(payload):
        if idx >= len(sub):
            break
        row_meta = sub.iloc[idx]
        daily = item.get("daily", {})
        all_rows.extend(
            _parse_daily_records(
                daily,
                district=str(row_meta["district"]),
                zone=str(row_meta["zone"]),
                vuln_score=float(row_meta["vulnerability_score"]),
            )
        )

    df_all = pd.DataFrame(all_rows)
    if df_all.empty:
        return df_all

    # Group into 10-day summer windows across 2024, 2025, 2026 for smooth Gapminder motion
    df_all["month"] = df_all["date"].str.slice(5, 7)
    df_all["day_num"] = df_all["date"].str.slice(8, 10).astype(int)
    df_all["dekad"] = np.where(df_all["day_num"] <= 10, "Early", np.where(df_all["day_num"] <= 20, "Mid", "Late"))
    df_all["frame_label"] = df_all["year"].astype(str) + "-" + df_all["month"] + " (" + df_all["dekad"] + ")"

    grouped = (
        df_all.groupby(["frame_label", "year", "month", "district", "zone", "vulnerability_score"], as_index=False)
        .agg(
            wbgt_proxy_c=("wbgt_proxy_c", "mean"),
            hhewi_score=("hhewi_score", "max"),
            max_temp_c=("max_temp_c", "max"),
        )
    )
    grouped["wbgt_proxy_c"] = grouped["wbgt_proxy_c"].round(2)
    grouped["hhewi_score"] = grouped["hhewi_score"].round(1)
    return grouped.sort_values(by=["frame_label", "district"]).reset_index(drop=True)
