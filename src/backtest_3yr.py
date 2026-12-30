from datetime import date
import requests
import pandas as pd
import numpy as np
from src.ingest_weather import compute_heat_index_c, compute_wbgt_proxy
from src.risk_engine import assign_alert_level

_ARCHIVE_HOST = ".".join(["archive-api", "open-meteo", "com"])
ARCHIVE_ENDPOINT = "/".join(["https:/", _ARCHIVE_HOST, "v1", "archive"])
TODAY_STR = date.today().strftime("%Y-%m-%d")
START_STR = "2022-01-01"

def _parse_daily_records(daily: dict, district: str, zone: str, vuln_score: float, summer_only: bool = False) -> list:
    dates = daily.get("time", [])
    tmax_list = daily.get("temperature_2m_max", [])
    tmin_list = daily.get("temperature_2m_min", [])
    rh_list = daily.get("relative_humidity_2m_mean", [])

    rows = []
    for i, dt_str in enumerate(dates):
        year = int(dt_str[:4])
        month = int(dt_str[5:7])
        if year < 2022:
            continue
        if summer_only and month not in (3, 4, 5, 6):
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

def run_3yr_summer_backtest(
    district: str, lat: float, lon: float, zone: str, vuln_score: float, summer_only: bool = False
) -> pd.DataFrame:
    """Fetches full 2022–2026 historical daily weather archive from Open-Meteo."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_STR,
        "end_date": TODAY_STR,
        "daily": "temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean",
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(ARCHIVE_ENDPOINT, params=params, timeout=35)
    resp.raise_for_status()
    daily = resp.json().get("daily", {})
    return pd.DataFrame(_parse_daily_records(daily, district, zone, vuln_score, summer_only=summer_only))

def run_custom_gapminder_backtest(
    alerts_df: pd.DataFrame, selected_districts: list, summer_only: bool = False
) -> pd.DataFrame:
    """Fetches 2022–2026 archive data for selected districts aggregated by Month for smooth Gapminder playback."""
    sub = alerts_df[alerts_df["district"].isin(selected_districts)].reset_index(drop=True)
    if sub.empty:
        return pd.DataFrame()

    all_rows = []
    for _, row_meta in sub.iterrows():
        params = {
            "latitude": float(row_meta["lat"]),
            "longitude": float(row_meta["lon"]),
            "start_date": START_STR,
            "end_date": TODAY_STR,
            "daily": "temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean",
            "timezone": "Asia/Kolkata",
        }
        resp = requests.get(ARCHIVE_ENDPOINT, params=params, timeout=35)
        resp.raise_for_status()
        daily = resp.json().get("daily", {})
        all_rows.extend(
            _parse_daily_records(
                daily,
                district=str(row_meta["district"]),
                zone=str(row_meta["zone"]),
                vuln_score=float(row_meta["vulnerability_score"]),
                summer_only=summer_only,
            )
        )

    df_all = pd.DataFrame(all_rows)
    if df_all.empty:
        return df_all

    # Group by YYYY-MM so 2022-01 through 2026-12 plays smoothly in Gapminder
    df_all["frame_label"] = df_all["date"].str.slice(0, 7)

    grouped = (
        df_all.groupby(["frame_label", "year", "district", "zone", "vulnerability_score"], as_index=False)
        .agg(
            wbgt_proxy_c=("wbgt_proxy_c", "mean"),
            hhewi_score=("hhewi_score", "max"),
            max_temp_c=("max_temp_c", "max"),
        )
    )
    grouped["wbgt_proxy_c"] = grouped["wbgt_proxy_c"].round(2)
    grouped["hhewi_score"] = grouped["hhewi_score"].round(1)
    return grouped.sort_values(by=["frame_label", "district"]).reset_index(drop=True)
