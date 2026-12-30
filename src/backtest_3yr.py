import requests
import pandas as pd
import numpy as np
from src.ingest_weather import compute_heat_index_c, compute_wbgt_proxy
from src.risk_engine import assign_alert_level

def run_3yr_summer_backtest(district: str, lat: float, lon: float, zone: str, vuln_score: float) -> pd.DataFrame:
    """
    Fetches real historical summer weather (March 1 to June 30) for 2024, 2025, and 2026
    from the free Open-Meteo Historical Archive API (zero API keys required) and simulates HHEWI.
    """
    all_years = []
    for year in:
        start_date = f"{year}-03-01"
        end_date = f"{year}-06-30"
        url = (
            f"https://open-meteo.com?"
            f"latitude={lat}&longitude={lon}"
            f"&start_date={start_date}&end_date={end_date}"
            f"&daily=temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean"
            f"&timezone=Asia%2FKolkata"
        )
        try:
            resp = requests.get(url, timeout=25)
            resp.raise_for_status()
            daily = resp.json().get("daily", {})
        except Exception:
            continue

        dates = daily.get("time", [])
        tmax_list = daily.get("temperature_2m_max", [])
        tmin_list = daily.get("temperature_2m_min", [])
        rh_list = daily.get("relative_humidity_2m_mean", [])

        for i, dt_str in enumerate(dates):
            if tmax_list[i] is None or rh_list[i] is None:
                continue
            tmax = float(tmax_list[i])
            tmin = float(tmin_list[i]) if tmin_list[i] is not None else 25.0
            rh = float(rh_list[i])

            hi_c = compute_heat_index_c(tmax, rh)
            wbgt = compute_wbgt_proxy(tmax, rh)

            # 3-day rolling persistence
            prev_slice = [float(x) for x in tmax_list[max(0, i-2):i] if x is not None]
            prev_avg = float(np.mean(prev_slice)) if prev_slice else tmax

            if zone == "Coastal":
                wbgt_s = np.clip((wbgt - 26.0) / (33.5 - 26.0) * 100.0, 0, 100)
                temp_s = np.clip((tmax - 32.0) / (41.0 - 32.0) * 100.0, 0, 100)
            else:
                wbgt_s = np.clip((wbgt - 25.5) / (33.0 - 25.5) * 100.0, 0, 100)
                temp_s = np.clip((tmax - 34.0) / (43.0 - 34.0) * 100.0, 0, 100)

            hazard = 0.65 * wbgt_s + 0.35 * temp_s
            persist = 0.6 * np.clip((prev_avg - 33.0) / 8.0 * 100.0, 0, 100) + 0.4 * np.clip((tmin - 24.0) / 6.0 * 100.0, 0, 100)

            # Simulated early warning HHEWI (Environmental + Vulnerability + Persistence)
            hhewi = round(float(0.55 * hazard + 0.25 * vuln_score + 0.20 * persist), 1)

            all_years.append({
                "year": year,
                "date": dt_str,
                "district": district,
                "max_temp_c": round(tmax, 1),
                "min_temp_c": round(tmin, 1),
                "humidity_pct": round(rh, 1),
                "heat_index_c": hi_c,
                "wbgt_proxy_c": wbgt,
                "hhewi_score": hhewi,
                "alert_level": assign_alert_level(hhewi),
            })

    return pd.DataFrame(all_years)
