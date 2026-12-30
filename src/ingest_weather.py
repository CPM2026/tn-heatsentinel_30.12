import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta

IST = timezone(timedelta(hours=5, minutes=30))

def compute_heat_index_c(temp_c: float, rh: float) -> float:
    """Computes NOAA Heat Index in Celsius from temperature (C) and relative humidity (%)."""
    if temp_c < 27.0:
        return round(temp_c, 2)
    t_f = (temp_c * 9.0 / 5.0) + 32.0
    hi_f = (
        -42.379
        + 2.04901523 * t_f
        + 10.14333127 * rh
        - 0.22475541 * t_f * rh
        - 0.00683783 * (t_f ** 2)
        - 0.05481717 * (rh ** 2)
        + 0.00122874 * (t_f ** 2) * rh
        + 0.00085282 * t_f * (rh ** 2)
        - 0.00000199 * (t_f ** 2) * (rh ** 2)
    )
    return round((hi_f - 32.0) * 5.0 / 9.0, 2)

def compute_wbgt_proxy(temp_c: float, rh: float) -> float:
    """Computes simplified environmental WBGT proxy (Stull wet-bulb + solar/shade weighting)."""
    tw = (
        temp_c * np.arctan(0.151977 * ((rh + 8.313659) ** 0.5))
        + np.arctan(temp_c + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    wbgt = 0.7 * tw + 0.3 * temp_c
    return round(float(wbgt), 2)

def fetch_tn_weather(vuln_csv_path: str = "data/static_vulnerability.csv") -> pd.DataFrame:
    """Fetches live weather & 3-day temperature history from Open-Meteo for all 38 TN districts."""
    df_dist = pd.read_csv(vuln_csv_path)
    lats = ",".join(df_dist["lat"].astype(str).tolist())
    lons = ",".join(df_dist["lon"].astype(str).tolist())

    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lats}&longitude={lons}"
        f"&current=temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m"
        f"&daily=temperature_2m_max,temperature_2m_min"
        f"&past_days=2&forecast_days=1&timezone=Asia%2FKolkata"
    )

    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    if isinstance(payload, dict):
        payload = [payload]

    records = []
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")

    for idx, row in df_dist.iterrows():
        item = payload[idx]
        curr = item.get("current", {})
        daily = item.get("daily", {})

        temp_c = float(curr.get("temperature_2m", 32.0))
        rh = float(curr.get("relative_humidity_2m", 60.0))
        app_temp = float(curr.get("apparent_temperature", temp_c))
        wind_kmh = float(curr.get("wind_speed_10m", 10.0))

        max_temps = daily.get("temperature_2m_max", [temp_c])
        min_temps = daily.get("temperature_2m_min", [25.0])

        today_max = float(max_temps[-1]) if max_temps else temp_c
        today_min = float(min_temps[-1]) if min_temps else 25.0
        prev_2d_avg_max = float(np.mean(max_temps[:-1])) if len(max_temps) > 1 else today_max

        hi_c = compute_heat_index_c(today_max, rh)
        wbgt_c = compute_wbgt_proxy(today_max, rh)

        records.append({
            "timestamp_ist": now_ist,
            "district": row["district"],
            "zone": row["zone"],
            "lat": row["lat"],
            "lon": row["lon"],
            "current_temp_c": temp_c,
            "today_max_c": today_max,
            "today_min_c": today_min,
            "prev_2d_avg_max_c": round(prev_2d_avg_max, 2),
            "relative_humidity_pct": rh,
            "apparent_temp_c": app_temp,
            "wind_speed_kmh": wind_kmh,
            "heat_index_c": hi_c,
            "wbgt_proxy_c": wbgt_c,
        })

    return pd.DataFrame(records)

if __name__ == "__main__":
    df = fetch_tn_weather()
    df.to_csv("data/weather_latest.csv", index=False)
    print(f"Saved weather data for {len(df)} districts.")
