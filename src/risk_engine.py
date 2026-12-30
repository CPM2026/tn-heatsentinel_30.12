import pandas as pd
import numpy as np

def compute_hazard_score(row: pd.Series) -> float:
    """Computes 0-100 Physical Hazard Score (H) calibrated for Coastal vs Interior TN."""
    wbgt = float(row["wbgt_proxy_c"])
    max_t = float(row["today_max_c"])
    zone = str(row["zone"])

    # Coastal districts experience dangerous heat stress at lower dry-bulb temperatures due to humidity
    if zone == "Coastal":
        wbgt_score = np.clip((wbgt - 26.0) / (33.5 - 26.0) * 100.0, 0, 100)
        temp_score = np.clip((max_t - 32.0) / (41.0 - 32.0) * 100.0, 0, 100)
    else:
        wbgt_score = np.clip((wbgt - 25.5) / (33.0 - 25.5) * 100.0, 0, 100)
        temp_score = np.clip((max_t - 34.0) / (43.0 - 34.0) * 100.0, 0, 100)

    return round(float(0.65 * wbgt_score + 0.35 * temp_score), 1)

def compute_persistence_score(row: pd.Series) -> float:
    """Computes 0-100 Multi-Day Accumulation & Nighttime Recovery Score (A)."""
    prev_avg = float(row["prev_2d_avg_max_c"])
    night_min = float(row["today_min_c"])

    day_persist = np.clip((prev_avg - 33.0) / (41.0 - 33.0) * 100.0, 0, 100)
    night_stress = np.clip((night_min - 24.0) / (30.0 - 24.0) * 100.0, 0, 100)
    return round(float(0.6 * day_persist + 0.4 * night_stress), 1)

def assign_alert_level(hhewi: float) -> str:
    if hhewi >= 85.0:
        return "RED (Emergency)"
    elif hhewi >= 65.0:
        return "ORANGE (Action)"
    elif hhewi >= 40.0:
        return "YELLOW (Watch)"
    return "GREEN (Normal)"

def fuse_risk_scores(
    weather_df: pd.DataFrame,
    media_df: pd.DataFrame,
    vuln_csv_path: str = "data/static_vulnerability.csv",
) -> pd.DataFrame:
    vuln_df = pd.read_csv(vuln_csv_path)[["district", "vulnerability_score"]]
    df = weather_df.merge(vuln_df, on="district", how="left")
    df["vulnerability_score"] = df["vulnerability_score"].fillna(65.0)

    # Aggregate Event-Based Media Signal (E) per district
    if not media_df.empty:
        dist_media = (
            media_df[media_df["district"] != "Statewide / Unspecified"]
            .groupby("district")
            .agg(
                media_mentions=("title", "count"),
                media_max_sev=("severity_score", "max"),
            )
            .reset_index()
        )
        df = df.merge(dist_media, on="district", how="left")
    else:
        df["media_mentions"] = 0
        df["media_max_sev"] = 0

    df["media_mentions"] = df["media_mentions"].fillna(0).astype(int)
    df["media_max_sev"] = df["media_max_sev"].fillna(0.0)

    # Compute sub-scores (0-100)
    df["hazard_score"] = df.apply(compute_hazard_score, axis=1)
    df["ebs_media_score"] = np.clip(
        df["media_max_sev"] + (df["media_mentions"] * 12.0), 0, 100
    ).round(1)
    df["persistence_score"] = df.apply(compute_persistence_score, axis=1)

    # Composite HHEWI Formula
    df["hhewi_score"] = (
        0.40 * df["hazard_score"]
        + 0.25 * df["ebs_media_score"]
        + 0.20 * df["vulnerability_score"]
        + 0.15 * df["persistence_score"]
    ).round(1)

    df["alert_level"] = df["hhewi_score"].apply(assign_alert_level)
    df = df.sort_values(by="hhewi_score", ascending=False).reset_index(drop=True)
    return df
