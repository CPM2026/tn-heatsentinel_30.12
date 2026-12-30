import numpy as np
import pandas as pd
from scipy.optimize import linprog

def optimize_hri_resources(
    alerts_df: pd.DataFrame,
    total_ambulances: int = 120,
    total_ors_vans: int = 90,
    total_cooling_beds: int = 450,
    budget_lakhs: float = 250.0,
) -> pd.DataFrame:
    """
    Solves a Linear Programming (LP) resource allocation problem across all 38 TN districts:
    Maximizes total risk-weighted HRI protection subject to:
      1. Total 108 Ambulance standby units <= total_ambulances
      2. Total Mobile ORS / Thanneer Pandal Vans <= total_ors_vans
      3. Total PHC/GH Heatstroke Stabilization Beds <= total_cooling_beds
      4. Total operational deployment cost <= budget_lakhs (₹ Lakhs)
      5. Equity floor (minimum baseline allocation per district) & upper capacity bounds
    """
    df = alerts_df.copy().reset_index(drop=True)
    n = len(df)

    # Risk-weighted impact score per district (HHEWI * Vulnerability / 100)
    risk_weight = (df["hhewi_score"].to_numpy() * df["vulnerability_score"].to_numpy()) / 100.0
    # Boost priority for districts with active media/MSVC incidents
    media_boost = 1.0 + 0.15 * df["media_mentions"].to_numpy()
    w = risk_weight * media_boost

    # Decision variables (3 per district = 114 variables):
    # x[0..n-1]     = 108 Ambulance standby units (impact = 3.2 * w_i, cost = 0.85 L)
    # x[n..2n-1]    = Mobile ORS & Hydration Vans  (impact = 2.1 * w_i, cost = 0.45 L)
    # x[2n..3n-1]   = Heatstroke Cooling Beds     (impact = 0.9 * w_i, cost = 0.25 L)
    c = -np.concatenate([3.2 * w, 2.1 * w, 0.9 * w])  # Negative because linprog minimizes

    # Inequality constraints (A_ub @ x <= b_ub)
    row_amb = np.concatenate([np.ones(n), np.zeros(n), np.zeros(n)])
    row_van = np.concatenate([np.zeros(n), np.ones(n), np.zeros(n)])
    row_bed = np.concatenate([np.zeros(n), np.zeros(n), np.ones(n)])
    row_cost = np.concatenate([np.full(n, 0.85), np.full(n, 0.45), np.full(n, 0.25)])

    A_ub = np.vstack([row_amb, row_van, row_bed, row_cost])
    b_ub = np.array([total_ambulances, total_ors_vans, total_cooling_beds, budget_lakhs], dtype=float)

    # Bounds per variable: minimum equity floor + risk-scaled cap
    bounds = []
    for i in range(n):
        max_amb = 10.0 if df.loc[i, "hhewi_score"] >= 65 else (6.0 if df.loc[i, "hhewi_score"] >= 40 else 3.0)
        bounds.append((1.0, max_amb))
    for i in range(n):
        max_van = 8.0 if df.loc[i, "hhewi_score"] >= 65 else (5.0 if df.loc[i, "hhewi_score"] >= 40 else 2.0)
        bounds.append((1.0, max_van))
    for i in range(n):
        max_bed = 35.0 if df.loc[i, "hhewi_score"] >= 65 else (20.0 if df.loc[i, "hhewi_score"] >= 40 else 10.0)
        bounds.append((2.0, max_bed))

    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    if res.success:
        sol = res.x
        df["allocated_108_ambulances"] = np.round(sol[:n]).astype(int)
        df["allocated_ors_vans"] = np.round(sol[n:2*n]).astype(int)
        df["allocated_cooling_beds"] = np.round(sol[2*n:3*n]).astype(int)
    else:
        # Proportional fallback if constraints are overly tight
        weights_norm = w / w.sum()
        df["allocated_108_ambulances"] = np.maximum(1, np.round(weights_norm * total_ambulances)).astype(int)
        df["allocated_ors_vans"] = np.maximum(1, np.round(weights_norm * total_ors_vans)).astype(int)
        df["allocated_cooling_beds"] = np.maximum(2, np.round(weights_norm * total_cooling_beds)).astype(int)

    df["est_cost_lakhs"] = (
        df["allocated_108_ambulances"] * 0.85
        + df["allocated_ors_vans"] * 0.45
        + df["allocated_cooling_beds"] * 0.25
    ).round(2)

    df["protection_gain_index"] = (
        (df["allocated_108_ambulances"] * 3.2 + df["allocated_ors_vans"] * 2.1 + df["allocated_cooling_beds"] * 0.9)
        * (w / 10.0)
    ).round(1)

    return df.sort_values(by=["hhewi_score", "protection_gain_index"], ascending=False).reset_index(drop=True)
