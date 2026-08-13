import logging

logger = logging.getLogger(__name__)

# ============================================================
# Centralized Risk Weights — PART 15
# wetness=0.55, cracks=0.35, visibility=0.10, roadDamage=0.00
# Active weights sum to exactly 1.00.
# Road Damage contributes 0% to numerical risk (unreliable detector).
# Visual overlays for potholes/cracks remain unchanged.
# ============================================================
RISK_WEIGHTS = {
    "wetness":    0.55,
    "cracks":     0.35,
    "visibility": 0.10,
    "roadDamage": 0.00,
}


def calculate_risk(weather_data, road_damage_data):
    """
    Calculates the per-frame risk score using centralized weights.

    Returns (current_frame_risk, frame_risk_breakdown).

    Risk sources:
      - Wetness:     evidence-based score from detect_weather() (0-100)
      - Cracks:      count × area formula (0-100)
      - Visibility:  100 - visibility_score (0-100)
      - Road Damage: always 0.0 — pothole detector unreliable (PART 16)

    No condition-string-based risk values (no Wet=90, Damp=60, etc).
    """
    # PART 17: Per-frame risk formula

    # 1. Wetness Risk — directly from segmentation evidence (0-100)
    weather_risk = float(weather_data.get("wetness_risk", 0.0))
    weather_risk = max(0.0, min(100.0, weather_risk))

    # 2. Visibility Risk (0-100)
    visibility = float(weather_data.get("visibility", 100.0))
    visibility_risk = max(0.0, min(100.0, 100.0 - visibility))

    # 3. Crack Severity (0-100)
    cracks = [d for d in road_damage_data if d.get("type") == "Crack"]
    crack_risk = 0.0
    if cracks:
        num_cracks = len(cracks)
        total_area = sum(
            max(0, int(d.get("bbox", [0, 0, 0, 0])[2]))
            * max(0, int(d.get("bbox", [0, 0, 0, 0])[3]))
            for d in cracks
        )
        crack_risk = min(
            100.0,
            (num_cracks * 10.0) + (total_area / 1000.0)
        )

    # 4. Road Damage / Potholes — PART 16: always 0.0
    road_damage_risk = 0.0

    # 5. Weighted total risk
    current_frame_risk = (
        weather_risk   * RISK_WEIGHTS["wetness"]
        + crack_risk   * RISK_WEIGHTS["cracks"]
        + visibility_risk * RISK_WEIGHTS["visibility"]
        # roadDamage weight is 0.00 — excluded from formula
    )
    current_frame_risk = max(0.0, min(100.0, current_frame_risk))

    frame_risk_breakdown = {
        "wetness":    round(weather_risk, 2),
        "cracks":     round(crack_risk, 2),
        "roadDamage": 0.0,
        "visibility": round(visibility_risk, 2),
    }

    # PART 29: Per-frame risk debug log
    logger.info(
        f"RISK_CALC: wetness={weather_risk:.2f} cracks={crack_risk:.2f} "
        f"visibility={visibility_risk:.2f} roadDamage=0.00 "
        f"weights={RISK_WEIGHTS['wetness']}/{RISK_WEIGHTS['cracks']}/{RISK_WEIGHTS['visibility']} "
        f"frameRisk={current_frame_risk:.2f}"
    )

    return (round(current_frame_risk, 2), frame_risk_breakdown)


def generate_future_lap_prediction(timeline_data):
    """
    Predicts future lap conditions based on the observed risk timeline using EWMA.
    Returns a list of projected values.
    """
    if not timeline_data:
        return []

    # Extract risk scores
    scores = [item["riskScore"] for item in timeline_data]

    if not scores:
        return []

    # Calculate EWMA to find the recent trend
    alpha = 0.2
    ewma = scores[0]
    for score in scores[1:]:
        ewma = alpha * score + (1 - alpha) * ewma

    # Calculate simple trend based on the difference between latest score and EWMA
    latest_score = scores[-1]
    trend_diff = latest_score - ewma

    predictions = []

    # Project for next 3 laps based on trend
    current_proj = latest_score
    for lap in range(1, 4):
        # Dampen the trend slightly for future laps to prevent runaway projections
        current_proj += trend_diff * 0.8
        current_proj = max(0, min(100, current_proj))

        condition = "Safe"
        details = "Track is clear. Optimal conditions for pushing."

        if current_proj > 60:
            condition = "High Risk"
            details = "Track conditions likely to remain unsafe. Consider pitting or changing strategy."
        elif current_proj > 30:
            condition = "Moderate Risk"
            details = "Track conditions are mixed. Monitor tire temperatures closely."

        predictions.append({
            "lap": f"+{lap}",
            "projectedRisk": round(current_proj, 2),
            "condition": condition,
            "details": details,
        })

    return predictions
