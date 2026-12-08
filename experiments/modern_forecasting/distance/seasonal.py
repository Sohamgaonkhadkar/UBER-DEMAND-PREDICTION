"""Portable, publication-aware seasonal feature and inference functions."""

import numpy as np
import pandas as pd


DISTANCES = {
    "same_day": pd.DateOffset(days=0),
    "1d": pd.DateOffset(days=1),
    "1w": pd.DateOffset(weeks=1),
    "1m": pd.DateOffset(months=1),
    "3m": pd.DateOffset(months=3),
    "6m": pd.DateOffset(months=6),
}
METHODS = ("prior_year", "adaptive", "adaptive_bias_corrected")


def lead_bucket(issue, start):
    """Bucket by New York local calendar dates, independent of DST day length."""
    issue_date = pd.Timestamp(issue).tz_localize(None).normalize()
    start_date = pd.Timestamp(start).tz_localize(None).normalize()
    for name, offset in DISTANCES.items():
        if start_date <= issue_date + offset:
            return name
    raise ValueError("Forecast start exceeds six calendar months.")


def month_profile(panels, months):
    total = sum(panels[month][0] for month in months)
    count = sum(panels[month][1] for month in months)
    if not np.all(count > 0):
        raise ValueError("The input snapshot lacks complete weekly profiles.")
    return total / count[:, None]


def seasonal_components(panels, eligible, targets):
    """Generate released-data profiles for one target calendar month."""
    if not eligible:
        raise ValueError("No published TLC data is available for this issue time.")
    target = targets[0].to_period("M")
    if not (targets.to_period("M") == target).all():
        raise ValueError("Features require one target month per batch.")
    recent_months = eligible[-3:]
    recent = month_profile(panels, recent_months)
    long = month_profile(panels, eligible[-6:])
    year = target - 12
    prior = month_profile(panels, [year]) if year in eligible else long
    band = [month for month in (year - 1, year, year + 1) if month in eligible]
    seasonal = month_profile(panels, band) if band else prior
    pairs = [month for month in recent_months if month - 12 in eligible]
    if pairs:
        now = month_profile(panels, pairs).mean(axis=0)
        then = month_profile(panels, [month - 12 for month in pairs]).mean(axis=0)
        ratio = np.clip((now + now.sum() / then.sum()) / (then + 1), .55, 1.65)
    else:
        ratio = 1.0
    slots = targets.day_of_week.to_numpy() * 96 + targets.hour * 4 + targets.minute // 15
    return np.stack((recent[slots], prior[slots], long[slots], (seasonal * ratio)[slots]), axis=-1)


def candidates(components, zone_boroughs, coefficients, multipliers):
    adaptive = (components * coefficients[zone_boroughs]).sum(axis=-1)
    return {
        "prior_year": components[:, :, 1],
        "adaptive": adaptive,
        "adaptive_bias_corrected": adaptive * multipliers[zone_boroughs],
    }


def routed_forecast(predictions, zone_boroughs, choices):
    values = np.empty_like(predictions["adaptive"])
    for index, model in enumerate(choices):
        columns = zone_boroughs == index
        values[:, columns] = predictions[model][:, columns]
    return values
