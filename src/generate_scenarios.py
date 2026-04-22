# src/generate_scenarios.py
"""
Generate synthetic but realistic tariff and load scenarios for:
- Telangana-like (tn)
- Gujarat (gj)

Tariffs are anchored in real slab rates:
- Telangana LT-I(B)(ii): Above 200 units/month, energy charge around Rs 9–11/kWh
  in recent tariff orders and calculators. We pick 9.0 as a conservative base. [web:173][web:184]
- Gujarat DGVCL / GERC RGP residential: top slab 520 paise = Rs 5.20/kWh for >250 units. [web:179]

Loads are anchored in IBPSA BSO 2022 analysis of AC households:
- Daily 11–19 kWh.
- Hourly min about 0.2 kWh.
- Peak 1.1–2.1 kWh, especially evening. [web:180][web:182]
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PROC = PROJECT_ROOT / "data" / "processed"
DATA_PROC.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(123)


def build_base_load_shape() -> np.ndarray:
    """
    Base 24h profile (unitless shape), later scaled so that:
    - min ~0.2 kWh
    - evening peak ~1.1–2.1 kWh
    - daily total 11–19 kWh. [web:180][web:182]
    """
    hours = np.arange(24)

    # Night low
    night = 0.2 * np.ones(24)

    # Morning bump ~7-10
    morning_peak = np.exp(-0.5 * ((hours - 8) / 1.8) ** 2)

    # Daytime moderate ~11-16
    day_peak = 0.5 * np.exp(-0.5 * ((hours - 13) / 3.0) ** 2)

    # Strong evening peak ~18-22
    evening_peak = 2.0 * np.exp(-0.5 * ((hours - 20) / 2.5) ** 2)

    shape = night + morning_peak + day_peak + evening_peak
    shape = shape / shape.sum()  # normalize
    return shape


def generate_daily_load(shape: np.ndarray, target_kwh: float) -> np.ndarray:
    """
    Scale base shape to target daily kWh and add noise.
    """
    profile = target_kwh * shape
    # 15–20% noise as fraction of value, maintain >=0.1 kWh. [web:180]
    noise_scale = 0.18
    noise = RNG.normal(0.0, noise_scale * profile.max(), size=24)
    profile = np.clip(profile + noise, 0.1, None)
    return profile


def build_tou_profile(base_rate: float,
                      night_discount: float,
                      evening_surcharge: float,
                      morning_surcharge: float = 0.0) -> np.ndarray:
    """
    Construct 24h ToU around a base energy charge (Rs/kWh).
    - Night cheaper by night_discount.
    - Morning and evening more expensive by surcharges.
    Pattern inspired by Indian ToD designs (off-peak at night, peak evening). [web:166][web:170]
    """
    hours = np.arange(24)
    rate = np.full(24, base_rate, dtype=float)

    # Night 0–5 off-peak
    night_mask = (hours >= 0) & (hours <= 5)
    rate[night_mask] = base_rate - night_discount

    # Morning 6–9
    morning_mask = (hours >= 6) & (hours <= 9)
    rate[morning_mask] = base_rate + morning_surcharge

    # Day 10–16: near base
    # Evening 17–22: strong peak
    evening_mask = (hours >= 17) & (hours <= 22)
    rate[evening_mask] = base_rate + evening_surcharge

    # Late evening 23: slightly above base
    rate[23] = base_rate + 0.2 * evening_surcharge

    # Small per-hour noise ±5% of base
    noise = RNG.normal(0.0, 0.05 * base_rate, size=24)
    rate = np.clip(rate + noise, 0.5, None)
    return rate


def generate_state_scenarios(region: str,
                             n_scenarios: int = 15) -> None:
    """
    Generate tariff and load CSVs for given region: 'tn' or 'gj'.
    """
    assert region in ("tn", "gj")
    base_shape = build_base_load_shape()

    for i in range(n_scenarios):
        # --- Choose base rate and ToU modifiers based on region ---

        if region == "tn":
            # Telangana/TN high-slab domestic: around 9 Rs/kWh for 301–400 units, with
            # some slabs going to ~10–11 Rs/kWh above 500 units. [web:173][web:184]
            base_rate = 9.0

            # More aggressive ToU spread
            night_discount = RNG.uniform(1.2, 1.8)   # Rs cheaper at night
            evening_surcharge = RNG.uniform(0.8, 1.3)  # Rs more in evening
            morning_surcharge = RNG.uniform(0.3, 0.7)

            # Target daily kWh in IBPSA range: 11–19 kWh. [web:180][web:182]
            target_kwh = RNG.uniform(12.0, 18.0)

        else:  # 'gj'
            # Gujarat RGP top slab >250 units = 520 paise = 5.20 Rs/kWh. [web:179]
            base_rate = 5.20

            # Slightly milder ToU spread than TN
            night_discount = RNG.uniform(0.7, 1.2)
            evening_surcharge = RNG.uniform(0.5, 0.9)
            morning_surcharge = RNG.uniform(0.2, 0.5)

            target_kwh = RNG.uniform(11.0, 17.0)

        # --- Build profiles ---

        tou = build_tou_profile(
            base_rate=base_rate,
            night_discount=night_discount,
            evening_surcharge=evening_surcharge,
            morning_surcharge=morning_surcharge,
        )

        load = generate_daily_load(base_shape, target_kwh=target_kwh)

        # --- Save to CSVs ---

        tou_df = pd.DataFrame({
            "hour": np.arange(24, dtype=int),
            "rate_rs_per_kwh": tou,
            "block": [f"{region.upper()}_HIGH_USE"] * 24,
        })

        load_df = pd.DataFrame({
            "hour": np.arange(24, dtype=int),
            "load_kwh": load,
        })

        tou_path = DATA_PROC / f"{region}_tou_residential_{i:02d}.csv"
        load_path = DATA_PROC / f"{region}_load_profile_{i:02d}.csv"

        tou_df.to_csv(tou_path, index=False)
        load_df.to_csv(load_path, index=False)

        print(f"[{region}] Scenario {i:02d}: wrote {tou_path.name}, {load_path.name}")


def main():
    generate_state_scenarios("tn", n_scenarios=15)
    generate_state_scenarios("gj", n_scenarios=15)


if __name__ == "__main__":
    main()
