# src/environment.py
import numpy as np
from dataclasses import dataclass
from typing import Tuple
from .utils import DataLoader, BatterySpec

@dataclass
class EnvConfig:
    episode_length: int = 24      # 24 hours [web:159][web:160]
    soc_bins: int = 10            # discretization for SoC
    max_charge_kw: float = 2.0
    max_discharge_kw: float = 2.0
    time_step_h: float = 1.0      # 1-hour step [web:159][web:160]

class BatterySchedulingEnvironment:
    """
    Single-day, hourly battery scheduling environment.
    State: [hour (0-23), soc (0-1), load_kw, price]
    Action: 0 = discharge, 1 = idle, 2 = charge
    Reward: negative grid cost (we minimize cost).
    """

    def __init__(self, loads_kwh: np.ndarray, tariffs: np.ndarray,
                 battery_spec: BatterySpec, config: EnvConfig | None = None):
        assert loads_kwh.shape[0] == 24
        assert tariffs.shape[0] == 24
        self.loads_kwh = loads_kwh
        self.tariffs = tariffs
        self.battery = battery_spec
        self.config = config or EnvConfig(
            max_charge_kw=battery_spec.max_power_kw,
            max_discharge_kw=battery_spec.max_power_kw,
        )

        self.time_step = self.config.time_step_h
        self.reset()

    # ---------- Core API ----------

    def reset(self) -> np.ndarray:
        self.t = 0
        # Start SoC at 50% of allowed range
        self.soc = (self.battery.min_soc + self.battery.max_soc) / 2.0
        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Apply action, update SoC and compute grid cost at this hour.
        """
        assert action in (0, 1, 2)

        load = float(self.loads_kwh[self.t])  # kWh this hour
        price = float(self.tariffs[self.t])   # Rs/kWh

        # Decide battery power based on action
        if action == 0:   # discharge
            batt_power = -self.config.max_discharge_kw
        elif action == 2: # charge
            batt_power = self.config.max_charge_kw
        else:
            batt_power = 0.0

        # Convert kW to kWh for this step
        batt_energy = batt_power * self.time_step

        # Apply efficiency for charge/discharge
        if batt_energy > 0:  # charging
            effective_energy = batt_energy * self.battery.efficiency
        elif batt_energy < 0:  # discharging
            effective_energy = batt_energy / self.battery.efficiency
        else:
            effective_energy = 0.0

        # Update SoC with constraints
        soc_kwh = self.soc * self.battery.capacity_kwh
        soc_kwh_new = soc_kwh + effective_energy
        soc_kwh_new = np.clip(
            soc_kwh_new,
            self.battery.min_soc * self.battery.capacity_kwh,
            self.battery.max_soc * self.battery.capacity_kwh,
        )
        actual_delta = soc_kwh_new - soc_kwh
        self.soc = soc_kwh_new / self.battery.capacity_kwh

        # Battery contribution to load: negative Delta SoC (discharge reduces grid load)
        batt_supply = -actual_delta  # kWh
        grid_energy = max(load - batt_supply, 0.0)  # cannot send back to grid in this simple model

        cost = grid_energy * price
        reward = -cost  # RL maximizes reward, so negative cost

        info = {
            "load_kwh": load,
            "price": price,
            "soc": self.soc,
            "grid_energy_kwh": grid_energy,
            "batt_delta_kwh": actual_delta,
            "cost": cost,
        }

        self.t += 1
        done = self.t >= self.config.episode_length
        next_state = self._get_state()

        return next_state, reward, done, info

    # ---------- Helpers ----------

    def _get_state(self) -> np.ndarray:
        hour = self.t
        load = float(self.loads_kwh[hour]) if hour < 24 else 0.0
        price = float(self.tariffs[hour]) if hour < 24 else 0.0
        return np.array([hour, self.soc, load, price], dtype=float)

    def discretize_state(self, state: np.ndarray) -> Tuple[int, int, int, int]:
        """
        Map continuous state to discrete bins for Q-learning table. [web:159][web:160]
        """
        hour = int(state[0])
        soc = state[1]
        load = state[2]
        price = state[3]

        soc_idx = int(
            np.clip(
                (soc - self.battery.min_soc)
                / (self.battery.max_soc - self.battery.min_soc + 1e-8)
                * (self.config.soc_bins - 1),
                0,
                self.config.soc_bins - 1,
            )
        )

        # Simple 3-bin discretization for load and price
        load_bins = np.linspace(0.0, max(1.0, self.loads_kwh.max()), 4)
        price_bins = np.linspace(self.tariffs.min(), self.tariffs.max(), 4)
        load_idx = int(np.digitize(load, load_bins) - 1)
        price_idx = int(np.digitize(price, price_bins) - 1)

        load_idx = int(np.clip(load_idx, 0, 2))
        price_idx = int(np.clip(price_idx, 0, 2))

        return hour, soc_idx, load_idx, price_idx
