# test_pipeline.py
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.utils import DataLoader
from src.environment import BatterySchedulingEnvironment, EnvConfig
from src.agent import QLearningAgent, QLearningConfig

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"


def run_greedy_episode(region: str = "tn", scenario_idx: int = 0):
    dl = DataLoader(seed=42)
    load_24, tariffs_24 = dl.load_scenario(region=region, idx=scenario_idx)
    battery_spec = dl.get_battery_spec()

    env_cfg = EnvConfig()
    env = BatterySchedulingEnvironment(load_24, tariffs_24, battery_spec, env_cfg)

    agent_cfg = QLearningConfig()
    agent = QLearningAgent(env, agent_cfg)

    # Load trained Q-table
    q_path = MODELS_DIR / f"trained_agent_{region}_{scenario_idx:02d}.npy"
    if not q_path.exists():
        raise FileNotFoundError(f"Trained agent not found at {q_path}. Run train.py first.")
    agent.Q = np.load(q_path)
    agent.epsilon = 0.0  # greedy

    state = env.reset()
    done = False

    hours = []
    soc_list = []
    grid_list = []
    cost_list = []

    while not done:
        # Greedy action using the agent's Q-table
        h, s, l, p = env.discretize_state(state)
        q_vals = agent.Q[h, s, l, p, :]
        action = int(np.argmax(q_vals))
        next_state, reward, done, info = env.step(action)


        hours.append(h)
        soc_list.append(info["soc"])
        grid_list.append(info["grid_energy_kwh"])
        cost_list.append(info["cost"])

        state = next_state

    total_cost = sum(cost_list)
    print(f"[{region.upper()} {scenario_idx:02d}] Greedy policy daily cost: ₹{total_cost:.2f}")

    # Simple plot
    plt.figure(figsize=(10, 5))
    plt.subplot(2, 1, 1)
    plt.plot(hours, soc_list, marker="o")
    plt.ylabel("SoC")
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.bar(hours, grid_list)
    plt.xlabel("Hour")
    plt.ylabel("Grid energy (kWh)")
    plt.grid(True)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOTS_DIR / f"sample_day_behavior_{region}_{scenario_idx:02d}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved sample-day plot to {out_path}")


if __name__ == "__main__":
    regions = ["tn", "gj"]
    n_scenarios = 15  

    for region in regions:
        for scen_idx in range(n_scenarios):
            print(f"\n=== Testing greedy policy for {region.upper()} scenario {scen_idx:02d} ===")
            run_greedy_episode(region=region, scenario_idx=scen_idx)
