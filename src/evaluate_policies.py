# src/evaluate_policies.py
"""
Evaluate RL vs simple baselines on a single TN/GJ scenario and
produce a policy_comparison.png plot.

Baselines:
- No battery (all load from grid)
- Simple rule: charge at night, discharge in evening
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.utils import DataLoader
from src.environment import BatterySchedulingEnvironment, EnvConfig, BatterySpec
from src.agent import QLearningAgent, QLearningConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"


def simulate_policy(region: str, scen_idx: int, policy: str) -> float:
    """
    Run one greedy episode for the given policy and return total daily cost.
    policy ∈ {"rl", "no_batt", "rule"}.
    """
    dl = DataLoader(seed=42)
    load_24, tariffs_24 = dl.load_scenario(region=region, idx=scen_idx)
    battery_spec = dl.get_battery_spec()

    if policy == "no_batt":
        # No battery: cost = sum(load * price)
        return float(np.sum(load_24 * tariffs_24))

    # For RL and rule-based, we use the environment
    env_cfg = EnvConfig()
    env = BatterySchedulingEnvironment(load_24, tariffs_24, battery_spec, env_cfg)

    if policy == "rl":
        agent_cfg = QLearningConfig()
        agent = QLearningAgent(env, agent_cfg)
        q_path = MODELS_DIR / f"trained_agent_{region}_{scen_idx:02d}.npy"
        if not q_path.exists():
            raise FileNotFoundError(f"Trained agent not found at {q_path}. Run train.py first.")
        agent.Q = np.load(q_path)
        agent.epsilon = 0.0  # greedy

    state = env.reset()
    done = False
    total_cost = 0.0

    while not done:
        hour = int(state[0])

        if policy == "rl":
            # Greedy from Q-table
            h, s, l, p = env.discretize_state(state)
            q_vals = agent.Q[h, s, l, p, :]
            action = int(np.argmax(q_vals))

        elif policy == "rule":
            # Simple heuristic:
            # - Charge at night 0–5
            # - Discharge in peak 18–22
            # - Idle otherwise
            if 0 <= hour <= 5:
                action = 2  # charge
            elif 18 <= hour <= 22:
                action = 0  # discharge
            else:
                action = 1  # idle

        else:
            raise ValueError("Unknown policy")

        next_state, reward, done, info = env.step(action)
        total_cost += info["cost"]
        state = next_state

    return float(total_cost)


def compare_policies(region: str = "tn", scen_idx: int = 0):
    # Compute daily costs
    cost_no_batt = simulate_policy(region, scen_idx, "no_batt")
    cost_rule = simulate_policy(region, scen_idx, "rule")
    cost_rl = simulate_policy(region, scen_idx, "rl")

    print(f"[{region.upper()} {scen_idx:02d}] No-batt cost:  ₹{cost_no_batt:.2f}")
    print(f"[{region.upper()} {scen_idx:02d}] Rule-based cost: ₹{cost_rule:.2f}")
    print(f"[{region.upper()} {scen_idx:02d}] RL cost:        ₹{cost_rl:.2f}")

    # Bar plot
    methods = ["No battery", "Rule-based", "RL (Q-learning)"]
    costs = [cost_no_batt, cost_rule, cost_rl]

    plt.figure(figsize=(6, 4))
    bars = plt.bar(methods, costs, color=["gray", "orange", "green"])
    plt.ylabel("Daily cost (₹)")
    plt.title(f"Policy comparison [{region.upper()} scenario {scen_idx:02d}]")
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    # Annotate values
    for b, c in zip(bars, costs):
        plt.text(b.get_x() + b.get_width() / 2, c + 0.5, f"{c:.1f}",
                 ha="center", va="bottom", fontsize=9)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOTS_DIR / f"policy_comparison_{region}_{scen_idx:02d}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    print(f"Saved policy comparison plot to {out_path}")


if __name__ == "__main__":
    regions = ["tn", "gj"]
    n_scenarios = 15   # 0..14

    for region in regions:
        for scen_idx in range(n_scenarios):
            print(f"\n=== Comparing policies for {region.upper()} scenario {scen_idx:02d} ===")
            compare_policies(region=region, scen_idx=scen_idx)
