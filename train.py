# train.py
import json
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

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)


def run_training(
    n_episodes: int = 200,
    seed: int = 42,
    region: str = "tn",       # 'tn' (Telangana/TN-like) or 'gj' (Gujarat)
    scenario_idx: int = 0,    # 0..14
):
    np.random.seed(seed)

    dl = DataLoader(seed=seed)
    load_24, tariffs_24 = dl.load_scenario(region=region, idx=scenario_idx)
    battery_spec = dl.get_battery_spec()

    env_cfg = EnvConfig()
    env = BatterySchedulingEnvironment(load_24, tariffs_24, battery_spec, env_cfg)

    agent_cfg = QLearningConfig()
    agent = QLearningAgent(env, agent_cfg)

    episode_costs = []

    for ep in range(n_episodes):
        state = env.reset()
        done = False
        total_cost = 0.0

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_cost += info["cost"]

        agent.decay_epsilon()
        episode_costs.append(total_cost)

        if (ep + 1) % 10 == 0:
            print(
                f"[{region}-{scenario_idx:02d}] "
                f"Episode {ep+1}/{n_episodes}, Cost: {total_cost:.2f}, "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    # Save Q-table
    q_path = MODELS_DIR / f"trained_agent_{region}_{scenario_idx:02d}.npy"
    np.save(q_path, agent.Q)

    # Save training log
    log = {
        "region": region,
        "scenario_idx": scenario_idx,
        "n_episodes": n_episodes,
        "episode_costs": episode_costs,
        "final_epsilon": agent.epsilon,
    }
    log_path = RESULTS_DIR / f"training_log_{region}_{scenario_idx:02d}.json"
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)

    # Plot training progress
    plt.figure(figsize=(8, 4))
    plt.plot(episode_costs, label="Episode cost")
    window = 10
    if len(episode_costs) >= window:
        mov_avg = np.convolve(episode_costs, np.ones(window) / window, mode="valid")
        plt.plot(range(window - 1, len(episode_costs)), mov_avg, label=f"{window}-ep moving avg")
    plt.xlabel("Episode")
    plt.ylabel("Daily cost (₹)")
    plt.title(f"Training progress [{region.upper()} scenario {scenario_idx:02d}]")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plot_path = PLOTS_DIR / f"training_progress_{region}_{scenario_idx:02d}.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print(f"Saved Q-table to {q_path}")
    print(f"Saved training log to {log_path}")
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    # Train on ALL scenarios for both regions
    regions = ["tn", "gj"]
    n_scenarios = 15      
    n_episodes = 200

    for region in regions:
        for scen_idx in range(n_scenarios):
            print(f"\n=== Training {region.upper()} scenario {scen_idx:02d} ===")
            run_training(
                n_episodes=n_episodes,
                seed=42,
                region=region,
                scenario_idx=scen_idx,
            )
