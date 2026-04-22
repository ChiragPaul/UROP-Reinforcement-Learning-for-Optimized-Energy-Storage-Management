# src/config.py
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"


@dataclass
class TrainingConfig:
    n_episodes: int = 200
    seed: int = 42
    region: str = "tn"       # "tn" or "gj"
    scenario_idx: int = 0    # 0..14


DEFAULT_TRAINING_CONFIG = TrainingConfig()
