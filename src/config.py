# Constantes communes au projet
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED = ROOT / "data" / "processed"
DATASET_PATH = DATA_PROCESSED / "dataset_hourly.parquet"
SPLITS_PATH = DATA_PROCESSED / "splits.json"
FIGURES = ROOT / "reports" / "figures"

TZ = "Europe/Paris"
# à partir d'octobre 2025 le day-ahead passe au quart d'heure : on garde cette période comme test à part
OOS_START = "2025-10-01"

SEED = 42
N_SPLITS = 5

TARGET = "target"
GROUP = "date_local"  # un groupe = un jour, pour ne jamais couper une journée entre train et test
