import pandas as pd

from src.config import DATASET_PATH, GROUP, TARGET, TZ


def load_dataset(path=DATASET_PATH):
    df = pd.read_parquet(path)
    # on enlève les heures sans prix (donc sans cible)
    df = df.dropna(subset=["price_da", TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)

    df["time_local"] = df["time_local"].dt.tz_convert(TZ)
    df[GROUP] = df["time_local"].dt.strftime("%Y-%m-%d")
    return df.sort_values("time_local")
