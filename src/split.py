# Découpage des données :
# - oos : tout ce qui est après OOS_START (marché au quart d'heure), test à part
# - test : 20 % des jours d'avant OOS_START, tirés au hasard avec le même taux d'heures négatives
# - train : le reste, sur lequel on fait la cross-validation (toujours par jour)
# Lancer une seule fois : python -m src.split, puis commiter splits.json
import json

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import GROUP, N_SPLITS, OOS_START, SEED, SPLITS_PATH, TARGET, TZ


def make_cv():
    # même découpage par jour pour tous les modèles (à utiliser avec groups=train[GROUP])
    return StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


def make_splits(df):
    dev = df[df["time_local"] < pd.Timestamp(OOS_START, tz=TZ)]
    # on prend le premier fold comme jeu de test, soit 1/5 des jours
    train_idx, test_idx = next(make_cv().split(dev, dev[TARGET], groups=dev[GROUP]))
    test_days = sorted(dev[GROUP].iloc[test_idx].unique())
    return {"oos_start": OOS_START, "test_days": test_days}


def load_splits(path=SPLITS_PATH):
    with open(path) as f:
        return json.load(f)


def split_frames(df, splits):
    is_oos = df["time_local"] >= pd.Timestamp(splits["oos_start"], tz=TZ)
    is_test = df[GROUP].isin(splits["test_days"])
    return {
        "train": df[~is_oos & ~is_test],
        "test": df[~is_oos & is_test],
        "oos": df[is_oos],
    }


if __name__ == "__main__":
    from src.data import load_dataset

    df = load_dataset()
    splits = make_splits(df)
    with open(SPLITS_PATH, "w") as f:
        json.dump(splits, f, indent=1)

    for name, part in split_frames(df, splits).items():
        print(name, ":", len(part), "heures,", round(100 * part[TARGET].mean(), 2), "% d'heures négatives")
