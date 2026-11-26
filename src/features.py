# Toutes les features viennent de prévisions J-1 ou du calendrier : elles sont connues la veille à midi.
# Ce sont des calculs ligne par ligne (rien n'est appris sur les données), donc on peut les faire
# avant le split. L'imputation et le scaling restent dans le Pipeline.
import holidays
import numpy as np

from src.config import TARGET

# colonnes brutes du Parquet (prévisions J-1 ENTSO-E, en MW)
RAW_COLUMNS = [
    "fr_load_fc",
    "fr_solar_fc",
    "fr_wind_fc",
    "de_load_fc",
    "de_solar_fc",
    "de_wind_fc",
    "fr_solar_capacity",  # sert seulement à calculer fr_solar_cf
]

FEATURES = [
    "fr_load_fc",
    "fr_solar_fc",
    "fr_wind_fc",
    "fr_residual_fc",
    "fr_vre_share",
    "fr_solar_cf",
    "de_load_fc",
    "de_vre_fc",
    "de_residual_fc",
    "de_vre_share",
    "fr_de_residual_sum",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "is_offday",
]

ENGINEERED = [f for f in FEATURES if f not in RAW_COLUMNS]

# ne doivent jamais servir de features : le prix, la cible, et ce qui donne l'année
FORBIDDEN = ["price_da", TARGET, "year", "fr_solar_capacity"]


def add_features(df):
    df = df.copy()
    t = df["time_local"]

    # charge résiduelle = consommation - (solaire + éolien)
    fr_vre = df["fr_solar_fc"] + df["fr_wind_fc"]
    df["fr_residual_fc"] = df["fr_load_fc"] - fr_vre
    df["fr_vre_share"] = fr_vre / df["fr_load_fc"]
    # facteur de charge : enlève l'effet de la hausse du parc solaire installé
    df["fr_solar_cf"] = df["fr_solar_fc"] / df["fr_solar_capacity"]

    df["de_vre_fc"] = df["de_solar_fc"] + df["de_wind_fc"]
    df["de_residual_fc"] = df["de_load_fc"] - df["de_vre_fc"]
    df["de_vre_share"] = df["de_vre_fc"] / df["de_load_fc"]

    # les marchés FR et DE sont couplés, donc on regarde aussi le surplus des deux pays ensemble
    df["fr_de_residual_sum"] = df["fr_residual_fc"] + df["de_residual_fc"]

    # encodage cyclique : 23 h et 0 h sont proches
    df["hour_sin"] = np.sin(2 * np.pi * t.dt.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * t.dt.hour / 24)
    df["month_sin"] = np.sin(2 * np.pi * (t.dt.month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (t.dt.month - 1) / 12)

    # jour off = samedi, dimanche ou jour férié
    fr_holidays = holidays.France(years=range(t.dt.year.min(), t.dt.year.max() + 1))
    is_holiday = t.dt.date.isin(list(fr_holidays.keys()))
    df["is_offday"] = ((t.dt.dayofweek >= 5) | is_holiday).astype(int)

    return df


def get_X_y(df, features=FEATURES):
    assert not set(features) & set(FORBIDDEN), "feature interdite dans la liste"
    return df[features], df[TARGET]
