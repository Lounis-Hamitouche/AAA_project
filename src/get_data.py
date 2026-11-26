# Téléchargement des données ENTSO-E : prix day-ahead FR et prévisions J-1 (conso, solaire, éolien) FR et DE.
# À lancer une seule fois :
#   export ENTSOE_API_KEY="ton-jeton"
#   python -m src.get_data
import os
import time

import pandas as pd
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

from src.config import DATA_PROCESSED, DATASET_PATH, ROOT, TZ

RAW = ROOT / "data" / "raw"
START = pd.Timestamp("2015-01-01", tz=TZ)
END = pd.Timestamp.now(tz=TZ).normalize() + pd.Timedelta(days=1)

# on prend "DE" et pas "DE_LU" : la zone DE_LU n'existe que depuis octobre 2018
ZONES = {"FR": "fr", "DE": "de"}


def query(client, name, zone, start, end):
    if name == "price_da":
        return client.query_day_ahead_prices(zone, start=start, end=end)
    if name == "load_fc":
        # A01 = prévision day-ahead
        return client.query_load_forecast(zone, start=start, end=end, process_type="A01")
    if name == "wind_solar_fc":
        return client.query_wind_and_solar_forecast(zone, start=start, end=end, process_type="A01")
    if name == "capacity":
        return client.query_installed_generation_capacity(zone, start=start, end=end)


def fetch(client, name, zone):
    # une requête par année, gardée en cache dans data/raw (l'année en cours est retéléchargée)
    parts = []
    for year in range(START.year, END.year + 1):
        start = max(START, pd.Timestamp(year=year, month=1, day=1, tz=TZ))
        end = min(END, pd.Timestamp(year=year + 1, month=1, day=1, tz=TZ))
        if start >= end:
            continue
        cache = RAW / f"{name}_{zone}_{year}.parquet"
        if cache.exists() and year < END.year:
            parts.append(pd.read_parquet(cache))
            continue
        try:
            df = query(client, name, zone, start, end)
        except NoMatchingDataError:
            print("pas de données :", name, zone, year)
            continue
        if isinstance(df, pd.Series):
            df = df.to_frame(name)
        df.to_parquet(cache)
        parts.append(df)
        print("ok :", name, zone, year)
        time.sleep(0.5)

    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts)
    return df[~df.index.duplicated(keep="last")].sort_index()


def to_hourly(df):
    # en UTC puis moyenne par heure (les prix sont au quart d'heure depuis octobre 2025)
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    return df.resample("1h").mean()


def sum_columns(df, word):
    # les noms de colonnes changent selon la zone, ex. "Wind Onshore" + "Wind Offshore"
    cols = [c for c in df.columns if word in str(c).lower()]
    return df[cols].sum(axis=1, min_count=1)


def build_dataset(client):
    price = to_hourly(fetch(client, "price_da", "FR"))
    out = pd.DataFrame(index=price.index)
    out["price_da"] = price.iloc[:, 0]

    for zone, tag in ZONES.items():
        load = to_hourly(fetch(client, "load_fc", zone))
        ws = to_hourly(fetch(client, "wind_solar_fc", zone))
        out[f"{tag}_load_fc"] = load.iloc[:, 0]
        out[f"{tag}_solar_fc"] = sum_columns(ws, "solar")
        out[f"{tag}_wind_fc"] = sum_columns(ws, "wind")

    # capacité solaire installée en France (une valeur par an), recopiée sur chaque heure
    cap = fetch(client, "capacity", "FR")
    cap.index = pd.DatetimeIndex(cap.index).tz_convert("UTC")
    out["fr_solar_capacity"] = sum_columns(cap, "solar").reindex(out.index, method="ffill")

    out["target"] = (out["price_da"] < 0).astype("Int8").where(out["price_da"].notna())
    out["time_local"] = out.index.tz_convert(TZ)
    out["date_local"] = out["time_local"].dt.date
    return out


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    client = EntsoePandasClient(api_key=os.environ["ENTSOE_API_KEY"])
    df = build_dataset(client)
    df.to_parquet(DATASET_PATH)

    print(df.index.min(), "->", df.index.max(), ":", len(df), "heures")
    print("heures à prix négatif :", int(df["target"].sum()))
    print(df.isna().mean().round(3))
