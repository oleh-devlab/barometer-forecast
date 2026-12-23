"""Архіви DWD (Гьорліц, станція 01684) -> дві таблиці time, pressure, weather.

python training/prepare_goerlitz.py

Читає чотири zip з training/data/goerlitz і пише поруч із UKLL_30min.csv:
    goerlitz_tenths.csv    тиск із десятими гПа
    goerlitz_whole.csv     той самий тиск, округлений униз до цілих, як у METAR

Джерело даних: Deutscher Wetterdienst (DWD), CC BY 4.0.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path("training/data/goerlitz")
TARGET = Path("training/data")

HEIGHT = 239        # висота станції над рівнем моря, м
STEP = "30min"
SPIKE = 4           # гПа: одинокий стрибок туди й назад більший за це вважаємо помилкою
CLEAR, RAIN = 0, 2  # ті самі коди, що в prepare.py; хмар (1) датчик не бачить


def read_dwd(pattern, columns):
    """Склеює архіви в одну таблицю з часом (UTC) в індексі."""
    paths = sorted(SOURCE.glob(pattern))
    if not paths:
        raise SystemExit(f"Немає файлів {pattern} у {SOURCE}")

    parts = [pd.read_csv(p, sep=";", skipinitialspace=True, na_values=[-999]) for p in paths]
    df = pd.concat(parts)
    df.columns = df.columns.str.strip()
    df.index = pd.to_datetime(df["MESS_DATUM"].astype(str), format="%Y%m%d%H%M")
    df = df[~df.index.duplicated()].sort_index()
    return df[columns].asfreq("10min")      # пропущені виміри стають порожніми


def to_sea_level(p): # todo: винести, як і решту
    """Тиск на станції -> QNH, та сама формула, що й для телефона."""
    return (p ** 0.190263 + 8.417286e-5 * HEIGHT) ** (1 / 0.190263)


def drop_spikes(p):
    before, after = p - p.shift(1), p - p.shift(-1)
    spike = (before.abs() > SPIKE) & (after.abs() > SPIKE) & (before * after > 0)
    return p.mask(spike)


def rain_per_step(flag):
    """Чи були опади за пів години, що закінчилася цієї миті.

    Час у DWD позначає кінець десятихвилинки, тож майбутнє сюди не потрапляє.
    """
    groups = flag.resample(STEP, closed="right", label="right")
    rained = groups.max() > 0
    complete = groups.count() == 3
    weather = pd.Series(np.nan, index=rained.index)
    weather[complete] = CLEAR
    weather[rained] = RAIN                  # один мокрий вимір уже доводить дощ
    return weather


pressure = read_dwd("10minutenwerte_TU_*.zip", "PP_10")
flag = read_dwd("10minutenwerte_nieder_*.zip", "RWS_IND_10")

pressure = to_sea_level(drop_spikes(pressure))
weather = rain_per_step(flag)

table = pd.DataFrame({"pressure": pressure.resample(STEP).asfreq()})
table["weather"] = weather.reindex(table.index).astype("Int64")
table.index.name = "time"

tenths = table.assign(pressure=table["pressure"].round(1))
whole = table.assign(pressure=np.floor(table["pressure"]))

for name, df in [("goerlitz_tenths.csv", tenths), ("goerlitz_whole.csv", whole)]:
    df.to_csv(TARGET / name)
    print(f"{name}: {len(df)} рядків, без тиску {df['pressure'].isna().sum()}, без опадів {df['weather'].isna().sum()}")