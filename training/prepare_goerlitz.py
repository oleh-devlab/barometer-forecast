"""Архіви DWD (Гьорліц, станція 01684) -> дві таблиці time, pressure, weather.

python training/prepare_goerlitz.py

Читає чотири zip з training/data/goerlitz і пише поруч із UKLL_30min.csv:
    goerlitz_tenths.csv    тиск із десятими гПа
    goerlitz_whole.csv     той самий тиск, округлений униз до цілих, як у METAR

Стовпці результату:
    time       час, UTC, кожні 30 хвилин
    pressure   тиск, зведений до рівня моря, гПа
    weather    0 = сухо, 2 = будь-які опади, навіть сліди (те, що видно у вікно)
    real_rain  1, якщо за пів години був справжній дощ: від REAL_RAIN мм за 10 хвилин

Джерело даних: Deutscher Wetterdienst (DWD), CC BY 4.0.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path("training/data/goerlitz")
TARGET = Path("training/data")

HEIGHT = 239        # висота станції над рівнем моря, м
STEP = "30min"
SPIKE = 4           # гПа: одинокий стрибок туди й назад більший за це вважаємо помилкою
REAL_RAIN = 0.1     # мм за 10 хвилин: від цього дощ вважаємо справжнім
CLEAR, RAIN = 0, 2  # ті самі коди, що в prepare.py; хмар (1) датчик не бачить


def read_dwd(pattern, columns):
    """Склеює архіви в одну таблицю з часом (UTC) в індексі."""
    paths = sorted(SOURCE.glob(pattern))
    if not paths:
        raise SystemExit(f"Немає файлів {pattern} у {SOURCE}")

    parts = [pd.read_csv(p, sep=";", skipinitialspace=True, na_values=[-999]) for p in paths]
    df = pd.concat(parts)
    df.columns = df.columns.str.strip()
    df.index = pd.to_datetime(df["MESS_DATUM"].astype(str), format="%Y%m%d%H%M")
    df = df[~df.index.duplicated()].sort_index()
    return df[columns].asfreq("10min")      # пропущені виміри стають порожніми


def to_sea_level(p):
    """Тиск на станції -> QNH, та сама формула, що й для телефона."""
    return (p ** 0.190263 + 8.417286e-5 * HEIGHT) ** (1 / 0.190263)


def drop_spikes(p):
    before, after = p - p.shift(1), p - p.shift(-1)
    spike = (before.abs() > SPIKE) & (after.abs() > SPIKE) & (before * after > 0)
    return p.mask(spike)


def rain_per_step(flag):
    """1, якщо за пів години, що закінчилася цієї миті, хоч раз було flag = 1.

    Час у DWD позначає кінець десятихвилинки, тож майбутнє сюди не потрапляє.
    """
    groups = flag.resample(STEP, closed="right", label="right")
    rained = groups.max() > 0
    complete = groups.count() == 3
    result = pd.Series(np.nan, index=rained.index)
    result[complete] = 0
    result[rained] = 1                      # один мокрий вимір уже доводить дощ
    return result


pressure = read_dwd("10minutenwerte_TU_*.zip", "PP_10")
rain = read_dwd("10minutenwerte_nieder_*.zip", ["RWS_IND_10", "RWS_10"])

pressure = to_sea_level(drop_spikes(pressure))
any_rain = rain_per_step(rain["RWS_IND_10"])
real_rain = rain_per_step((rain["RWS_10"] >= REAL_RAIN).astype(float).where(rain["RWS_10"].notna()))

table = pd.DataFrame({"pressure": pressure.resample(STEP).asfreq()})
table["weather"] = any_rain.map({0: CLEAR, 1: RAIN}).reindex(table.index).astype("Int64")
table["real_rain"] = real_rain.reindex(table.index).astype("Int64")
table.index.name = "time"

tenths = table.assign(pressure=table["pressure"].round(1))
whole = table.assign(pressure=np.floor(table["pressure"]))

for name, df in [("goerlitz_tenths.csv", tenths), ("goerlitz_whole.csv", whole)]:
    df.to_csv(TARGET / name)
    print(f"{name}: {len(df)} рядків, без тиску {df['pressure'].isna().sum()}, без опадів {df['weather'].isna().sum()}")