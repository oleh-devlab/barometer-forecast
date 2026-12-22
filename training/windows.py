import numpy as np
import pandas as pd

RAIN = 2              # код опадів у стовпці weather
STEPS_PER_HOUR = 2    # у таблиці рядок кожні 30 хвилин


def make_features(df, window):
    """Входи моделі для кожного рядка таблиці з кроком 30 хвилин.

    Потрібні лише стовпці time (UTC) і pressure (QNH, гПа).
    window: скільки годин історії бачить модель

    d0 (остання зміна тиску) ... d{2*window-1} (найдавніша),
    p (тиск зараз), час доби й пора року.
    Де бракує історії або є пропуск, у рядку лишаються порожні клітинки.
    """
    p = df["pressure"].astype(float)
    diff = p.diff()                                   # зміна за 30 хвилин

    X = pd.DataFrame({f"d{i}": diff.shift(i) for i in range(window * STEPS_PER_HOUR)})
    X["p"] = (p - 1013) / 10

    day = 2 * np.pi * (df["time"].dt.hour + df["time"].dt.minute / 60) / 24
    year = 2 * np.pi * df["time"].dt.dayofyear / 365.25
    X["day_sin"], X["day_cos"] = np.sin(day), np.cos(day)
    X["year_sin"], X["year_cos"] = np.sin(year), np.cos(year)
    return X


def make_windows(df, window, horizon):
    """Приклади для навчання: входи, відповіді й час. Лише повні рядки.

    horizon: на скільки годин уперед дивимося

    X:    те, що дає make_features
    y:    1, якщо опади були хоч в одну з наступних horizon годин, інакше 0
    time: момент «зараз» для кожного рядка
    """
    X = make_features(df, window)

    weather = df["weather"].astype(float)
    rain = (weather == RAIN).astype(float).where(weather.notna())
    steps = range(1, horizon * STEPS_PER_HOUR + 1)
    future = pd.concat([rain.shift(-s) for s in steps], axis=1)
    y = future.max(axis=1, skipna=False)              # порожнє, якщо чогось не знаємо

    ok = X.notna().all(axis=1) & y.notna()
    return X[ok], y[ok].astype(int), df["time"][ok]