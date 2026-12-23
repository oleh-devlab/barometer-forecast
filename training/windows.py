import numpy as np
import pandas as pd

RAIN = 2              # код опадів у стовпці weather
STEPS_PER_HOUR = 2    # у таблиці рядок кожні 30 хвилин


def is_rain(df):
    """1 = опади, 0 = сухо, порожньо = невідомо."""
    weather = df["weather"].astype(float)
    return (weather == RAIN).astype(float).where(weather.notna())


def make_features(df, window):
    """Входи моделі для кожного рядка таблиці з кроком 30 хвилин.

    Потрібні стовпці time (UTC), pressure (QNH, гПа) і weather (2 = опади).
    window: скільки годин історії бачить модель

    d0 (остання зміна тиску) ... d{2*window-1} (найдавніша),
    p (тиск зараз), час доби, пора року й rain_now (1, якщо опади вже йдуть).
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
    X["rain_now"] = is_rain(df)
    return X


def make_windows(df, window, horizon):
    """Приклади для навчання: входи, відповіді й час. Лише повні рядки.

    horizon: на скільки годин уперед дивимося

    X:    те, що дає make_features
    y:    1, якщо опади були хоч раз у наступні horizon годин, інакше 0.
          Є в таблиці стовпець real_rain, то рахується лише справжній дощ
    time: момент «зараз» для кожного рядка
    """
    X = make_features(df, window)

    rain = df["real_rain"].astype(float) if "real_rain" in df else is_rain(df)
    steps = range(1, horizon * STEPS_PER_HOUR + 1)
    future = pd.concat([rain.shift(-s) for s in steps], axis=1)
    y = future.max(axis=1, skipna=False)              # порожнє, якщо чогось не знаємо

    ok = X.notna().all(axis=1) & y.notna()
    return X[ok], y[ok].astype(int), df["time"][ok]