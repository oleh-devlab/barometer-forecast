import numpy as np
import pandas as pd


def make_windows(df, window, horizon):
    """window: скільки годин історії, horizon: на скільки годин уперед."""
    p = df["pressure"].astype(float)
    diff = p.diff()                                   # зміна за годину

    X = pd.DataFrame({f"d{i}": diff.shift(i) for i in range(window)})
    X["p"] = (p - 1013) / 10

    day = 2 * np.pi * df["time"].dt.hour / 24
    year = 2 * np.pi * df["time"].dt.dayofyear / 365.25
    X["day_sin"], X["day_cos"] = np.sin(day), np.cos(day)
    X["year_sin"], X["year_cos"] = np.sin(year), np.cos(year)

    y = df["weather"].shift(-horizon)                 # погода в майбутньому

    ok = X.notna().all(axis=1) & y.notna()            # лише цілі вікна
    return X[ok], y[ok].astype(int), df["time"][ok]