"""Іспит: одна оцінка готової моделі на роках, яких не бачили ні вона, ні ми.

python training/exam.py
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from model import HORIZON, THRESHOLD, WINDOW, Net
from windows import STEPS_PER_HOUR, make_windows

TRAIN_UNTIL = 2021
EXAM_YEARS = [2024, 2025]


def zambretti(X, month):
    """Літера A..Z за тиском, його зміною за 3 години й сезоном (вітру не знаємо).

    Числа з відкритої програми pywws, модуль ZambrettiCore.
    """
    p = (X["p"] * 10 + 1013).to_numpy()
    change = X[[f"d{i}" for i in range(3 * STEPS_PER_HOUR)]].sum(axis=1).round(2).to_numpy()
    summer = month.between(4, 9).to_numpy() * 3.2

    rising, falling = change >= 1.6, change <= -1.6
    steady = ~rising & ~falling
    letters = np.empty(len(X), dtype=object)
    for mask, number, table in [
        (rising, 0.1740 * (1031.40 - p - summer), "ABBCFGIJLMMQTY"),
        (falling, 0.1553 * (1029.95 - p + summer), "BDHORUVXXZ"),
        (steady, 0.2314 * (1030.81 - p), "ABBBEKNNPPSWWXXXZ"),
    ]:
        row = np.floor(number + 0.5).clip(0, len(table) - 1).astype(int)
        letters[mask] = np.array(list(table))[row[mask]]
    return pd.Series(letters, index=X.index)


def rain_share(keys):
    """Для кожного рядка: як часто за таких самих ознак дощило в навчальні роки."""
    table = pd.concat([*keys, y.rename("y")], axis=1)
    names = list(table.columns[:-1])
    share = table[is_train].groupby(names)["y"].mean().clip(0.01, 0.99).rename("share")
    return table[names].join(share, on=names)["share"].fillna(base)


def loss(prob, rows):
    p, actual = torch.tensor(prob[rows].to_numpy()), torch.tensor(y[rows].to_numpy())
    return nn.functional.binary_cross_entropy(p.double(), actual.double()).item()


def score(name, prob, predicted, rows):
    said, actual = predicted[rows], y[rows] == 1
    tp = (said & actual).sum()
    recall, precision = tp / actual.sum(), tp / max(said.sum(), 1)
    f1 = 2 * tp / (said.sum() + actual.sum())
    print(f"{name:16} похибка {loss(prob, rows):.4f}  |  recall {recall:.2f}, precision {precision:.2f}, F1 {f1:.3f}")


df = pd.read_csv("training/data/goerlitz_tenths.csv", parse_dates=["time"])
X, y, time = make_windows(df, WINDOW, HORIZON)

year = time.dt.year
is_train = year <= TRAIN_UNTIL
is_exam = year.isin(EXAM_YEARS)
base = y[is_train].mean()

# --- Суперники: їхні частоти беремо лише з навчальних років ---

raining = (X["rain_now"] == 1).rename("raining")
letter = zambretti(X, time.dt.month).rename("letter")

constant = pd.Series(base, index=X.index)
window = rain_share([raining])
grandpa = rain_share([letter])
grandpa_window = rain_share([letter, raining])

# --- Модель ---

model = Net(inputs=X.shape[1])
model.load_state_dict(torch.load("model.pt", weights_only=True))
model.eval()
with torch.no_grad():
    features = torch.tensor(X.to_numpy(), dtype=torch.float32)
    prob = pd.Series(torch.sigmoid(model(features).squeeze(1)).numpy(), index=X.index)

everything = pd.Series(True, index=X.index)


def report(rows):
    score("завжди «дощ»", constant, everything, rows)
    score("дідусь", grandpa, grandpa > base, rows)
    score("погляд у вікно", window, raining, rows)
    score("дідусь + вікно", grandpa_window, grandpa_window > base, rows)
    score("модель", prob, prob > THRESHOLD, rows)


print(f"Іспит {EXAM_YEARS}: {is_exam.sum()} прикладів, дощ у {y[is_exam].mean():.0%}, "
      f"горизонт {HORIZON} год, поріг {THRESHOLD}\n")
report(is_exam)

print("\nЛише коли зараз сухо:")
report(is_exam & ~raining)

print("\nПохибка за роками (виграш рахуємо проти погляду у вікно):")
print("рік    дощ   вікно    дідусь+вікно  модель   виграш")
for one in sorted(year.unique()):
    rows = year == one
    w, g, m = loss(window, rows), loss(grandpa_window, rows), loss(prob, rows)
    kind = "навчання" if one <= TRAIN_UNTIL else "ІСПИТ" if one in EXAM_YEARS else "перевірка"
    print(f"{one}  {y[rows].mean():4.0%}   {w:.4f}   {g:.4f}        {m:.4f}   {(w - m) / w:5.1%}   {kind}")