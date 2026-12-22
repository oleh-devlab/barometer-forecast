"""Сирий архів METAR (IEM) -> чиста таблиця з кроком 30 хвилин для навчання.

Запуск з кореня репозиторію:
    python training/prepare.py training/data/UKLL.csv training/data/UKLL_30min.csv

Стовпці результату:
    time      час, UTC, кожні 30 хвилин (де даних немає, інші стовпці порожні)
    pressure  QNH, гПа (тиск, зведений до рівня моря)
    weather   0 = ясно, 1 = хмарно, 2 = опади
"""
import re
import sys

import pandas as pd

# Прогнозна частина й примітки: це не поточна погода, відрізаємо.
TREND = re.compile(r"\s(?:TEMPO|BECMG|NOSIG|RMK)\b.*")
QNH = re.compile(r"\bQ(\d{4})\b")
# Опади над самим аеропортом. VC.. (поблизу), RE.. (щойно були) і
# DR/BL (сніг переносить вітром) сюди навмисно не потрапляють.
PRECIP = re.compile(r"(?<!\S)[+-]?(?:TS|SH|FZ)?(?:DZ|RA|SN|SG|PL|GR|GS|IC|UP)+(?!\S)")
OVERCAST = re.compile(r"(?<!\S)(?:BKN|OVC|VV)(?:\d{3}|///)")   # 5/8 неба й більше
CLEAR = re.compile(r"(?<!\S)(?:CAVOK|SKC|NSC|NCD|CLR|(?:FEW|SCT)\d{3})")

SPIKE = 4        # гПа: на стільки замір може відрізнятися від сусідів
STEP = "30min"        # крок таблиці
TOLERANCE = "10min"   # допуск: найдальше зведення, яке ще годиться для кроку


def classify(report):
    if PRECIP.search(report):
        return 2
    if OVERCAST.search(report):
        return 1
    if CLEAR.search(report):
        return 0
    return None


def main(src, dst):
    df = pd.read_csv(src, usecols=["valid", "metar"], parse_dates=["valid"])
    log = [("зведень у файлі", len(df))]

    # Інші джерела в архіві: AUTO, вітер у вузлах, тиск у дюймах.
    foreign = df.metar.str.contains(r"\bAUTO\b|KT\b", regex=True)
    df = df[~foreign].copy()
    log.append(("викинуто чужого формату", foreign.sum()))

    df["report"] = df.metar.str.replace(TREND, "", regex=True)
    df["pressure"] = df.report.str.extract(QNH, expand=False).astype(float)
    df["weather"] = df.report.map(classify)

    bad = df.pressure.isna() | ~df.pressure.between(940, 1060)
    df = df[~bad]
    log.append(("викинуто без тиску або поза межами", bad.sum()))

    # У 2010-2011 останні години перед північчю за UTC наприкінці місяця часто
    # взяті з іншого дня: тиск перескакує на 5-20 гПа і о 00:00 повертається.
    # Не завжди видно, які саме, тому викидаємо всі: це лише кілька сотень рядків.
    t = df.valid.dt
    misfiled = (t.year <= 2011) & (t.day >= 28) & (t.hour >= 21)
    df = df[~misfiled]
    log.append(("викинуто кінців місяця 2010-2011", misfiled.sum()))

    # Зведення з чужої дати стрибає від сусідів і одразу повертається.
    median = df.pressure.rolling(5, center=True, min_periods=3).median()
    spike = (df.pressure - median).abs() >= SPIKE
    df = df[~spike]
    log.append(("викинуто стрибків тиску", spike.sum()))
    log.append(("погоду не розпізнано", df.weather.isna().sum()))

    df = df.drop_duplicates("valid", keep="last").sort_values("valid")
    grid = pd.DataFrame({"time": pd.date_range(
        df.valid.min().ceil(STEP), df.valid.max().floor(STEP), freq=STEP).astype(df.valid.dtype)})
    out = pd.merge_asof(grid, df[["valid", "pressure", "weather"]],
                        left_on="time", right_on="valid",
                        direction="nearest", tolerance=pd.Timedelta(TOLERANCE))
    out = out.drop(columns="valid")
    out["pressure"] = out.pressure.astype("Int64")
    out["weather"] = out.weather.astype("Int64")
    out.to_csv(dst, index=False)

    log += [("рядків у результаті", len(out)),
            ("з них без даних", out.pressure.isna().sum())]
    for name, n in log:
        print(f"{name:38}{n:>8}")
    share = out.weather.value_counts(normalize=True).sort_index() * 100
    for k, name in enumerate(["ясно", "хмарно", "опади"]):
        print(f"{name:38}{share[k]:>7.1f}%")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])