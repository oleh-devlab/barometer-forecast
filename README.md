# barometer-forecast
A Neural Network for Weather Forecasting Based on Barometric Pressure

Data:
- https://mesonet.agron.iastate.edu/request/download.phtml?network=UA__ASOS
- [Deutscher Wetterdienst (DWD), CC BY 4.0.](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/10_minutes)

The model predicts whether there will be real rain (at least 0.1 mm in 10 minutes) at any point in the next 8 hours.

At first, the model only saw the last few hours of pressure, the current pressure, and the date and time. Later I added the current weather (over the last half hour).

The final model is trained on weather data from Görlitz, because its pressure readings are precise to 0.1 hPa. The difference between rounding to whole numbers and to tenths seems small enough to ignore. I haven't proven this properly: I was too lazy and just ran a couple of tests with and without rounding.

| Years     | Used for   |
|-----------|------------|
| 2013–2021 | training   |
| 2022–2023 | validation |
| 2024–2025 | final test |

(An earlier version was validated on 2021, which was not part of the
training set at the time.)

About testing, the opponent is simple: if it's raining now, it says it will rain; if it isn't, it says it won't. Before the final test, I decided that beating it by 8% (in log loss) would count as a win.

The model beat it by 10.4% in 2024 and 11.0% in 2025.

```
Error by year (we calculate the gain relative to looking out the window):
Year    Rain   Window    Zambretti+Window  Model   Gain
2010   22%   0.4219   0.4029        0.3852    8.7%   unseen
2011   18%   0.3992   0.3465        0.3364   15.7%   unseen
2012   21%   0.4538   0.4112        0.4010   11.6%   unseen
2013   21%   0.4476   0.4272        0.4019   10.2%   training
2014   19%   0.4264   0.4021        0.3826   10.3%   training
2015   19%   0.4217   0.3889        0.3766   10.7%   training
2016   22%   0.4503   0.4299        0.4108    8.8%   training
2017   23%   0.4557   0.4252        0.4188    8.1%   training
2018   15%   0.3458   0.3197        0.3108   10.1%   training
2019   19%   0.3981   0.3801        0.3679    7.6%   training
2020   19%   0.4000   0.3723        0.3597   10.1%   training
2021   21%   0.4514   0.4344        0.4133    8.5%   training
2022   19%   0.4036   0.3878        0.3772    6.5%   validation
2023   25%   0.4752   0.4235        0.4150   12.7%   validation
2024   18%   0.4139   0.3788        0.3707   10.4%   EXAM
2025   19%   0.4182   0.3864        0.3722   11.0%   EXAM
```