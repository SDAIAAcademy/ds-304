---
course: "Forecasting and Time Series"
code: "DS-304"
version: "2027.6.1"
scope: "course"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-304/"
---

# Forecasting and Time Series

Forecast daily demand with a backtest behind every number, and hand the planner a fan chart they can act on

Participants forecast with the discipline of a backtest. On synthetic daily electricity demand from a fictional electricity distributor with 12 regions and 400 feeders (the case organisation), they decompose series, set a seasonal-naive benchmark floor, fit exponential smoothing and ARIMA-family models with weather and Hijri holidays, train one boosted model across many series, reconcile feeder and regional forecasts and run pretrained zero-shot forecasters as baselines. Every method is scored by rolling-origin cross-validation with point and probabilistic measures and reaches the planner as a fan chart.

- **Audience:** Practitioners. Analysts and data scientists who have completed the level 200 set or can show equivalent work: an analysis or model they built, validated and can explain.
- **Prerequisites:** DS-201 Statistical Inference by Simulation; AE-201 Machine Learning Foundations and Model Evaluation; Resamples and reshapes time-indexed data in a dataframe
- **Case study:** A fictional electricity distributor: The distributor has 12 regions and 400 feeders. Its forecast desk owes the load planners a 28-day daily forecast per region for energy purchasing, with honest intervals. Participants work on nine years of synthetic daily demand with temperature and a Hijri and Gregorian calendar: Eid dips that move through the year, a level shift, an outage, twelve new feeders and a notebook with three seeded leaks. All data is synthetic and generated with a fixed seed.

## Outcomes

- LO1 (Applied): Apply decomposition and a seasonal-naive benchmark floor scored by rolling-origin cross-validation, given regional daily demand with weekly and annual seasonality
- LO2 (Applied): Implement exponential smoothing, ARIMA-family and dynamic regression models with temperature and moving-holiday terms, given the regional series and a Hijri and Gregorian calendar
- LO3 (Applied): Measure point and quantile accuracy of a global boosted model and a pretrained zero-shot forecaster against statistical models, given 400 feeder series with eight weeks held out
- LO4 (Performance): Review a forecast evaluation for leakage across time and selection on the test window, and correct it, given a notebook with three seeded faults
- LO5 (Performance): Build a forecasting analysis for new series and defend method, horizon and uncertainty to a planner, given a supplied dataset and a planner's request

## Day 1: Look, frame and set the floor

From a planner's request to a series you have looked at and a floor every later method must beat

#### [day1#title] Look, frame and set the floor

*SDAIA Academy · Forecasting and Time Series*

Day 1: From a planner's request to a series you have looked at and a floor every later method must beat

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-304

#### [day1#four-days-one-backtest] Four days, one test that every method must pass, and a capstone

*The course at a glance*

- **Day 1 · Look first.** Frame the request, look at the data, score the simplest forecasts.
- **Day 2 · Statistical models.** Two classic families, weather and holidays, honest ranges.
- **Day 3 · Many series.** Forecasts that add up, one model for 400 series, a choice.
- **Day 4 · Review and communicate.** Scores that are too good, new series, the planner's note.

> **Day 5 · Capstone.** Three kinds of method on a new dataset, defended live.

#### [day1#backtest-before-belief] No forecast is believed until it has been tested on the past

*How this course works*

- **One test for all.** Forecast days that have already happened, using only what was known before them, and score the result: a backtest.
- **The simplest forecast first.** A method that does not beat repeating the past is not worth its upkeep.
- **Uncertainty is part of it.** A number without a checked range is not delivered.

> **AI policy.** AI off for Lab 1.4. Elsewhere an assistant may explain output, not write the backtest.

#### [day1#case-distributor] An electricity distributor and its forecast desk

*One case study all week*

A fictional electricity distributor (the case organisation): 12 regions, 400 feeders. You are its **forecast desk**.

- **Feeders.** A feeder is a line that supplies one group of customers: residential, commercial or industrial.
- **Regions.** A region is the sum of its feeders: daily demand in megawatt-hours (MWh) and temperature, 2017 to 2025.
- **Calendar.** Gregorian and Hijri: weekend, Ramadan, both Eids and national days.

#### [day1#setup-and-reference-state] Open the notebooks in Colab, or run them locally with uv

*Lab environment*

1. **Colab:** open a notebook from the course page.
2. **Locally:** the commands on the right, then `00_setup_check.ipynb`.
3. Each lab starts from **supplied results**. No lab depends on your earlier run.

```bash
# file: terminal (local option)
git clone https://github.com/SDAIAAcademy/ds-304
cd ds-304/labs
uv sync
uv run jupyter lab
```

#### [day1#agenda] Look, frame and set the floor

*Today*

- **Session 1 · What is forecast, and why**: A forecast serves a decision: fix the horizon, the level and the cost of each kind of error before any model
- **Session 2 · Seeing structure**: Look before you model: weekly, annual and Hijri patterns show at different time scales
- **Session 3 · Decomposition**: Decomposition splits a series into trend, seasons and remainder, and gives each a strength you can compare
- **Session 4 · The benchmark floor**: No method counts until it beats the best naive forecast in a rolling-origin backtest

#### [day1#course-map] The course at a glance

*Forecasting and Time Series*

### Session 1: What is forecast, and why

#### [day1#s1] What is forecast, and why

*Session 1*

- Separate a forecast from a plan and a target
- Fix horizon, granularity and level from the decision
- Turn the cost of over- and under-forecasting into a target quantile

Course map: Day 1 of 4, session 1 of 4

#### [day1#course-assumes] What this course assumes

*A short refresher*

- The 0.8 quantile, or 80th percentile, is the value that results stay under 80% of the time.
- Correlation says how closely two quantities move together, from -1 to 1.
- Variance measures how widely values spread around their mean.
- The mean absolute error is the average size of the misses, above or below.
- A model learns from training data and is scored on test data it has not seen.

More depth: DS-201 and AE-201.

#### [day1#forecast-plan-target] A forecast, a plan and a target are three different numbers

*Before any model*

- **Forecast.** What you expect to happen, with its uncertainty. Never biased on purpose.
- **Plan.** What you decide to do about it: how much energy to buy.
- **Target.** What someone wants to happen. A forecast bent towards a target makes both useless.

> **Ask first.** What will be done with the number?

#### [day1#decision-behind-request] "What will demand be?" means something different to each planner

*Three requests at the distributor*

| Who asks | The decision | If the forecast is too low | If it is too high |
| --- | --- | --- | --- |
| Energy purchasing lead | Energy to buy for each of the next 28 days | Buys the gap at about three times the price | Resells the surplus at about half price |
| Network operations engineer | The day next week a feeder can be taken out | Neighbouring feeders overload | A safe day is refused |
| Load planning manager | Transformer capacity over three years | The peak day exceeds capacity | Capital is spent early |

> **Write the decision down** before the first plot.

#### [day1#horizon-granularity-level] The decision fixes what to forecast, where and how far ahead

*The frame*

The horizon is how far ahead the furthest forecast lies. The level is where demand is added up.

| Request | Horizon | Time step | Level | What is forecast |
| --- | --- | --- | --- | --- |
| Purchasing | 28 days | day | region | the day's energy |
| Maintenance | 7 days | day | one feeder | how high it could go |
| Capacity | 3 years | year | region | the highest day of each summer |

> **What goes wrong.** The capacity request is not a 28-day model run 39 times. A yearly peak is another quantity.

#### [day1#cost-to-quantile] How much energy should the purchasing lead buy?

*Which number to hand over*

A missing MWh costs two extra prices. A surplus MWh loses half a price.

> **More than the middle.** Unequal costs move the answer towards the cheaper mistake.

```python
# file: Lab 1.1
def target_quantile(cost_under, cost_over):
    return cost_under / (cost_under + cost_over)

target_quantile(2.0, 0.5)   # 0.8
```

- **80th** percentile for purchasing: enough on four days in five
- **90th** percentile for the maintenance request

#### [day1#data-delay-steps] Meter data arrives two days late. How far ahead is day 28?

*What the desk knows, and when*

- The origin is the last day the model has seen, not the day the forecast is sent.
- So day 28 is **step 30**.

| Days ahead | Mean change in demand |
| --- | --- |
| 1 | 4.3% |
| 2 | 6.2% |
| 7 | 8.0% |
| 28 | 15.0% |
| 30 | 16.5% |

> **The delay costs most at short horizons:** tomorrow becomes step 3.

#### [day1#feeder-level-personal-data] What could a stranger learn from one home's meter?

*Responsible use*

- When the family is home. A regional total describes only a city.
- A small feeder sits between the two.
- Before a fine-grained series leaves the desk, ask the data protection officer whether the Personal Data Protection Law applies.

- **In this course.** Every series is synthetic: regions and feeders, never meters.

#### [day1#check-frame-first] What do you send back first?

*Checkpoint*

**Question:** A planner writes: "Send me next month's demand for Region R02 by Thursday." Being short costs four times what being long costs. What does the desk send back first?

- A. The most accurate model's mean forecast for each day
- B. One number for the month, the average of the last three years
- C. The frame: daily or monthly, which decision, and the 80th percentile
- D. The figure in the annual budget, so the two stay consistent

#### [day1#lab-1-1] Frame three requests

Lab 1.1 · 25 min

Turn three requests from the distributor's planners into a forecast frame each: the decision, horizon, level, error measure and target quantile.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D1_1_write_horizon_error.ipynb)

- [ ] Read the three requests and name the decision behind each (5 min)
- [ ] Set horizon, granularity and level for each (6 min)
- [ ] Turn the cost of each error into a target quantile (6 min)
- [ ] Count the days the data delay takes from the horizon (4 min)
- [ ] Write one framing line per request and swap it (4 min)
- [ ] ✱ Stretch: Frame a fourth request from your own workplace

### Session 2: Seeing structure

#### [day1#s2] Seeing structure

*Session 2*

- Plot a series at three time scales and name what each shows
- Measure the weekday profile and the Eid dip
- Explain why a Hijri holiday is not a seasonal pattern

Course map: Day 1 of 4, session 2 of 4

#### [day1#nine-years-trend-and-summer] Nine years of demand in Region R01

*The longest time scale*

Figure: Weekly mean of daily demand in MWh (synthetic).

> **It shows** growth, 2.7% a year, and a peak every summer.

> **It hides** the week, the holidays and single odd days.

#### [day1#summer-is-temperature] How much higher is July than January?

*One year*

**2.3×** July 2025 demand against January 2025

> **Cooling degrees.** Degrees above 22 °C, where cooling starts: `max(0, temp - 22)`.

**0.97** correlation of daily demand with cooling degrees

> **So** the annual shape is the temperature, not the calendar.

#### [day1#friday-is-the-low-day] Four weeks of the same series

*Zoom in*

Figure: Region R01, four weeks in autumn 2025. The dashed lines are Fridays.

- **0.94** Friday, against the mean day
- **0.98** Saturday

> A pattern that repeats with a fixed period is a season: 7 days here, a year for the summer.

#### [day1#hijri-holidays-move] When did Eid al-Fitr start in 2025?

*The holiday calendar*

| Year | First day of Eid al-Fitr |
| --- | --- |
| 2021 | 13 May |
| 2022 | 2 May |
| 2023 | 21 April |
| 2024 | 10 April |
| 2025 | 30 March |

- 10 to 12 days earlier every year: the Hijri year is about 11 days shorter.
- Ramadan and both Eids drift through the year.
- A 365-day season looks for last year's Eid on the wrong days.

#### [day1#eid-dip-measured] Demand drops at Eid. How would you measure by how much?

*Measure it*

Figure: Region R01, February to July 2025. Light: Ramadan. Dark: the two Eids.

- **Compare with both sides.** The first day of Eid against the same weekday a week before and after.
- **Why both.** Spring demand climbs every week: "before" alone hides part of the dip.

**8% to 28%**: the dip at nine Eid al-Fitr holidays.

#### [day1#drop-weather-does-not-explain] How would you find one odd day in nine years?

*Single days*

- A cool week can cut demand by a quarter. A drop alone proves nothing.
- Keep the days with no event that were **not cooler** than their neighbours.
- Two neighbouring days stand out. The next largest drop is 16%.

**-30.5%** 14 March 2023, no holiday, no cold spell

> **Do not delete it yet.** Ask operations what happened that day.

#### [day1#check-wrong-eid-days] Why does last year's pattern miss Eid?

*Checkpoint*

**Question:** A model with a 365-day season forecasts spring 2026. It is far too high on a few days in March and too low on a few in early April. What is the likely cause?

- A. Eid al-Fitr moved about 11 days earlier than in 2025
- B. Spring weather is more variable than summer weather
- C. The weekend is Friday and Saturday, not Saturday and Sunday
- D. Demand grew faster in 2026 than the model assumed

#### [day1#lab-1-2] Three time scales

Lab 1.2 · 25 min

Plot Region R01's demand over nine years, one year and four weeks, shade Ramadan and Eid, and measure the weekday profile and the Eid dip of every year.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D1_2_plot_one_region.ipynb)

- [ ] Plot nine years and name the trend and the annual shape (5 min)
- [ ] Plot one year against temperature (5 min)
- [ ] Plot four weeks and compute the weekday profile (6 min)
- [ ] Shade Ramadan and Eid and measure the Eid dip per year (6 min)
- [ ] Find the dip that is not a holiday (3 min)
- [ ] ✱ Stretch: Repeat for Region R03, a cool mountain region, and compare

### Session 3: Decomposition

#### [day1#s3] Decomposition

*Session 3*

- Decompose a series with weekly and annual seasons
- Compute the strength of trend and of seasonality
- Read the remainder for holidays, outages and breaks

Course map: Day 1 of 4, session 3 of 4

#### [day1#series-as-parts] Split the series into parts that add up

*Taking a series apart*

1. **Trend** the slow level: growth
2. **Weekly season** Friday and Saturday
3. **Annual season** the summer
4. **Remainder** everything else

This split is a decomposition.

> **On the log scale.** Summer swings grow with the level, so the parts multiply. The logarithm turns the product into this sum.

#### [day1#stl-with-two-periods] One call splits off both seasons

*The tool*

```python
# file: Lab 1.3
from statsmodels.tsa.seasonal import MSTL

res = MSTL(np.log(y), periods=(7, 365),
           stl_kwargs={"robust": True}).fit()

res.trend
res.seasonal["seasonal_7"]
res.seasonal["seasonal_365"]
res.resid
```

- Each season is smoothed over its own cycles and may change slowly.
- **Robust** fitting gives an odd day little weight: an outage stays in the remainder.
- The four parts add up to the log of demand.

#### [day1#strength-of-a-component] Which part of Region R01's demand matters most?

*A number per part*

```python
# file: Lab 1.3
def strength(component, remainder):
    ratio = remainder.var() / (
        component + remainder).var()
    return max(0.0, 1 - ratio)
```

| Region R01, 2017 to 2025 | Strength |
| --- | --- |
| Trend | 0.50 |
| Weekly season | 0.16 |
| Annual season | 0.96 |

> **Strength** compares a part with the remainder. Near 1 it dominates; near 0 it is lost.

#### [day1#twelve-regions-differ] Four of the 12 regions, side by side

*Strength by region*

| Region, 2021 to 2025 | Trend | Annual | Weekly | What it says |
| --- | --- | --- | --- | --- |
| Region R01 | 0.19 | 0.96 | 0.17 | hot, residential: the summer rules |
| Region R02 | 0.27 | 0.85 | 0.51 | coastal, more commerce: the week counts |
| Region R03 | 0.40 | 0.71 | 0.34 | cool mountain: a weaker summer |
| Region R11 | 0.89 | 0.83 | 0.56 | industrial port: a trend that is too strong |

One model setting will not suit all. Trend strength also depends on the years used.

#### [day1#what-the-remainder-holds] The remainder is the to-do list of the next model

*Read what is left*

- **-13%** mean remainder on the 54 main Eid days
- **2 of 12** largest remainders are Eid days; most are weather
- **-0.35** log remainder on 14 March 2023, the outage

> **The list.** The next model needs the temperature and the moving calendar as inputs. Such an input is a regressor.

#### [day1#a-step-is-not-a-trend] Region R11 grew 52% in two years. What happened?

*Back to Region R11*

- On 1 July 2022 six industrial feeders joined: a step, not a trend. A lasting jump like this is a structural break.
- A decomposition smooths the step into a steep trend.
- A model trained across it reads fast growth, or averages two levels.

- **Options.** Train after the break, add a step regressor, or forecast the new feeders apart.
- **How you find out.** The yearly means, then a question to network operations.

#### [day1#check-remainder-reading] What does this remainder tell you?

*Checkpoint*

**Question:** You decompose a region's log demand with weekly and annual periods. The remainder is near zero, except about -0.12 on the ten days around the two Eids, every year. What do you conclude?

- A. The annual season needs a longer smoothing window
- B. The fit should be made robust so these days are ignored
- C. The series should be decomposed without the logarithm
- D. The effect is real and regular, and needs a regressor of its own

#### [day1#lab-1-3] Decompose and measure strength

Lab 1.3 · 25 min

Decompose regional demand into trend, weekly season, annual season and remainder, compute the strength of each for the 12 regions and read what the remainder holds.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D1_3_decompose_regional_demand.ipynb)

- [ ] Decompose log demand with weekly and annual periods (6 min)
- [ ] Compute the strength of trend and of each season (6 min)
- [ ] Rank the 12 regions by seasonal strength (5 min)
- [ ] Read the largest remainder days and name them (5 min)
- [ ] Find the region whose trend breaks (3 min)
- [ ] ✱ Stretch: Decompose one feeder and compare its strengths with its region

### Session 4: The benchmark floor

#### [day1#s4] The benchmark floor

*Session 4*

- Write naive and seasonal-naive forecasts
- Run a rolling-origin backtest over 28-day horizons
- Report scaled errors by horizon, name the floor and read any MAPE against the floor's

Course map: Day 1 of 4, session 4 of 4

#### [day1#a-floor-before-any-model] Before any model, find out how good "no model" is

*A first yardstick*

- **It costs nothing.** No fitting, no tuning, no upkeep.
- **It is often good.** Repeating the right past period is hard to beat.
- **It sets the price.** The best such forecast is the benchmark floor. Every later method reports its distance to it.

#### [day1#naive-and-seasonal-naive] Naive repeats the last day; seasonal naive repeats the last cycle

*Three ways to repeat the past*

```python
# file: Lab 1.4
def naive(train, h):
    return np.repeat(train.iloc[-1], h)

def seasonal_naive(train, h, m):
    last = train.to_numpy()[-m:]
    return np.resize(last, h)
```

| Method, cycle of m days | Next Friday equals |
| --- | --- |
| Naive | the last day seen |
| Seasonal naive, m = 7 | last Friday |
| Seasonal naive, m = 364 | the Friday 52 weeks ago |

> **364, not 365.** Whole weeks keep a Friday on a Friday.

#### [day1#rolling-origins] How do we test a 28-day forecast on the past?

*The instrument*

Figure: One test, from 18 June 2025. Solid: what happened. Dashed coral: last week repeated. Teal: the same weekdays a year earlier.

- Nothing after the origin reaches the forecast.
- 13 origins, 28 days apart, test the last 364 days of 2025: a rolling-origin backtest.
- One origin and its 28 days are one fold.
- Each fold trains on the 1,096 days before its origin.

#### [day1#scaled-error] How can a region and a feeder share one table?

*The measure*

- Take the mean absolute error on the test days.
- Divide it by the error of "last week" **inside the training data**. The result is the scaled error (MASE).

```python
# file: Lab 1.4
def scaled_error(actual, forecast, train, m=7):
    v = train.to_numpy()
    scale = np.mean(np.abs(v[m:] - v[:-m]))
    err = np.mean(np.abs(actual - forecast))
    return err / scale
```

> **No unit.** Below 1 beats that yardstick. Above 1 at 28 days is normal: the yardstick looks one week ahead.

#### [day1#the-floor-table] Which of the three is the floor?

*Region R01, 13 origins, 364 test days*

| Method | Scaled error | Week 1 | Week 2 | Week 3 | Week 4 |
| --- | --- | --- | --- | --- | --- |
| Naive (last day) | 1.64 | 1.09 | 1.87 | 1.55 | 2.07 |
| Last week (m = 7) | 1.62 | 1.18 | 1.77 | 1.46 | 2.05 |
| Same weekday last year (m = 364) | **1.06** | 0.92 | 0.96 | 1.08 | 1.28 |

> **Report by horizon.** "Last week" is close in week 1, furthest behind in week 2 and still far behind in week 4.

#### [day1#mape-against-the-floor] A vendor reports an error of 9%. Is that good?

*Percentage errors*

- The MAPE (mean absolute percentage error) divides each day's error by that day's actual value.
- It means something only next to the floor's: 9% here is worse than repeating last year.
- A model at 6.3% removes 1 - 6.3 / 7.9 = 20% of the floor's error.

| Region R01, 13 origins | MAPE |
| --- | --- |
| Naive (last day) | 12.4% |
| Last week (m = 7) | 11.9% |
| Same weekday last year (m = 364) | **7.9%** |

> **Near zero it explodes.** Actual 2 MWh, forecast 5 MWh: one day's error is 150%.

#### [day1#where-the-floor-fails] On which days does this floor fail?

*Know your floor*

- **2.17** scaled error of the floor on the 11 Eid days of 2025
- **1.03** on the other 353 days

- Last year's Eid was about 11 days later: the dip lands on the wrong days.
- Eleven days barely move the year's score, but the purchasing lead remembers them.

#### [day1#check-which-floor] Which backtest is a fair floor?

*Checkpoint*

**Question:** A colleague reports a floor for a 28-day daily forecast: seasonal naive with m = 7, tested on 28 days after one January origin, scaled error 0.28. What is the main weakness?

- A. The scale should come from the test days, not the training days
- B. One origin in a calm month says little about the other eleven
- C. A seasonal naive forecast is too simple to count as a floor
- D. The horizon should be shortened to 7 days to match m = 7

#### [day1#lab-1-4] The benchmark floor (AI-off)

Lab 1.4 · 25 min

Write the rolling origins, the naive forecasts and the scaled error yourself, without AI, and backtest three naive methods over 13 origins of 28 days to set the floor.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D1_4_backtest_naive_seasonal.ipynb)

- [ ] Write the rolling origins (5 min)
- [ ] Write the naive and seasonal-naive forecasts (5 min)
- [ ] Write the scaled error (5 min)
- [ ] Backtest three naive methods over 13 origins (6 min)
- [ ] Read the error by horizon week and name the floor (4 min)
- [ ] ✱ Stretch: Score the Eid days separately from the other days

#### [day1#wrap-up] Three things to keep

*Day 1 · wrap-up*

- **The frame comes first.** 28 days, daily, by region, at the 80th percentile.
- **Look, then decompose.** Summer is temperature, Friday is the low day, Eid moves.
- **The floor is 1.06.** "The same weekday last year", over 13 origins; MAPE 7.9%. It fails on Eid days.

#### [day1#next] Day 2: Statistical forecasters

*Next*

Two families of fitted models against the floor, then weather and the Hijri calendar, then ranges that keep their promise.

## Day 2: Statistical forecasters

Exponential smoothing, ARIMA and regression with weather and Hijri holidays, each scored against the floor

#### [day2#title] Statistical forecasters

*SDAIA Academy · Forecasting and Time Series*

Day 2: Exponential smoothing, ARIMA and regression with weather and Hijri holidays, each scored against the floor

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-304

#### [day2#agenda] Statistical forecasters

*Today*

- **Session 1 · Exponential smoothing**: Exponential smoothing forecasts from weighted averages that forget the past at a rate you choose
- **Session 2 · ARIMA-family models**: ARIMA models the correlation left after differencing; the residuals say whether it has finished
- **Session 3 · Weather and moving holidays**: Regression with ARIMA errors brings in what you know about the future
- **Session 4 · Intervals that hold**: An interval is a promise about frequency: measure whether 80% intervals hold 80% of the time

#### [day2#review-day-1] What does the scaled error compare?

*Review · Day 1*

**Question:** A method scores 1.3 on a region in the course's backtest. The floor scores 1.06. A colleague says: "Above 1, so it is worse than a naive forecast and useless." What is the right reading?

- A. Right: any score above 1 loses to the naive forecast
- B. It loses to the floor, because 1.3 is above 1.06
- C. It is wrong by 130% of demand on an average day
- D. Nothing can be said: the measure does not work at 28 days

### Session 1: Exponential smoothing

#### [day2#s1] Exponential smoothing

*Session 1*

- Compute simple exponential smoothing by hand
- Fit ETS models with a weekly season
- Combine a decomposition with ETS and score it against the floor

Course map: Day 2 of 4, session 1 of 4

#### [day2#averages-that-forget] A weighted average that forgets the past at a rate you choose

*The simplest fitted forecast*

```python
# file: Lab 2.1
def ses_level(values, alpha):
    level = values[0]
    for x in values[1:]:
        level = alpha * x + (1 - alpha) * level
    return level      # the forecast, for every h
```

- Each new value gets the weight alpha; older ones fade. This is exponential smoothing.
- **alpha near 0:** a long memory, a smooth level.
- **alpha = 1:** the level is the last value. That is the naive forecast.
- The forecast is flat: the same level for every day ahead.

#### [day2#alpha-close-to-one] Which alpha forecasts tomorrow best?

*Region R01, one day ahead*

| alpha | One-step error, MWh |
| --- | --- |
| 0.1 | 251.0 |
| 0.3 | 187.5 |
| 0.5 | 170.7 |
| 0.7 | 161.4 |
| 0.9 | 157.3 |
| 1.0 | 156.3 |

- **Why.** Demand moves in weather spells: yesterday beats any average of the past.
- **What it means.** The model is close to "tomorrow equals today".

#### [day2#error-trend-season] Add a trend and a season, each with its own weight

*More than a level*

- **Error.** Additive or multiplicative: misses of a fixed size, or in proportion to the level.
- **Trend.** None, additive, or damped: a slope that fades with the horizon.
- **Season.** None, additive or multiplicative, with one period: here 7 days.

> **The name.** Error, trend, season: the ETS family of smoothing models.

```python
# file: Lab 2.1
from statsforecast.models import AutoETS
U.sf(AutoETS(season_length=7, model="ANA"), train, h)   # additive error, no trend, additive season
```

#### [day2#weekly-ets-loses] Does ETS with a weekly season beat the floor?

*Region R01, 13 origins*

- **1.06** the floor: the same weekday last year
- **1.59** ETS with a weekly season
- **-0.50** skill: 1 minus the method's error over the floor's. Above 0 beats the floor

> **Why.** A flat level with a weekday pattern has no summer.

#### [day2#decompose-then-smooth] Decompose, smooth what is left, put the seasons back

*Give it the summer*

1. **1 · Log** seasons become additions
2. **2 · Decompose** take out the weekly and annual seasons
3. **3 · ETS** forecast the rest: level and trend
4. **4 · Restore** add the seasons, take the exponential

```python
# file: Lab 2.1
model = MSTL(season_length=[7, 365], trend_forecaster=AutoETS(model="ZZN"))
np.exp(U.sf(model, np.log(train), h))
```

#### [day2#ets-against-the-floor] Does the annual season bring ETS under the floor?

*Region R01, 13 origins*

| Method | Scaled error | Week 1 | Week 2 | Week 3 | Week 4 | Skill |
| --- | --- | --- | --- | --- | --- | --- |
| Floor | 1.06 | 0.92 | 0.96 | 1.08 | 1.28 | 0 |
| ETS, weekly season | 1.59 | 1.02 | 1.80 | 1.48 | 2.04 | -0.50 |
| Decompose, then ETS | 0.98 | 0.97 | 0.97 | 0.85 | 1.15 | 0.07 |

> **Read the first week.** There the floor still wins, 0.92 to 0.97. The gain comes in weeks 3 and 4.

#### [day2#check-ets-season] Which change helps this model most?

*Checkpoint*

**Question:** An ETS model with a weekly season forecasts a hot region 28 days ahead. Alpha is 0.99; it scores 1.6 against a floor of 1.1. Which change most likely brings it under the floor?

- A. Set alpha to 0.3 by hand for a smoother level
- B. Add a damped trend to the weekly model
- C. Train on nine years, not three
- D. Remove the annual season by decomposition before smoothing

#### [day2#lab-2-1] Exponential smoothing against the floor

Lab 2.1 · 25 min

Write simple exponential smoothing, fit ETS with a weekly season, add the annual season through a decomposition and score all of them against the floor.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D2_1_fit_exponential_smoothing.ipynb)

- [ ] Write simple exponential smoothing by hand (6 min)
- [ ] Fit ETS with a weekly season and score it (6 min)
- [ ] Add the annual season: decompose, then smooth (6 min)
- [ ] Compare with the floor by horizon week (4 min)
- [ ] Read the smoothing weights (3 min)
- [ ] ✱ Stretch: Compare a damped trend with an undamped one at 28 days

### Session 2: ARIMA-family models

#### [day2#s2] ARIMA-family models

*Session 2*

- Difference a series and read its autocorrelation
- Fit a seasonal ARIMA model
- Check residuals with a portmanteau test before trusting intervals

Course map: Day 2 of 4, session 2 of 4

#### [day2#arima-three-parts] Model the changes, then the memory that is left

*A second family*

- **I · integrated.** Subtract the same weekday of last week: the level stops wandering. This is differencing.
- **AR · autoregressive.** Today depends on the last few days, each with its own weight.
- **MA · moving average.** Today depends on the last few forecast errors.

> **Together: ARIMA**(p, d, q)(P, D, Q) with period m: day-to-day memory, then week-to-week.

#### [day2#autocorrelation-before-after] How long does demand remember?

*How far back does today depend?*

Autocorrelation at lag k is the correlation of the series with itself k days earlier.

| Lag in days | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Demand | 0.98 | 0.97 | 0.96 | 0.95 | 0.94 | 0.94 | 0.94 |
| After a seasonal difference | 0.83 | 0.59 | 0.40 | 0.24 | 0.08 | -0.09 | -0.21 |

> **Before.** Near 1 at every lag: the level wanders. Nothing to model yet.

> **After.** Memory dies out in five days, with a dip at lag 7: a short AR part and a seasonal MA term.

#### [day2#weekly-arima-loses-too] A second family on the same test: what will it score?

*Region R01, 13 origins*

```python
# file: Lab 2.2
from statsforecast.models import ARIMA

def weekly_arima():
    return ARIMA(order=(1, 0, 1),
                 seasonal_order=(0, 1, 1),
                 season_length=7)

U.sf(weekly_arima(), train, h)
```

Weekly ETS 1.59. The floor 1.06.

**1.62** scaled error of the weekly ARIMA

> **Two families, one miss.** Neither can see the summer through a period of 7.

#### [day2#residuals-must-be-noise] When has a model finished its work?

*Check the model, not only the score*

> **Recap.** A residual is the actual value minus the model's value, here one day ahead inside the training data.

- A finished model leaves noise: one day's residual says nothing about the next.
- Residual autocorrelation means the residuals still follow one another, a day or a week apart: a pattern is left.
- It costs twice: the forecast misses that pattern, and the model understates its uncertainty.
- Look at lag 1 (yesterday) and lag 7 (last week). Many small positive values point to a slow drift.

#### [day2#ljung-box-test] Is the weekly ARIMA finished?

*Fourteen lags at once*

> **Recap.** A p-value is the chance of a result at least this large if only noise were present.

The Ljung-Box test asks whether the first 14 residual autocorrelations, taken together, are larger than noise gives.

```python
# file: Lab 2.2
acorr_ljungbox(residuals, lags=[14],
               model_df=3)["lb_pvalue"]
```

**0.0001** p-value of the weekly ARIMA: not noise

> **Small is bad news here.** A pattern is left: name it and give the model a term for it.

#### [day2#annual-fourier-terms] Two pairs of annual waves give ARIMA the summer

*A term for the summer*

```python
# file: Lab 2.2
def fourier(dates, K=2):
    t = days_since_2017(dates)
    return DataFrame({
        f"{f}{k}": getattr(np, f)(
            2 * np.pi * k * t / 365.25)
        for k in (1, 2)
        for f in ("sin", "cos")})

U.sf(weekly_arima(), train, h,
     fourier(train.index), fourier(future))
```

Fourier terms are sine and cosine columns of the date. They repeat every year, so every future day is known.

- **0.83** scaled error: 22% under the floor
- **0.62** Ljung-Box p-value: the residuals pass

#### [day2#arima-record] Score and residual test, side by side, against the floor

*What to write down*

| Model | Scaled error | Week 1 | Week 4 | Ljung-Box p |
| --- | --- | --- | --- | --- |
| Floor | 1.06 | 0.92 | 1.28 |  |
| ARIMA, weekly | 1.62 | 1.06 | 2.10 | 0.0001 |
| ARIMA, weekly + annual Fourier | 0.83 | 0.71 | 0.87 | 0.62 |

> **Automatic search for the orders.** 0.82 against 0.85 on two folds, for 53 seconds. Know what it buys before running it 400 times.

#### [day2#check-residual-test] What does this diagnostic tell you?

*Checkpoint*

**Question:** A seasonal ARIMA fits three years of daily demand. Its residuals' Ljung-Box p-value is 0.0003; its backtest score is close to the floor. What do you do next?

- A. Look for the pattern left in the residuals and give the model a term for it
- B. Report the model: a p-value this small shows the fit is significant
- C. Rerun the test with more lags until it passes
- D. Drop ARIMA and move to another model family

#### [day2#lab-2-2] A seasonal ARIMA with checked residuals

Lab 2.2 · 25 min

Difference the series, fit a seasonal ARIMA model, test its residuals, add annual Fourier terms and score each step against the floor.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D2_2_fit_seasonal_arima.ipynb)

- [ ] Difference the series and read the autocorrelation (5 min)
- [ ] Fit a seasonal ARIMA and score it (6 min)
- [ ] Test the residuals for leftover correlation (5 min)
- [ ] Add annual Fourier terms and score again (6 min)
- [ ] Record both scores against the floor (3 min)
- [ ] ✱ Stretch: Let an automatic search choose the orders and compare time and score

### Session 3: Weather and moving holidays

#### [day2#s3] Weather and moving holidays

*Session 3*

- Build cooling-degree and Hijri holiday regressors
- Fit a regression with ARIMA errors
- Separate what is known at the origin from what is measured later

Course map: Day 2 of 4, session 3 of 4

#### [day2#regression-with-arima-errors] Explain what you can, then model what is left

*Add what you know*

> **Recap.** A regression predicts a value from inputs. Each input's coefficient is its effect per unit.

1. **Demand** MWh per day
2. **Coefficients × regressors** temperature, Ramadan, Eid, national days
3. **An ARIMA series** the week, the memory, the noise

> **Fitted together:** a dynamic regression, or regression with ARIMA errors.

> **The condition.** Every regressor needs a value for each future day.

#### [day2#cooling-degrees-and-calendar] Five columns carry the weather and the calendar

*What the model is given*

| Date | Cooling degrees | Heating degrees | Ramadan | Eid | National |
| --- | --- | --- | --- | --- | --- |
| 28 March 2025 | 2.1 | 0 | 1 | 0 | 0 |
| 29 March 2025 | 0 | 0 | 1 | 0.4 | 0 |
| 30 March 2025, first day of Eid | 0 | 0 | 0 | 1.0 | 0 |
| 31 March 2025 | 0.9 | 0 | 0 | 0.9 | 0 |
| 1 April 2025 | 1.1 | 0 | 0 | 0.7 | 0 |

Heating degrees mirror cooling degrees on cold days: `max(0, 16 - temp)`.

The Eid column is a weight: 1 on the first day, lower on the eve and the days after.

#### [day2#known-at-the-origin] Which of the five columns can you fill in for next month?

*Thursday, next 28 days*

- **Known at the origin.** On the day the model stops seeing data you already have it: Ramadan, both Eids, national days. Use the true values.
- **Not known at the origin.** Any measured quantity: temperature, prices, another region's demand. Only its forecast may be used.

> **In the labs.** Future temperature = the normal for the date plus how far the origin day was from normal, fading each day.

#### [day2#gain-on-eid-days] What is the holiday calendar worth?

*13 origins, 11 Eid days*

| Model | All days | Eid days | Other days |
| --- | --- | --- | --- |
| Floor | 1.06 | 2.17 | 1.03 |
| Regression, weather only | 0.90 | 1.34 | 0.89 |
| Regression, weather + calendar | 0.77 | 0.80 | 0.77 |

> **Score the days that matter apart.** On Eid days alone the error falls by 40%.

#### [day2#the-eid-fold] Only the model that was given the calendar follows the dip

*The fold that holds Eid al-Fitr 2025*

Figure: Region R01, origin 26 March 2025. Navy: demand. Shaded: Eid al-Fitr. Grey dashes: the floor. Coral dots: weather only. Teal: weather and calendar.

#### [day2#honest-against-oracle] What if the model were handed the measured temperature?

*The same model, two temperatures*

| Future temperature | Scaled error | Week 1 | Week 4 |
| --- | --- | --- | --- |
| Known at the origin | 0.77 | 0.62 | 0.81 |
| Measured later | 0.55 | 0.39 | 0.66 |

- **0.55 is not a score.** No forecaster has next week's measured temperature. Report 0.77.
- **The gap is useful.** It is what a perfect weather forecast would be worth to the desk.

#### [day2#coefficients-in-mwh] The coefficients are sentences a planner can check

*Read the model aloud*

- **+147** MWh per cooling degree: 4.2% of a mean day
- **-599** MWh on the first day of Eid: 17% of a mean day
- **-296** MWh on a national day

> **Two Eid regressors instead of one** make the Eid days worse: 1.00 against 0.80.

#### [day2#check-future-regressor] Which regressor may use its true future values?

*Checkpoint*

**Question:** A regression with ARIMA errors forecasts a region 28 days ahead. In the backtest, which regressor may be filled with its true values for the 28 test days?

- A. The measured daily temperature
- B. The demand of the neighbouring region
- C. The first day of Eid al-Adha in the official calendar
- D. The spot price of energy on each day

#### [day2#lab-2-3] Weather and Hijri regressors

Lab 2.3 · 25 min

Add temperature and Ramadan, Eid and national-day regressors to the ARIMA model, measure the gain on Eid days, and compare an honest temperature with the one measured later.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D2_3_add_temperature_hijri.ipynb)

- [ ] Build cooling degrees and holiday regressors (5 min)
- [ ] Fit the regression with weather only (5 min)
- [ ] Add Ramadan, Eid and national days; measure the gain on Eid days (6 min)
- [ ] Compare the honest temperature with the one measured later (6 min)
- [ ] Read the coefficients in MWh (3 min)
- [ ] ✱ Stretch: Give Eid al-Fitr and Eid al-Adha separate regressors

### Session 4: Intervals that hold

#### [day2#s4] Intervals that hold

*Session 4*

- Measure the coverage of 80% and 95% intervals in a backtest
- Score quantiles with pinball loss
- Rebuild intervals from backtest errors when the model's are too narrow

Course map: Day 2 of 4, session 4 of 4

#### [day2#interval-is-a-promise] A range is a promise about frequency, and it can be checked

*A range, not a point*

- **Quantile.** The 0.9 quantile is a value demand stays under on 9 days in 10.
- **Prediction interval.** A range for a future value. The 80% interval runs from the 0.1 to the 0.9 quantile.
- **Coverage.** The share of actual values inside. For an 80% interval, near 80%.

> **What goes wrong.** The library prints the interval, and nobody checks it.

#### [day2#coverage-of-three-models] Which model keeps its promise?

*Region R01, 364 test days*

| Model | Scaled error | 80% interval covers | 95% interval covers |
| --- | --- | --- | --- |
| Decompose, then ETS | 0.98 | 83.5% | 93.1% |
| ARIMA + annual Fourier | 0.83 | 78.8% | 93.1% |
| Regression: weather + calendar | 0.77 | 63.5% | 76.9% |

> **Read the last row.** The most accurate model keeps its promise least: its "95%" interval is missed on almost one day in four.

#### [day2#narrow-band-wide-band] One forecast, one summer month, two 80% intervals

*The regression, origin 16 July 2025*

Figure: The model's own interval. Demand (navy) is inside on 16 of 28 days.

Figure: Rebuilt from the errors of earlier folds. Inside on 21 of 28 days.

> **What the thin band leaves out.** The model treated the future temperature as if it were certain.

#### [day2#pinball-loss] How do you score a 0.9 quantile?

*One number for a quantile*

```python
# file: Lab 2.4
def pinball(y, q, tau):
    return np.mean(np.where(
        y >= q,
        tau * (y - q),          # too low
        (1 - tau) * (q - y)))   # too high

pinball([10], [8], 0.9)    # 1.8
pinball([10], [12], 0.9)   # 0.2
```

- Pinball loss charges a quantile unequally for its two kinds of miss.
- A 0.9 quantile pays nine times as much for being too low as for being too high: the planner's cost ratio.
- Lower is better. At 0.5 it is half the absolute error.
- Averaged over quantiles, it scores the whole range.

#### [day2#pinball-changes-the-ranking] Does the best point forecast also have the best quantiles?

*Scaled pinball loss, lower is better*

| Model | q 0.025 | q 0.1 | q 0.5 | q 0.9 | q 0.975 | Mean |
| --- | --- | --- | --- | --- | --- | --- |
| Decompose, then ETS | 0.102 | 0.269 | 0.492 | 0.255 | 0.097 | 0.243 |
| ARIMA + annual Fourier | 0.065 | 0.209 | 0.413 | 0.193 | 0.069 | 0.190 |
| Regression: weather + calendar | 0.134 | 0.246 | 0.383 | 0.197 | 0.083 | 0.209 |

> **Read by column.** The regression wins in the middle and loses at both ends.

#### [day2#intervals-from-backtest-errors] Rebuild the interval from the errors the backtest already made

*Keep the model, replace its range*

1. Collect the scaled errors of all **earlier** folds, by week of the horizon.
2. Take their quantiles: 0.025, 0.1, 0.5, 0.9, 0.975.
3. New quantile = point forecast + error quantile × scale.
4. Use at least a year of folds: summer errors are larger than winter errors.

| Regression, 13 folds of 2025 | Own | Rebuilt |
| --- | --- | --- |
| 80% interval covers | 63.5% | 78.3% |
| 95% interval covers | 76.9% | 94.5% |
| Scaled pinball loss | 0.208 | 0.192 |
| Mean width of the 80% interval | 436 MWh | 677 MWh |

#### [day2#report-coverage-as-measured] Report the coverage you measured, not the one on the label

*What the planner is told*

| Rebuilt 80% interval | Covers |
| --- | --- |
| Horizon week 1 | 72.5% |
| Horizon week 2 | 69.2% |
| Horizon week 3 | 82.4% |
| Horizon week 4 | 89.0% |

- Overall 78.3%, close to the promise. By week it still moves.
- 364 days can show and repair a broken interval, not tune it to a decimal.
- The purchasing quantile, 0.8: demand stayed under it on 81.0% of days.

#### [day2#check-coverage-reading] Which forecast would you hand to the planner?

*Checkpoint*

**Question:** Model P: scaled error 0.75, its 80% interval covers 62% of days. Model Q: scaled error 0.80, its 80% interval covers 79%. The planner buys on the 0.8 quantile. What do you deliver?

- A. Model P as it is: it has the lower error
- B. Model Q, or model P with intervals rebuilt from its backtest errors
- C. Model P with every interval doubled in width
- D. Neither: average the two scaled errors and report 0.775

#### [day2#lab-2-4] Interval coverage in the backtest

Lab 2.4 · 25 min

Measure the 80% and 95% coverage of three supplied backtests by horizon week, score their quantiles with pinball loss and rebuild the intervals from the errors of earlier folds.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D2_4_measure_80_95.ipynb)

- [ ] Compute 80% and 95% coverage for three models (5 min)
- [ ] Break coverage down by horizon week (4 min)
- [ ] Score each quantile with pinball loss (5 min)
- [ ] Rebuild the intervals from the errors of earlier folds (8 min)
- [ ] Report coverage before and after (3 min)
- [ ] ✱ Stretch: Check the single quantile the purchasing lead needs

#### [day2#wrap-up] Three things to keep

*Day 2 · wrap-up*

- **What a model can see.** Weekly ETS and ARIMA score about 1.6; with the annual season, 0.98 and 0.83. Input beat family.
- **Known at the origin.** The Hijri calendar is; the temperature is not. The calendar took Eid days from 1.34 to 0.80.
- **Intervals are measured.** The best model's 80% interval covered 63.5%. Rebuilt from backtest errors: 78.3%.

#### [day2#next] Day 3: From one region to 400 feeders

*Next*

Forecasts that add up, one model across all series, a model that arrives already trained, and a choice among them. Lab 3.3 runs best in Colab.

## Day 3: Many series and pretrained models

Four hundred feeders: forecasts that add up, one model for all series, and a pretrained model as a baseline

#### [day3#title] Many series and pretrained models

*SDAIA Academy · Forecasting and Time Series*

Day 3: Four hundred feeders: forecasts that add up, one model for all series, and a pretrained model as a baseline

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-304

#### [day3#agenda] Many series and pretrained models

*Today*

- **Session 1 · Many series and hierarchies**: Forecasts made level by level do not add up; reconciliation makes them coherent
- **Session 2 · Global boosted forecasters**: One boosted model trained across all feeders learns shared patterns from features known at the origin
- **Session 3 · Pretrained zero-shot forecasters**: A pretrained forecaster needs no training on your data: measure it like any other baseline, and read its licence
- **Session 4 · Choosing among families**: Accuracy is one column: choose a method family on accuracy, cost, licence and upkeep together

#### [day3#review-day-2] Which regressor may use its future values?

*Review · Day 2*

**Question:** A regression forecasts daily demand 28 days ahead. Its backtest scores 0.55 with four regressors. Which one makes that score dishonest?

- A. A column that is 1 on the days of Eid al-Fitr
- B. The day of the week of the target day
- C. The temperature measured on the target day
- D. Mean demand of the 28 days before the origin

### Session 1: Many series and hierarchies

#### [day3#s1] Many series and hierarchies

*Session 1*

- Forecast every series of a two-level hierarchy
- Reconcile bottom-up, top-down and by least squares
- Compare errors at the feeder and the regional level

Course map: Day 3 of 4, session 1 of 4

#### [day3#from-one-to-many] Four hundred feeders, and every one of them adds up to a region

*The case grows*

Series that add up level by level, here feeders to regions, form a hierarchy.

- **400** feeders in 12 regions, daily since 2017
- **388** established: three years of history or more
- **12** new since September 2025: Day 4

> **Today's frame.** Eight weeks held out in two folds of 28 days. Every method gets the same feeders and days.

#### [day3#two-readers-two-levels] Purchasing reads the region; operations read the feeders

*Why two levels*

- **Energy purchasing lead.** Buys energy by region: the regional total and its upper quantile.
- **Network operations engineer.** Plans maintenance by feeder: each feeder's next four weeks.

> **The problem.** Forecasts that add up across levels are coherent. If they do not, two departments plan on two futures.

#### [day3#base-forecasts-disagree] Forecast each level with its own best model, then compare the totals

*Region R05, 37 feeders*

```python
# file: Lab 3.1
# 37 feeders: ETS with a weekly season, each
feeders_fc = U.sf_many(
    AutoETS(season_length=7, model="ANA"),
    W.loc[:origin].iloc[-1096:])
# the region: the regression of Lab 2.3
region_fc = U.dynreg(rid, region_train, 28, origin)
```

Base forecasts: each level by its own model, with nothing shared.

- **3.0%** mean gap between the regional forecast and the sum of feeders, first fold
- **2.4%** second fold

#### [day3#bottom-up-top-down] Two simple ways to make them add up

*When the totals differ*

Adjusting base forecasts until they are coherent is reconciliation.

- **Bottom-up.** Keep the feeder forecasts. The region is their sum. **Throws away** the regional model, with its temperature and calendar.
- **Top-down.** Keep the regional forecast. Split it by each feeder's forecast share, day by day. **Throws away** each feeder model's level.

```python
# file: Lab 3.1
share = feeders_fc.div(feeders_fc.sum(axis=1), axis=0)
top_down = share.mul(region_fc, axis=0)
```

#### [day3#least-squares-reconciliation] Move every forecast as little as possible

*A third way*

- Least-squares reconciliation finds the coherent forecasts closest to the base forecasts, in squared distance.
- For one region with n feeders, every feeder takes an equal part of the gap.
- With 37 feeders the total lands almost on the regional forecast.

```python
# file: Lab 3.1
n = feeders_fc.shape[1]
gap = region_fc - feeders_fc.sum(axis=1)
least_sq = feeders_fc.add(gap / (n + 1), axis=0)
```

> **The weakness.** Feeders of 30 MWh and 175 MWh get the same correction.

#### [day3#errors-at-both-levels] Adding up is required. What does it do to the errors?

*Region R05, two folds*

| Forecasts | Scaled error, feeders | Scaled error, region | Coherent |
| --- | --- | --- | --- |
| Base: each level by its own model | 0.722 | 0.463 | no |
| Bottom-up | 0.722 | 0.634 | yes |
| Top-down | 0.650 | 0.463 | yes |
| Least squares | 0.651 | 0.465 | yes |

> **Why.** The regional model knows the weather and the calendar; reconciliation passes that down to the feeders.

#### [day3#reconciliation-twelve-regions] Does top-down help the feeders of every region?

*The same comparison, everywhere*

| Region | Feeders, bottom-up | Feeders, top-down |
| --- | --- | --- |
| Region R01 | 1.216 | 0.692 |
| Region R08 | 1.319 | 0.592 |
| Region R05 | 0.722 | 0.650 |
| Region R04 | 0.744 | 0.879 |
| Region R09 | 0.654 | 0.881 |

**8 of 12** regions where top-down lowers the feeder error

> **In the other four** the regional model lost to the sum of its feeders.

#### [day3#check-reconciliation] Which reconciliation, and on what evidence?

*Checkpoint*

**Question:** In one region the regional model scores 0.89 on the held-out weeks; the sum of the feeder forecasts scores 0.58. Both departments need one coherent set. Which choice is defensible?

- A. Bottom-up: here the feeder models carry the better information
- B. Top-down, because it won in Region R05
- C. Keep both base forecasts and let each department use its own
- D. Least squares, because it uses both levels

#### [day3#lab-3-1] Feeders that add up to their region

Lab 3.1 · 25 min

Forecast every feeder of one region and the region itself, show that the forecasts disagree, reconcile them three ways and compare errors at both levels.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D3_1_fit_per_feeder.ipynb)

- [ ] Forecast every feeder of one region, and the region (6 min)
- [ ] Show that the forecasts do not add up (3 min)
- [ ] Reconcile bottom-up and top-down (6 min)
- [ ] Reconcile by least squares (6 min)
- [ ] Compare errors at both levels (4 min)
- [ ] ✱ Stretch: Repeat for all 12 regions

### Session 2: Global boosted forecasters

#### [day3#s2] Global boosted forecasters

*Session 2*

- Build lag and calendar features that use nothing after the origin
- Train one boosted model on scaled targets across series
- Backtest it with point and quantile scores on held-out weeks

Course map: Day 3 of 4, session 2 of 4

#### [day3#local-and-global-models] A local model learns one series; a global model learns from all of them

*Two ways to use 400 series*

- **One model per feeder.** 388 fits. None can learn what Eid does from the feeder next door.
- **One model, all feeders.** One fit. An Eid seen on 388 feeders is thousands of examples.

> **Recap.** A boosted model adds up many small decision trees, each correcting the ones before. Its inputs are called features.

#### [day3#one-row-per-forecast] One row per feeder, origin and horizon day

*What the model reads*

| Column | What it holds | Known at the origin because |
| --- | --- | --- |
| `last7`, `dow_profile` | the feeder's last week and weekday shape | the last 28 days up to the origin |
| `year_ago` | the same weekday 52 weeks before the target | 364 days back is before any origin |
| `dow`, `eid`, `ramadan`, `national` | the calendar of the target day | a function of the date |
| `cdd_change` | cooling degrees expected, less the recent mean | the temperature rule of Lab 2.3 |
| `h`, `kind`, `region` | days ahead; what the feeder is | fixed facts |

> **315,056 rows** for 388 feeders and 29 origins.

#### [day3#scale-the-target] Divide each feeder by its own recent level, and the series look alike

*Large and small feeders in one table*

Figure: Three feeders of Region R05, MWh a day: means of 33, 78 and 175.

Figure: The same three, each divided by its mean.

#### [day3#split-by-target-date] Which rows may the model train on?

*Before training*

```python
# file: first try
# every row made before the test starts
frame[frame.origin < first_test_origin]
```

**5,432** of these rows have a target day inside the held-out weeks

> **Recap.** Leakage: the model is given something it could not know at the time. Each of these rows hands it an answer from the test weeks.

```python
# file: Lab 3.2
# honest: the target is known by then
frame[frame.date <= first_test_origin]
```

#### [day3#one-boosted-model] One model, 300 trees, all 388 feeders

*388 feeders, two folds*

```python
# file: Lab 3.2
params = {**U.LGB, "objective": "l1"}                 # absolute error: the measure we score
model = lgb.train(params, lgb.Dataset(rows[U.FEATURES], rows.y), num_boost_round=300)
forecast_mwh = model.predict(test[U.FEATURES]) * test.level
```

- **0.753** the floor on 388 feeders: 0.878 and 0.628 by fold
- **0.622** one boosted model: 0.730 and 0.515
- **0.17** skill against the floor

#### [day3#boosted-quantiles] A quantile is one more model, trained on the pinball loss

*From one number to a range*

```python
# file: Lab 3.2
for tau in (0.1, 0.5, 0.9):
    q[tau] = train_model(rows,
        objective="quantile", alpha=tau)
```

| Measure, 388 feeders | Value |
| --- | --- |
| Pinball loss, scaled | 0.196 |
| 80% interval covers | 72.1% |
| Quantiles out of order | 0.00% |

> **72 is not 80.** Too narrow, as on Day 2. The repair is the same: backtest errors.

#### [day3#what-the-model-uses] Which of the twelve features does the model lean on?

*Look inside*

Feature importance is the share of the model's improvement owed to each feature.

| Item | Value |
| --- | --- |
| cdd_change | 50% |
| year_ago | 12% |
| dow_profile | 11% |
| kind | 7% |
| eight others | 20% |

> **Read it as a review.** If `cdd_change` leaked, half the model would rest on it.

#### [day3#check-global-split] What is wrong with this training table?

*Checkpoint*

**Question:** A global model forecasts 28 days ahead, one row per series, origin and horizon day. The analyst trains on all rows with an origin before 1 June and tests at 1 June. The score is far better than any other's. What should be checked first?

- A. Whether the training table has enough rows per series
- B. Whether the number of trees was tuned
- C. Whether the target was scaled per series
- D. Whether training rows have target days after 1 June

#### [day3#lab-3-2] One boosted model across feeders

Lab 3.2 · 25 min

Train one LightGBM model on lag and calendar features across the feeders, backtest it on the eight held-out weeks against per-feeder floors and add quantile models.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D3_2_backtest_one_boosted.ipynb)

- [ ] Read the frame: one row per feeder, origin and horizon day (4 min)
- [ ] Train one boosted model on scaled targets (6 min)
- [ ] Backtest on eight held-out weeks against the floor (6 min)
- [ ] Train quantile models and measure coverage (6 min)
- [ ] Read the feature importances (3 min)
- [ ] ✱ Stretch: Train without scaling the target and compare

### Session 3: Pretrained zero-shot forecasters

#### [day3#s3] Pretrained zero-shot forecasters

*Session 3*

- Run a pretrained forecaster zero-shot on held-out weeks
- Record accuracy, quantile scores and run time
- Read a model card for licence and permitted use

Course map: Day 3 of 4, session 3 of 4

#### [day3#what-pretraining-buys] A forecaster trained on other people's series, used on yours as it is

*A third family*

1. **Pretraining** many real and synthetic series, done once by the publisher
2. **Context** the recent history of one series, passed in by you
3. **Forecast** quantiles for the next days

> **The names.** A pretrained forecaster arrives already trained. Used without any training on your data, it forecasts zero-shot.

#### [day3#what-the-model-sees] The model in the lab sees one thing: the series' own past

*Read the interface before the scores*

- **It can use.** Level, trend and patterns inside the context: the week, and the year if the context holds one.
- **It cannot know.** That Eid falls in the horizon, or a heat wave. No calendar and no weather are passed in.

> **Predict before you run.** The floor scores 0.753 on the feeders, the boosted model 0.622. Where will this one land?

#### [day3#run-zero-shot] Three lines, no training, and a clock

*The call*

```python
# file: Lab 3.3
contexts = [context_of(W, f, origin, 512) for f in W.columns]   # 388 arrays of history
q, info = U.pretrained(contexts)        # shape: series x quantiles (0.1, 0.5, 0.9) x 28 days
print(info["model"], info["seconds"])
```

- **In Colab.** The model (9 million parameters) loads into the runtime and runs on its processor.
- **Anywhere else.** A stand-in answers and says so. Its numbers are not a pretrained result.

#### [day3#score-it-like-any-method] Score it like any other method: the same feeders, days and columns

*388 feeders, two folds*

| Method | Scaled error | Pinball | 80% covers | Seconds |
| --- | --- | --- | --- | --- |
| Floor: same weekday last year | 0.753 | none | none | 0 |
| One boosted model | 0.622 | 0.196 | 72.1% | 49 |
| Pretrained, zero-shot | your run | your run | your run | your run |

> **Fill the last row from your Colab run.** Compare the two folds before you compare the averages.

#### [day3#context-length] The context is the model's only knowledge of your series

*Two lengths, same folds*

- **512 days.** Holds a full year, including last year's season.
- **56 days.** Eight weeks: a weekly pattern and a short trend, no year.

> **Measure the difference.** It predicts what happens to a feeder eight weeks old: Lab 4.2.

#### [day3#read-the-model-card] Which of these may a company use in its operations?

*Read on 15 November 2026*

The model card is the publisher's page about a model: its size, its licence, its limits.

| Family | Model | Parameters | Licence | Use by a company |
| --- | --- | --- | --- | --- |
| Chronos-Bolt | amazon/chronos-bolt-tiny | 8.7 M | Apache-2.0 | yes |
| Chronos-2 | amazon/chronos-2 | 119.5 M | Apache-2.0 | yes |
| TimesFM | google/timesfm-2.5-200m-pytorch | 231.3 M | Apache-2.0 | yes |
| Moirai | Salesforce/moirai-2.0-R-small | 11.4 M | CC BY-NC 4.0 | no: non-commercial |

> **A licence is a fact with a date.** Read the card again on the day you decide.

#### [day3#check-pretrained-baseline] What does this result allow you to say?

*Checkpoint*

**Question:** A pretrained forecaster, zero-shot, has a skill of 0.10 on a fold of ordinary weeks and of -0.30 on a fold with a moving holiday. It was given 512 days of history and nothing else. Which conclusion is best supported?

- A. Pretrained forecasters do not work on energy demand
- B. It lacks the calendar: a baseline for ordinary weeks, not for holidays
- C. Its skill is -0.10 on average, so expect it to lose to the floor in any week
- D. It needs a longer context to learn the holiday

#### [day3#lab-3-3] A pretrained forecaster, zero-shot

Lab 3.3 · 25 min

Run a small pretrained forecaster zero-shot on the feeders, time it, score it on the eight held-out weeks, and record the licence of four models from three families, from their model cards.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D3_3_run_pretrained_forecaster.ipynb)

- [ ] Load the forecaster and forecast one feeder (5 min)
- [ ] Forecast the feeders zero-shot and time the run (6 min)
- [ ] Score point, quantile and coverage on the held-out weeks (6 min)
- [ ] Record the licence of four models from three families (5 min)
- [ ] Write the scorecard row (3 min)
- [ ] ✱ Stretch: Shorten the context to eight weeks and score again

### Session 4: Choosing among families

#### [day3#s4] Choosing among families

*Session 4*

- Compute skill against the floor for every method
- Weigh accuracy against run time, upkeep and licence
- Defend the simplest method within noise of the best

Course map: Day 3 of 4, session 4 of 4

#### [day3#accuracy-is-one-column] Accuracy is one column of the decision

*Choosing among families*

A scorecard has one row per method and puts costs beside scores.

- **Accuracy.** Skill, pinball loss, coverage, on the same series and days.
- **Run time.** Seconds per 1,000 forecasts.
- **Upkeep.** What must be kept working: fits, a feature table, a fixed model version.
- **Licence.** Of the software and the model, with a date.

> **The question.** Which family would you run weekly for a year, and what would change your mind?

#### [day3#skill-against-the-floor] Which families beat the floor?

*388 feeders, two folds*

| Family | Scaled error | By fold | Skill |
| --- | --- | --- | --- |
| Floor: same weekday last year | 0.753 | 0.878, 0.628 | 0 |
| ETS, weekly season, per feeder | 0.898 | 1.071, 0.725 | -0.19 |
| Decompose then ETS, per feeder | 0.726 | 0.840, 0.612 | 0.04 |
| One boosted model, all feeders | 0.622 | 0.730, 0.515 | 0.17 |
| Pretrained, zero-shot | your run | your run | your run |

> **Compare the leads in scaled error, fold by fold.** Decompose then ETS: 0.04 and 0.02. Boosted: 0.15 and 0.11. Scores move by 0.2 or more between folds, so two folds cannot confirm the small lead.

#### [day3#run-time-upkeep-licence] The same five rows, by what they cost to run and to keep

*The other columns*

| Family | Seconds per 1,000 forecasts | What must be kept working | Licence |
| --- | --- | --- | --- |
| Floor | 0 | nothing to fit; one year of history | none needed |
| ETS, weekly, per feeder | 181 | a fit per feeder at every run | Apache-2.0 |
| Decompose then ETS | 1,884 | a slow fit per feeder; three years of history | Apache-2.0 |
| One boosted model | 63 | a feature table and one training job | MIT |
| Pretrained, zero-shot | your run | a fixed model version and its runtime | Apache-2.0 |

> **Read the ratios.** The per-feeder decomposition costs 30 times the boosted model, for less skill.

#### [day3#two-planners-two-weightings] Two readers weigh the same scorecard differently

*Who is asking?*

| Criterion, each scored 0 to 1 | Purchasing lead | Operations engineer |
| --- | --- | --- |
| Skill against the floor | 0.20 | 0.25 |
| Pinball loss | 0.40 | 0.15 |
| Distance of coverage from 80% | 0.20 | 0.10 |
| Run time, on a logarithm | 0.10 | 0.20 |
| Upkeep | 0.10 | 0.30 |

> **Where the weights come from.** Purchasing buys on a quantile. Operations has 400 feeders and a small team.

#### [day3#the-ranking-flips] Which family comes first for each reader?

*Four measured rows, two readers*

| Family | Purchasing | Operations |
| --- | --- | --- |
| Floor: same weekday last year | 0.31 | **0.63** |
| ETS, weekly season, per feeder | 0.07 | 0.20 |
| Decompose then ETS, per feeder | 0.58 | 0.35 |
| One boosted model, all feeders | **0.83** | 0.57 |

> **Change one weight.** Lower upkeep for operations from 0.30 to 0.25 and the boosted model wins. Discuss such a choice; do not compute it.

#### [day3#write-the-choice] A scorecard does not decide: you do, and you write down why

*After the numbers*

- **The decision-log entry.**
  - **Chosen:** a row of the scorecard.
  - **Why:** the criteria and the numbers, and for whom.
  - **Simplest within noise:** is a simpler method inside the fold-to-fold spread of the winner?
  - **Would change it:** one result or one change of terms.
- **One defensible answer.** One method for both readers: the boosted model, ahead in both folds, with the floor as fallback.

#### [day3#check-scorecard-choice] Which choice can be defended?

*Checkpoint*

**Question:** Skill on 200 series: X 0.21, Y 0.20, Z 0.05. X is a pretrained model under a non-commercial licence; Y a boosted model under a permissive one; Z is the fastest. The forecasts drive a utility's weekly purchasing. Which family?

- A. X: it has the highest skill
- B. Z: it is the fastest of the three
- C. Y: within 0.01 of the best, and its licence permits the use
- D. X now, and ask about the licence after the pilot

#### [day3#lab-3-4] The scorecard

Lab 3.4 · 25 min

Fill a scorecard of accuracy, cost and licence for five method families from the measured results, rank them under two planners' weightings and write the choice.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D3_4_fill_scorecard_accuracy.ipynb)

- [ ] Load the measured results of five methods (3 min)
- [ ] Compute skill against the floor (5 min)
- [ ] Add run time, upkeep and licence (5 min)
- [ ] Rank under two planners' weightings (7 min)
- [ ] Write the choice and what would change it (5 min)
- [ ] ✱ Stretch: Change one weight until the ranking flips, and say what that weight would mean

#### [day3#wrap-up] Three things to keep

*Day 3 · wrap-up*

- **Coherent, then better.** Reconciling took Region R05's feeders from 0.72 to 0.65; it helps where the trusted level is better.
- **One model, many series.** One boosted model: skill 0.17 on 388 feeders. Split by the date of the target.
- **A baseline and a gate.** A pretrained forecaster is one more row. Its licence is read before its score.

#### [day3#next] Day 4: Review and communicate

*Next*

A backtest to review. Twelve feeders with eight weeks of history. Whether an average beats the best method. The chart and the note a planner reads.

## Day 4: Review and communicate

Review a backtest, forecast series with little history, combine methods and write the note the planner reads

#### [day4#title] Review and communicate

*SDAIA Academy · Forecasting and Time Series*

Day 4: Review a backtest, forecast series with little history, combine methods and write the note the planner reads

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-304

#### [day4#agenda] Review and communicate

*Today*

- **Session 1 · Leakage across time**: A backtest leaks when anything after the origin reaches the forecast: a feature, a regressor or the choice of model
- **Session 2 · New and short series**: With eight weeks of history a series needs help from other series
- **Session 3 · Combining forecasts**: An average of several methods needs no choice; compare it with one method chosen in advance
- **Session 4 · Fan charts and forecast notes**: The planner reads a fan chart and a short note: the forecast, how often the bands held, and when not to use it

#### [day4#review-day-3] What may be said about these two methods?

*Review · Day 3*

**Question:** On two held-out folds, P scores 0.64 (0.75 and 0.53 by fold) and Q scores 0.62 (0.73 and 0.51). P is a table lookup; Q needs a feature pipeline. What is the sound reading?

- A. Q is the more accurate method and should replace P
- B. The gap is small beside the spread between folds: prefer the simpler P
- C. Two folds carry no information, so pick either method
- D. Q, because a trained model will improve as data arrives

### Session 1: Leakage across time

#### [day4#s1] Leakage across time

*Session 1*

- Find features and regressors that use data after the origin
- Recognise selection on the test window
- Correct a backtest and report the score before and after

Course map: Day 4 of 4, session 1 of 4

#### [day4#a-score-too-good] A score far below every honest result is a finding to explain

*A backtest arrives for review*

- **1.06** the floor, Region R01, 13 origins over 2025
- **0.77** the regression of Lab 2.3 with weather and calendar
- **0.24** the backtest you are asked to review

> **The reviewer's first question.** What does this forecast know on the origin day, and how?

#### [day4#three-doors-for-leakage] Three doors through which the future reaches a forecast

*Leakage across time*

- **1 · A feature.** A column built from the series itself that reaches past the origin.
- **2 · A regressor.** An outside variable with values not known on the origin day.
- **3 · A choice.** A setting picked because it scored best on the test folds: selection on the test window.

> **One question for all three:** was it known on the origin day?

#### [day4#feature-sees-the-future] Which days are inside this average?

*A feature, as received*

```python
# file: as received
X["smooth"] = data.demand.rolling(7, center=True, min_periods=1).mean().reindex(dates)
```

For day t, the days from t-3 to t+3: the day being forecast and three days after it.

```python
# file: fix 1
X["smooth"] = data.demand.rolling(7).mean().shift(28).reindex(dates)       # ends 28 days before t
```

**0.24 → 0.41** scaled error before and after the fix

> **The rule.** A feature built from the target ends at least one horizon (28 days) before its day.

#### [day4#regressor-from-the-future] The measured temperature of the test days was never available

*A regressor*

```python
# file: fix 2
temp = data.temp_c.reindex(dates)                                  # measured: fine up to the origin
temp = temp.where(dates <= origin, U.temp_known(RID, origin, dates))  # after it: what was known
X["cdd"] = (temp - 22).clip(lower=0)
```

**0.41 → 0.71** scaled error before and after the fix

> **The rule.** Ask what each outside value was on the origin day, not what it turned out to be.

#### [day4#selection-on-the-test-window] The best setting in every test fold is known only afterwards

*A choice*

| Training window, days | 2024 folds | 2025 folds |
| --- | --- | --- |
| 365 | 0.694 | 0.683 |
| 548 | 0.722 | 0.689 |
| 730 | 0.733 | 0.682 |
| 1,096 | 0.759 | 0.711 |
| 1,461 | 0.750 | 0.717 |

- **0.651** as reported: the best window of each 2025 fold, averaged
- **0.683** honest: one window chosen on 2024, scored on 2025

#### [day4#a-test-for-leaking-columns] Change the future, and see which columns change with it

*Ten lines that catch a leak*

- Build the features for one origin.
- Replace every value after the origin and build them again.
- A column that changed is reading the future.

| Feature function | Columns that changed |
| --- | --- |
| As received | `cdd`, `smooth` |
| After fix 1 | `cdd` |
| After fix 2 | none |

> **What it cannot catch.** Selection on the test window: ask how each setting was chosen.

#### [day4#the-review-memo] The memo reports every fault with the score before and after

*What the reviewer sends back*

| State of the backtest | Scaled error | What changed |
| --- | --- | --- |
| As received | 0.244 |  |
| After fix 1 | 0.414 | feature ends 28 days before the target |
| After fix 2 | 0.711 | temperature as known at the origin |
| After fix 3: the score to report | 0.683 | one window, chosen on 2024 |
| The floor | 1.061 |  |

> **The model survives its review** at 0.68, still the course's best regional model. The claim of 0.24 does not.

#### [day4#check-selection-leak] Where is the leak?

*Checkpoint*

**Question:** An analyst backtests four models on the 13 folds of 2025. Every feature and regressor passes a known-at-the-origin test. The report says: "Our forecast scores 0.70: for each fold we use the model most accurate on it." What should the review memo say?

- A. Nothing: the features are clean, so the score stands
- B. Add more models, so that the best one per fold is better still
- C. The model was chosen on the test folds: choose on earlier folds and rescore
- D. Report the pinball loss in place of the scaled error

#### [day4#lab-4-1] Three leaks in a backtest

Lab 4.1 · 25 min

Review a backtest with three seeded faults, fix each one, and write a review memo with the score before and after every fix.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D4_1_find_three_seeded.ipynb)

- [ ] Run the faulty backtest and record its score (3 min)
- [ ] Find and fix the feature that sees the future (6 min)
- [ ] Find and fix the regressor not known at the origin (6 min)
- [ ] Find and fix the selection on the test window (6 min)
- [ ] Write the review memo with before and after (4 min)
- [ ] ✱ Stretch: Write a test that fails when a feature uses a day after the origin

### Session 2: New and short series

#### [day4#s2] New and short series

*Session 2*

- Forecast a short series from its own history
- Pool information from similar series
- Compare pooled, global and pretrained forecasts on a new series

Course map: Day 4 of 4, session 2 of 4

#### [day4#twelve-new-feeders] Twelve feeders with eight weeks of history, and four weeks to forecast

*New since September*

Figure: One new feeder: 56 days up to the origin of 5 November 2025, then the 28 days to forecast (dashed).

- **What is missing.** No last year: no floor and no annual season.
- **What exists.** A level, weekday patterns, a region, a kind, and 388 older feeders.

Forecasting with almost no history is a cold start.

#### [day4#from-its-own-history] From its own eight weeks, a feeder can repeat or smooth

*12 feeders, one fold*

- **1.10** last week repeated four times
- **0.95** ETS with a weekly season on 56 days

> **Both are blind to the season.** The four weeks ahead are cooler; 56 days of one feeder cannot say so.

#### [day4#borrow-the-shape] Borrow the shape from similar feeders; keep your own level

*What older feeders know*

1. **1 · Similar** established feeders of the same region and kind
2. **2 · Their shape** last year's next 28 days, divided by the recent level
3. **3 · Median** one shape for the group
4. **4 · Own level** multiply by the new feeder's last 28 days

> **Pooling** lets a short series borrow from similar ones. The new feeder supplied one number, its level.

**0.92** pooled shape of similar feeders

#### [day4#global-model-on-new-series] The global model needs nothing more than 28 days of a new feeder

*Yesterday's model, a new feeder*

- Trained on the 388 established feeders only.
- For a new feeder `year_ago` is missing. The trees route missing values by themselves.
- The rest of the row exists: last week, weekday profile, calendar, cooling, region, kind.

- **0.75** scaled error on the 12 new feeders
- **60%** coverage of its 80% interval

#### [day4#short-history-comparison] Five ways to forecast a new feeder: what does each one use?

*12 new feeders, one fold*

| Method | Uses | Scaled error |
| --- | --- | --- |
| Last week repeated | own 7 days | 1.10 |
| ETS, weekly season | own 56 days | 0.95 |
| Pooled shape | own level, neighbours' season | 0.92 |
| Global boosted model | own 28 days, 388 feeders' patterns | 0.75 |
| Pretrained, zero-shot | own 56 days, pretraining | your run |

> **Borrowing comes first.** The two lowest errors learn from other feeders.

> **Thin evidence.** 336 feeder-days in one fold: differences of a tenth can be noise.

#### [day4#what-to-tell-the-planner] What the operations engineer is told about a forecast for a new feeder

*One paragraph to operations*

- **Say.** Which method; its error on the one fold there is; that no last-year benchmark exists; when it will be reviewed.
- **Do not say.** "The model is 80% confident." Its 80% band held on 60% of days. Give the point forecast and past misses.

> **For the capstone.** A new series changes the floor, the evidence and the note.

#### [day4#check-cold-start] Which forecast for a site that opened six weeks ago?

*Checkpoint*

**Question:** A charging hub opened six weeks ago, in spring. Forty older hubs nearby have two years of history and a clear summer rise. The planner needs the next four weeks. Which approach is the soundest start?

- A. The older hubs' seasonal shape at this time of year, times the new hub's level
- B. A seasonal ARIMA with an annual season on the hub's six weeks
- C. The average demand of the forty older hubs
- D. No forecast until the hub has a full year of data

#### [day4#lab-4-2] Feeders with eight weeks of history

Lab 4.2 · 25 min

Forecast the twelve new feeders from their first eight weeks with their own history, a pooled profile, the global model and the pretrained forecaster, and compare.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D4_2_forecast_feeder_eight.ipynb)

- [ ] Meet the twelve feeders with eight weeks of history (3 min)
- [ ] Forecast each from its own history (5 min)
- [ ] Pool: borrow the profile of similar feeders (7 min)
- [ ] Add the global model and the pretrained forecaster (6 min)
- [ ] Compare, and say what to tell the planner (4 min)
- [ ] ✱ Stretch: Cut the history to four weeks and compare again

### Session 3: Combining forecasts

#### [day4#s3] Combining forecasts

*Session 3*

- Average forecasts from different method families
- Choose the best single method without looking at the test folds
- Combine quantiles and check coverage

Course map: Day 4 of 4, session 3 of 4

#### [day4#why-averages-work] Methods that err in different directions cancel part of each other's error

*More than one method*

- A forecast combination averages the forecasts of several methods. Its error is never above the average of their errors.
- The gain is larger the less the methods' errors move together.
- Three models from one family, fed the same inputs, cancel little.

- **The three in Lab 4.3.** Decompose then ETS: seasons. ARIMA with Fourier terms: seasons and recent errors. Regression: temperature and calendar.

> **The simple average has no settings**, so nothing can be tuned on the test window.

#### [day4#average-of-three] Where does the average land over the whole year?

*Region R01, 13 folds of 2025*

| Method | Scaled error |
| --- | --- |
| Decompose, then ETS | 0.984 |
| ARIMA with annual Fourier terms | 0.826 |
| Regression: weather and calendar | 0.766 |
| Average of the three | 0.793 |
| Mean of the three single scores | 0.859 |

> **"The average lost to the regression" is hindsight.** Nobody knew in January which method would win.

#### [day4#choose-before-you-look] Choose the single method on early folds, then compare on late folds

*A fair comparison*

| Method | 6 early folds | 7 late folds |
| --- | --- | --- |
| Decompose, then ETS | 0.895 | 1.059 |
| ARIMA with annual Fourier terms | 0.686 | 0.945 |
| Regression: weather and calendar | 0.596 | 0.913 |
| Average of the three | 0.652 | 0.914 |

> **A tie.** On the late folds the average and the single method chosen in advance, the regression, differ by 0.001.

#### [day4#average-the-quantiles] What does averaging do to the intervals?

*All 13 folds, quantile by quantile*

| Method | Pinball | 80% covers | 95% covers |
| --- | --- | --- | --- |
| Decompose, then ETS | 0.243 | 83.5% | 93.1% |
| ARIMA with annual Fourier terms | 0.190 | 78.8% | 93.1% |
| Regression: weather and calendar | 0.208 | 63.5% | 76.9% |
| Average of the three | 0.184 | 81.6% | 94.0% |

> **Why it is the best row.** The regression's centre is best and its intervals too narrow; the average keeps the centre and borrows width.

#### [day4#the-verdict-on-averaging] The verdict, with its numbers and its limits

*One region, one year*

- **Point forecast.** A tie on the late folds: 0.914 for the average, 0.913 for the method chosen in advance.
- **Quantiles.** The average beats the method chosen in advance: pinball 0.184 against 0.208 on all 13 folds. Its 80% interval covers 81.6% of days, not 63.5%.
- **Cost.** Three pipelines to keep running in place of one: a scorecard row.

> **Other weights.** Weights from early-fold errors score 0.906 against 0.914 for equal weights: inside the noise.

#### [day4#check-best-in-hindsight] Is this comparison fair to the average?

*Checkpoint*

**Question:** A report says: "On the 2025 test folds the average of our four models scored 0.80 and the best single model 0.76. We deliver the best single model." What is the weakness of the argument?

- A. The average should have used weights fitted on the 2025 folds
- B. Four models are too few for an average to work
- C. The scaled error cannot compare an average with a single model
- D. "Best" was read off the test folds: the choice was not available in advance

#### [day4#lab-4-3] Does the average beat the best?

Lab 4.3 · 25 min

Average three supplied backtests, choose the best single method on the early folds only, and test on the late folds whether the average beats it.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D4_3_test_whether_average.ipynb)

- [ ] Load three backtests and score each (4 min)
- [ ] Average them and score the average (5 min)
- [ ] Choose the best single method on early folds; test on late folds (7 min)
- [ ] Average the quantiles and check coverage (5 min)
- [ ] State the verdict with its numbers (4 min)
- [ ] ✱ Stretch: Weight the three methods by their early-fold errors

### Session 4: Fan charts and forecast notes

#### [day4#s4] Fan charts and forecast notes

*Session 4*

- Draw a fan chart from quantile forecasts
- State interval coverage in plain words
- Write a forecast note that says when not to use the forecast

Course map: Day 4 of 4, session 4 of 4

#### [day4#the-fan-chart] The planner's picture: where demand is expected, and how sure we are

*Region R01, 1 to 28 January 2026*

Figure: Navy: the last eight weeks of 2025. Teal line: the median forecast. Dark band: 8 days in 10. Light band: 19 days in 20. A forecast drawn with its bands is a fan chart.

#### [day4#bands-from-backtest-errors] The bands are the backtest's own errors, by week of the horizon

*Where the bands come from*

```python
# file: Lab 4.4
week = (np.arange(28) // 7) + 1
for q in U.QS:      # 0.025, 0.1, 0.5, 0.9, 0.975
    out[f"q{q}"] = (point.yhat
        + error_quantiles.loc[week, q] * scale)
```

| Width of the dark band | MWh |
| --- | --- |
| Week 1 | 525 |
| Week 4 | 869 |

> **Nothing new.** The regression of Lab 2.3 with the error quantiles of Lab 2.4.

#### [day4#coverage-in-plain-words] State what the bands did, in counts a planner can check

*A sentence for the planner*

- **Not this.** "The 80% prediction interval has an empirical coverage of 0.783 and the 95% interval of 0.945."
- **This.** "In the 2025 backtest the dark band held on 78 of 100 days and the light band on 95 of 100."

> **Three rules.** Counts, not probabilities. What was measured, not what was intended. The period it was measured on.

#### [day4#the-forecast-note] A forecast note has six parts, and the planner reads the first three

*The note beside the chart*

- **1 · Decision.** What is forecast, for which days, for which decision.
- **2 · Forecast.** The range of the median, and the quantile the reader acts on.
- **3 · Uncertainty.** What the bands mean and how often they held.

- **4 · Evidence.** The backtest score against the floor, in one sentence.
- **5 · Limits.** When not to use it, and when to ask for a rerun.
- **6 · Source.** Data up to which day, the method in one line, who signs.

#### [day4#when-not-to-use-it] Say when the forecast should not be used

*The part that is easy to leave out*

- **Outside its scope:** not for one feeder, not for hours within the day, not beyond 28 days.
- **When its assumptions break:** a declared heat wave or dust storm; a holiday date that moves.
- **What it never forecasts:** outages.

- **Why it protects the reader.** Stretched to the three-year peak request, these bands would answer a question they were never measured on.

> **Each limit names a situation and an action:** do not use, or ask for a rerun.

#### [day4#capstone-brief] Your capstone: a dataset, a planner's request, three families, one note

*The capstone starts here*

| Supplied dataset | What it holds |
| --- | --- |
| `ev_hubs.csv` | 36 charging hubs, daily energy, 226 to 915 days each |
| `cooling_plants.csv` | 8 district-cooling plants, daily, five years |
| A public dataset | allowed when its terms permit, and you state them |

- A floor and three method families in one backtest.
- A README with point accuracy and probabilistic accuracy: coverage and pinball loss.
- A two-page planner's note with fan charts.
- A public repository that runs from a clean copy.

> **Defence.** Eight minutes, then four of questions: the assessor moves the origin or the horizon and asks what changes.

#### [day4#check-forecast-note] Which sentence belongs in the note?

*Checkpoint*

**Question:** A forecast's 80% band covered 71% of days in last year's backtest. The planner buys at the band's upper edge. Which sentence should the note carry?

- A. "Demand will be inside the band with a probability of 80%."
- B. "Last year the band held on 71 days in 100; it is narrower than its name."
- C. "The interval is approximately calibrated."
- D. "The band shows the uncertainty of the forecast."

#### [day4#lab-4-4] Fan chart and planner's note

Lab 4.4 · 25 min

Draw the fan chart of the next 28 days for Region R01, write the planner's note with its coverage statement and limits, and choose the capstone dataset.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-304/blob/main/labs/D4_4_draw_fan_chart.ipynb)

- [ ] Draw the fan chart for the next 28 days (7 min)
- [ ] State the backtest coverage in plain words (4 min)
- [ ] Write the planner's note (8 min)
- [ ] Check the note against its six required parts (3 min)
- [ ] Choose the capstone dataset and three method families (3 min)
- [ ] ✱ Stretch: Write the note in Arabic with the same numbers

#### [day4#wrap-up] Three things to keep

*Day 4 · wrap-up*

- **Review before you report.** 0.24 became 0.68 after three fixes. Features, regressors and choices must be known at the origin.
- **Borrow when history is short.** On eight weeks of history, methods that learn from other series won: 0.75 against 0.95.
- **Write for the reader.** A fan chart, coverage in counts, and the situations in which the forecast should not be used.

#### [day4#next] The capstone: your analysis, defended to a planner

*Next*

Build the backtest first and the models second. Bring a repository that runs from a clean copy, a README with accuracy against the floor, and a two-page note with fan charts.

## Capstone: Capstone project presentations

An eight-minute defence each, then four minutes of questions in which the assessor moves the forecast origin or the horizon

#### [capstone#title] Capstone project presentations

*SDAIA Academy · Forecasting and Time Series*

Capstone: An eight-minute defence each, then four minutes of questions in which the assessor moves the forecast origin or the horizon

Data Science Track · 4 teaching days + capstone day · 8 min talk and demo · 4 min Q&A · DS-304

#### [capstone#agenda] How the day runs

*Capstone*

- **Expectations and final prep**: the rubric, the format of the defence, a last run from a clean copy
- **Defences**: eight minutes each, then four minutes of questions
- **Review and closing**: peer feedback, the trainer's review, the follow-up task

#### [capstone#rubric] The rubric

*How the work is scored*

| Item | Value |
| --- | --- |
| Framing and floor | 15% |
| Methods | 25% |
| Backtest design | 25% |
| Uncertainty and communication | 25% |
| Reproducibility | 10% |

> **Every claim is read against the floor.** A score without the floor beside it, or an interval without its measured coverage, earns nothing.

> **How the course is assessed.** This rubric is 75% of the mark and the live defence 25%. To pass: 70% overall and at least 60% on the rubric.

#### [capstone#format] Eight minutes to present, four minutes of questions

*Format of the defence*

- **1 · The decision.** Who reads the forecast, what they decide, the horizon, the floor.
- **2 · What you built.** The backtest and three method families: what each can see.
- **3 · What you measured.** The scorecard: point and probabilistic accuracy against the floor.
- **4 · The note.** The fan chart, coverage in counts, when not to use it.

> **Peer feedback.** After each defence, everyone writes one strength, one question and one suggestion.

#### [capstone#the-question] The assessor moves the origin or the horizon: predict, then show

*The four minutes of questions*

- **The origin moves.** "Forecast from the day before the last holiday. What happens to the error and to the note?"
- **The horizon moves.** "The planner needs twice the horizon. What changes in the features, the floor and the bands?"
- **The history shrinks.** "This series is six weeks old. Which of your families still works?"

> **First say what you expect and why. Then run it.** A prediction that turns out wrong and is explained scores above a run without a prediction.

#### [capstone#running-order] Who presents when

*Running order*

| # | Presenter | Dataset and decision |
| --- | --- | --- |
| 1 |  |  |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |
| 7 |  |  |
| 8 |  |  |

#### [capstone#final-prep] Final prep · 20 minutes

*Before the first defence*

Run your analysis once from a clean copy. Open the note. Try one other origin.

#### [capstone#now-presenting] Defence

*Now presenting*

##### Questions

#### [capstone#review] What the defences showed

*Trainer review*

- **Strongest patterns.** What several analyses got right: floors, backtests, notes.
- **Common gaps.** What most would fix next. Usual ones: coverage never measured, a choice made on the test folds.
- **One surprise.** A result nobody expected, and what explained it.

#### [capstone#what-next] Keep going

*After the course*

- **The follow-up task:** backtest one forecast from your workplace, or a public one, against a seasonal-naive floor, and send the table.
- **Your repository stays yours:** keep it running from a clean copy and add the next family you named today.
- **At work:** archive what was known on each origin day, starting now. An honest backtest next year depends on it.
- **Read on:** Forecasting: Principles and Practice, chapters 11 and 13, for weighted reconciliation and practical issues.

#### [capstone#thanks] Thank you

*SDAIA Academy*

Forecasting and Time Series
