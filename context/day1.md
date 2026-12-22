---
course: "Forecasting and Time Series"
code: "DS-304"
version: "2027.6.0"
deck: "day1"
day: 1
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-304/slides/day1.html"
---

# Forecasting and Time Series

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
