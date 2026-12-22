---
course: "Forecasting and Time Series"
code: "DS-304"
version: "2027.6.0"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-304/slides/day3.html"
---

# Forecasting and Time Series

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
