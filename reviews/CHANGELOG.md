# Changes

## 2027.6.1 (2026-12-24)

No slide, lab, data, outcome or question changed.

- The audience line now opens with "Practitioners", the word the Academy uses for people who do, or are training to do, the hands-on work of a field. It said "Specialists". Who the course is for has not changed.

## 2027.6.0 (2026-12-22)

The course now states its marks. Text only: no lab, data, outcome, checkpoint key or practice question changed.

- The README, the capstone brief and the rubric slide say how the course is assessed: the capstone on its rubric counts for 75% and the live defence for 25%. Passing needs 70% overall and at least 60% on the capstone rubric.

## 2027.5.0 (2026-12-20)

The course now promises only what it holds. Text only: no lab, data, outcome, checkpoint key or practice question changed.

- Before Day 1: the README asked for pre-work on an air-passengers starter that is not in the course. A short revision list takes its place, with the setup check and the practice questions as a self-check without marks. The format line says so too.

## 2027.4.1 (2026-12-20)

Corrections after every figure was checked against the labs. Slide ids, checkpoint keys, outcomes, lab data and lab results are unchanged.

- Corrected: `drop-weather-does-not-explain` (day 1) says that two neighbouring days stand out, 14 and 15 March 2023, and that the next largest drop is 16%.
- Corrected: `rolling-origins` (day 1) and the forecast note of Lab 4.4 say that the backtest covers the last 364 days of 2025, not every day.
- Corrected: speaker notes on day 4. `a-score-too-good`: one new column, not two. `feature-sees-the-future`: the score rises by about 70%. `the-fan-chart` and `the-forecast-note`: the 0.8 quantile lies a little over halfway from the median to the upper edge of the dark band, and the width of the bands changes from week to week.
- Corrected: Lab 1.3 no longer says that a weak annual season means a stronger weekly one. Lab 2.4 compares the regression with the ARIMA at both ends. Lab 4.2 names its printed 1.103 as last week repeated. Lab 4.4 describes the bands and the 0.8 quantile as above, and its example capstone choice names three method families besides the floor.
- Corrected: the trainer's answer key gives the Eid al-Fitr dip of 8% to 28% for Region R01 only, and the outage as about 30% and 23% on its two days.
- Reworded: one weak option each in `check-pretrained-baseline` (day 3) and `review-day-3` (day 4), so that only the key can be defended; the first now asks for the best supported conclusion.

## 2027.4.0 (2026-12-20)

Revised to the pacing standard: one idea a slide, shown step by step, with the question asked before its answer. Slide ids, checkpoint keys, outcomes and measured figures are unchanged.

- Added: `course-assumes` (day 1, session 1), a five-line refresher: quantile, correlation, variance, mean absolute error, training data. Later assumed ideas (residual, p-value, regression and coefficient, boosted model, leakage) are recalled in one line where they are first needed.
- Added: `ljung-box-test` (day 2, session 2). `residuals-must-be-noise` now keeps what residual autocorrelation is and costs; the new slide holds the test and its result.
- Added: 65 terms, each defined once where the room first meets it (`terms` in course.json).
- Changed: `four-days-one-backtest` (day 1) is now the course map, day by day.
- Changed: content slides of all days reveal in steps that the notes follow press by press; about half the headings now ask the question the slide answers. Kickers name ideas; the lab of a code sample stands in its file label.
- Changed: six session and day summaries in course.json no longer give away a result the room is asked to predict.
- Changed: figures on `the-fan-chart` and the paired charts of days 2 and 3 appear in steps; date labels clipped at the right edge are fixed.
- Corrected: `the-floor-table` (day 1) names the week in which "last week" is furthest behind the floor (week 2); `skill-against-the-floor` (day 3) compares the leads over the floor fold by fold.
- Corrected: `the-verdict-on-averaging` (day 4) sets the averaged quantiles against the method chosen in advance, not against the best one in hindsight. Speaker notes of six slides on days 2 to 4 say more exactly what their numbers show.
- Corrected: the local setup commands on `setup-and-reference-state` (day 1) use the folder `ds-304/labs`; the AI policy on `backtest-before-belief` no longer mentions entry and exit checks.
- README: no longer mentions an entry quiz or supervised checks, which the course does not have.

## 2027.3.0 (2026-12-14)

- Changed: the prerequisite "DS-204 Machine Learning for Tabular Data: Baselines and Validation" is now "AE-201 Machine Learning Foundations and Model Evaluation"; the speaker notes that recalled DS-204 on day 1 now recall AE-201.
- Removed: the model-ageing and retraining-schedule material, now taught in DS-305: slides `model-age`, `retraining-schedules` and `when-models-go-stale` (day 3, session 4), the session outcome on retraining schedules, the retraining stretch of Lab 3.2 with its reference file `d3_2_retrain.json`, `labs/_tools/retrain_schedules.py` with `retrain_schedules.json`, and practice question `q-retraining-schedule-01`.
- Added: `mape-against-the-floor` (day 1, session 4): a percentage error read against the floor's, and why it explodes near zero; Lab 1.4 now prints the mean absolute percentage error of the three naive methods (12.4%, 11.9% and 7.9%) and checks that the floor is lowest; the day 1 session 4 outcome mentions it.
- Added: one recall line of AE-201 on `local-and-global-models` (day 3, session 2) and on `three-doors-for-leakage` (day 4, session 1), so neither session re-teaches boosting or the leakage audit.
- Tightened: slide text on all four days, with detail moved into the speaker notes; no lab number changed.
- Added: 20 practice questions in exam style, one or more for each of the 16 sessions, including two with two answers.
- Case names: the case organisation and its forecast desk are described instead of named (a fictional electricity distributor, "the distributor"; "the forecast desk"). The course helper is now `labs/demand.py` (environment variables `DEMAND_QUICK`, `DEMAND_WRITE_REF` and `DEMAND_PRETRAINED`); the day 1 case slide's id is `case-distributor`.
- Review (2026-12-15): the twelve region names, several of them real district names, are now coded labels (Region R01
  to Region R12) in the generator, the data, the reference files, the labs and the slides; every number is unchanged.
  The notes of `rolling-origins` recall AE-201's time-ordered folds correctly. The boosted model now fits with one
  thread (`U.LGB`), as in AE-201 and DS-404: with four, Lab 3.2 stalled inside a notebook kernel in the review's full
  run. Every result is unchanged; the slides no longer quote four-thread seconds.

## 2027.2.0 (2026-11-24)

- Added: comparing retraining schedules by how forecast error grows with the age of the model, on `model-age`, `retraining-schedules` and `when-models-go-stale` (day 3, session 4), with a new session outcome.
- Added: `labs/_tools/retrain_schedules.py`, which replays the boosted model of Lab 3.2 over 48 weekly origins of 2025 under four schedules, and its result `labs/data/reference/retrain_schedules.json`.
- Added: a stretch exercise in Lab 3.2, retraining at the second origin and comparing the second fold, with its reference solution and check.
- Added: practice question `q-retraining-schedule-01`.
- Tightened: the callout and notes of `accuracy-is-one-column` and the notes of `run-time-upkeep-licence` (day 3).
