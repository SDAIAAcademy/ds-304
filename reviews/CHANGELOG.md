# Changes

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
