# Demand appendix additions (for the group report)

All numbers recomputed from `results/demand/` on 2026-11-20. Entries are MAPE (%) / MAE (MW) unless stated.
Ensemble = mean forecast of the listed seeds.

---

## 1. Table 3 fill-in

- N-BEATSx, 2014 validation: **1.71 / 139** (replaces `1.71 / —`).
  Mean individual-network 2014 result: 1.98 / 161.
- Delete from the Table 3 note: "The 2014 validation MAE for N-BEATSx is unavailable."

Source: `results/demand/clean_stage1/solar/seed_42..49/predictions_2014.csv.gz`.

---

## 2. New Table A3. Additional neural models from the preliminary comparison

Suggested placement: Appendix A, after Table A2. In 3.1.3, change the last sentence to
"N-BEATSx led the preliminary comparison with TFT [11], TCN [12], and LSTM [13] (Table A3), with Pelekis et al. [14] as a reference."

**Table A3. Stage 1 validation and Stage 2 backtest of the additional neural models.**

| Model | Strategy | 2014 validation | 2015–2024 | 2025–2026 | 2015–2026 |
|---|---|---|---|---|---|
| TFT | Frozen | 1.84 / 150 | 5.83 / 409 | 13.77 / 846 | 7.06 / 477 |
| TCN | Frozen | 2.21 / 176 | 5.63 / 402 | 12.42 / 782 | 6.68 / 461 |
| LSTM | Frozen | 2.15 / 171 | 3.69 / 274 | 6.73 / 434 | 4.16 / 299 |
| N-BEATSx | Frozen | 1.71 / 139 | 4.75 / 341 | 11.07 / 702 | 5.73 / 397 |
| TFT | Periodic, 4 years | — | 3.17 / 237 | 4.57 / 308 | 3.39 / 248 |
| TCN | Periodic, 4 years | — | 3.66 / 280 | 5.45 / 373 | 3.94 / 294 |
| LSTM | Periodic, 4 years | — | 3.23 / 245 | 4.85 / 330 | 3.48 / 258 |
| N-BEATSx | Periodic, 4 years | — | 2.60 / 202 | 3.51 / 247 | 2.74 / 209 |

**Table note (draft).** TFT, TCN and LSTM follow the N-BEATSx protocol: per seed, training on 2010–2012 with early
stopping on 2013 (patience 20), then refitting on 2010–2013 for the best epoch and evaluating on 2014. Each model
averages three networks (seeds 42–44), whereas N-BEATSx averages eight (its rows repeat Table 3 for comparison); mean individual-network 2014 MAPE was
2.02% (TFT), 2.45% (TCN) and 2.26% (LSTM). All three used hidden width 32, Sydney weather and the three holiday
flags; input windows were 336 half-hours (TFT, LSTM) and 480 (TCN), and learning rates 0.002, 0.001 and 0.002.
Backtest refits used the median inner best epoch (TFT 47, TCN 75, LSTM 59). Frozen models were fitted on
2010–2014; periodic models were refitted on the preceding four years on 1 January 2017, 2019, 2021, 2023 and 2025
(five updates). The backtest ends on 31 October 2026.

Sources: `results/demand/aligned_protocol/stage1.csv`, `results/demand/aligned_protocol/backtest.csv`
(the TFT periodic rows were aggregated on 2026-11-20 by re-running
`python -m experiments.demand.aligned_protocol.aligned_neural summarize`; the backtest itself had already finished).

---

## 3. Table A2: add the N-BEATSx row

| Forecast | Midday bias 2015–2016 (%) | Midday bias 2025–2026 (%) | Evening bias 2025–2026 (%) | Midday MAPE 2025–2026 (%) | Evening MAPE 2025–2026 (%) |
|---|---|---|---|---|---|
| Frozen N-BEATSx | +1.3 | +27.7 | −6.2 | 28.35 | 6.42 |

Uses the same eight-network radiation configuration as Table 3 (it reproduces Table 3's 5.73 / 397 exactly).
Same midday (start 10:00–14:30) and evening (start 17:00–20:30) definitions as the existing rows.

Text changes this requires:
- Delete from the Table A2 note: "N-BEATSx is omitted because … reported in Table 3."
- In 6.1, "while evening biases remained within ±3% (Table A2)" is no longer true for N-BEATSx (−6.2%).
  Suggested: "midday overprediction averaged 27.7% for N-BEATSx, 22.8% for MLP and 13.0% for LightGBM, while
  evening biases were much smaller (−6.2% to +0.2%)".

Source: `results/demand/solar_backtest_clean/solar/seed_42..49/backtest/nbeats/frozen_predictions.csv.gz`.

---

## 4. Figure 3: N-BEATSx annual MAPE for the eight-network radiation configuration

Use these to redraw the N-BEATSx curves, then delete the caption sentence about the earlier three-seed configuration.

| Year | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Frozen | 1.79 | 2.00 | 2.36 | 2.79 | 3.40 | 4.23 | 5.77 | 6.54 | 8.63 | 9.99 | 11.70 | 10.31 |
| Periodic, 4 years | 1.79 | 2.00 | 2.10 | 2.50 | 2.26 | 3.23 | 2.65 | 3.04 | 2.83 | 3.62 | 3.64 | 3.35 |

\*January–October.

---

## 5. Optional Table A4. Error-triggered retraining for N-BEATSx

Supports "detection offered limited help" beyond the MLP. Same eight-network radiation configuration, four-year
windows, 180-day minimum spacing, fixed thresholds (no recalibration). Like MLP error v1 in spacing and fixed
thresholds, but the monitored statistic differs: raw 28-day mean MAPE on all days, not the MLP's ratio to the
previous-day baseline over 28 eligible (non-holiday) days. Not described in the main text; if included, Section 4.5
or 6.2 needs one sentence pointing to it and stating this difference.

| Strategy | Threshold (28-day mean daily MAPE, %) | Updates | Last update | 2015–2024 | 2025–2026 | 2015–2026 |
|---|---|---|---|---|---|---|
| Frozen | — | 0 | — | 4.75 / 341 | 11.07 / 702 | 5.73 / 397 |
| Error-triggered, 2014 q95 | 2.05 | 6 | 2019-05-13 | 3.40 / 247 | 7.87 / 501 | 4.09 / 287 |
| Error-triggered, 2014 q99 | 2.37 | 6 | 2020-04-12 | 2.87 / 217 | 6.24 / 419 | 3.40 / 248 |
| Periodic, 4 years (biennial) | — | 5 | 2025-01-01 | 2.60 / 202 | 3.51 / 247 | 2.74 / 209 |

**Table note (draft).** The detector monitored the rolling 28-day mean of the ensemble's daily MAPE and fired when
it exceeded the 2014 quantile of the same statistic from a calibration ensemble fitted on 2010–2013. Both triggers
exhausted the six-update budget by mid-2019 or April 2020, leaving the 2025–2026 model 5–6 years old.

q99 update dates (effective): 2015-12-27, 2016-12-28, 2017-12-27, 2018-10-02, 2019-10-15, 2020-04-12.

Source: `results/demand/adaptation_aligned/nbeats/` (`protocol.json`, `strategy_comparison.csv`, `error_drift_q*/retrains.csv`).

---

## 6. Which script produces which number

Run from the repository root with the local `harness/` and `data/` present. Half-hourly predictions (`*.csv.gz`)
are git-ignored and must exist locally (or be received separately).

| Report numbers | Script | Output file(s) |
|---|---|---|
| Table A3: TFT / TCN / LSTM Stage 1 (2014) and backtest, seeds 42–44, refit epochs 47 / 75 / 59 | `python -m experiments.demand.aligned_protocol.aligned_neural summarize` (training: same module, see its docstring) | `results/demand/aligned_protocol/stage1.csv`, `backtest.csv` (use `seed == mean_forecast` rows) |
| Table 3 / A3 N-BEATSx 8-network: 2014 1.71% / 139 MW; MAE 341 / 702 / 397 (frozen), 202 / 247 / 209 (periodic) | `python -m experiments.demand.aligned_protocol.report_tables` | `results/demand/aligned_protocol/report/stage1_2014.csv`, `stage2_frozen.csv`, `stage2_periodic.csv` (row "N-BEATSx final (solar, 8-network average)") |
| Table A2 N-BEATSx row (midday / evening bias and MAPE) | `python -m experiments.demand.aligned_protocol.table_a2_nbeats` (`--export` also writes the 8-network mean half-hourly forecasts) | `results/demand/aligned_protocol/report/table_a2_nbeats.csv`; `nbeats_8net_{frozen,periodic}_predictions.csv.gz` (not committed, sent separately) |
| Figure 3 N-BEATSx annual MAPE | `python -m experiments.demand.aligned_protocol.report_tables` | `results/demand/aligned_protocol/report/annual.csv` (same values as the committed `results/demand/solar_backtest_clean/annual_8net.csv`, which also has MAE) |
| Table A4 error-triggered retraining | `python -m experiments.demand.drift_retrain.adapt_aligned` | `results/demand/adaptation_aligned/nbeats/` |

`results/demand/formal_gpu/` is an earlier TFT/TCN run with different settings (e.g. TFT frozen 7.48%); the report
uses `results/demand/aligned_protocol/` instead.
