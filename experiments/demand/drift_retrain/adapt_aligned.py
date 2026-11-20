"""Error-triggered retraining for the final N-BEATSx under the MLP-aligned protocol.

Same detector and rules as adapt_exp2.py, but on the final model so it compares directly with its
periodic and frozen backtests (results/demand/solar_backtest_clean/solar):
  model      exp2 + syd_solar, 39 refit epochs (median inner best epoch, 2013 early stopping),
             8 networks (seeds 42-49) averaged; the detector reads the error of the averaged forecast.
  threshold  quantile q of the 28-day rolling mean daily MAPE on 2014 of the same 8-network model
             fitted on 2010-2013 (39 epochs). q = 0.95 main, 0.90 / 0.99 sensitivity.
  rules      signal at the end of day D -> refit on the four years up to D, used from D+1;
             at most 6 retrains, at least 180 days apart. The 2010-2014 fit is the frozen backtest's.
Fits are cached by training-window end, so thresholds that retrain on the same day share them.

    python -m experiments.demand.drift_retrain.adapt_aligned
"""
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from experiments.demand import ROOT
from experiments.demand.backtest.formal_backtest import neural_refit
from experiments.demand.drift_retrain.adapt_exp2 import FIRST, LAST, MAX_RETRAINS, MIN_GAP_DAYS, WINDOW, daily_mape
from harness import dayahead

CONFIG = dict(window=480, width=128, weather=True, lr=0.001, holidays=True, solar=True)
EPOCHS, SEEDS = 39, list(range(42, 50))
FROZEN = ROOT / "results/demand/solar_backtest_clean/solar"
OUT = ROOT / "results/demand/adaptation_aligned/nbeats"
DATA = ROOT / "data/nem_weather_halfhourly_2010_2026.csv"
_DF = None


def _fit(args):
    global _DF
    if _DF is None:
        _DF = dayahead.load_dataset(DATA)
    seed, start, end, eval_end, folder = args
    folder.mkdir(parents=True, exist_ok=True)
    return neural_refit("nbeats", CONFIG, EPOCHS, _DF, start, end, eval_end, folder, seed=seed)


def ensemble(pool, start, end, eval_end, folders):
    preds = list(pool.map(_fit, [(s, start, end, eval_end, folders[s]) for s in SEEDS]))
    if not all(p.index.equals(preds[0].index) for p in preds):
        raise ValueError("Seed predictions are not aligned")
    return pd.concat(preds, axis=1).mean(axis=1)


def simulate(pool, df, q, calibration):
    threshold = float(calibration.rolling(WINDOW).mean().dropna().quantile(q))
    errors = deque(calibration.to_numpy()[-(WINDOW - 1):], maxlen=WINDOW)
    origin, retrains, segments, events = FIRST, 0, [], []
    while origin <= LAST:
        if origin == FIRST:
            start = pd.Timestamp("2010-01-01")
            folders = {s: FROZEN / f"seed_{s}/backtest/nbeats/2015" for s in SEEDS}
        else:
            start = origin - pd.DateOffset(years=4)
            folders = {s: OUT / "fits" / str(origin.date()) / f"seed_{s}" for s in SEEDS}
        pred = ensemble(pool, start, origin - pd.Timedelta(days=1), LAST, folders)
        daily = daily_mape(df.nsw_demand.loc[pred.index], pred)
        keep_until = LAST
        for day, error in daily.items():  # each day's error is read only after it is observed
            errors.append(error)
            rolling = float(np.mean(errors))
            effective = day + pd.Timedelta(days=1)
            if (rolling > threshold and (effective - origin).days >= MIN_GAP_DAYS
                    and retrains < MAX_RETRAINS and effective <= LAST):
                keep_until = day
                events.append(dict(signal_day=str(day.date()), effective=str(effective.date()),
                                   rolling_mape=rolling, threshold=threshold,
                                   train_start=str((effective - pd.DateOffset(years=4)).date()),
                                   train_end=str(day.date())))
                break
        segments.append(pred[dayahead.market_day(pred.index) <= keep_until])
        if keep_until == LAST:
            break
        origin, retrains = keep_until + pd.Timedelta(days=1), retrains + 1
    forecast = pd.concat(segments)
    days = dayahead.market_day(df.index)
    if not forecast.index.equals(df.index[(days >= FIRST) & (days <= LAST)]) or not np.isfinite(forecast).all():
        raise ValueError("Simulation does not cover every half-hour exactly once")
    return forecast, events, threshold


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = dayahead.load_dataset(DATA)
    with ProcessPoolExecutor(max_workers=4) as pool:
        cal = ensemble(pool, pd.Timestamp("2010-01-01"), pd.Timestamp("2013-12-31"), pd.Timestamp("2014-12-31"),
                       {s: OUT / "calibration_2010_2013" / f"seed_{s}" for s in SEEDS})
        calibration = daily_mape(df.nsw_demand.loc[cal.index], cal)
        calibration.rename("daily_mape").to_csv(OUT / "calibration_2014_daily_mape.csv")
        print("calibration 2014 MAPE", round(dayahead.mape(df.nsw_demand.loc[cal.index], cal), 3), flush=True)
        summary, annual = [], []
        for q in (0.95, 0.90, 0.99):
            folder = OUT / f"error_drift_q{q:.2f}"
            folder.mkdir(exist_ok=True)
            forecast, events, threshold = simulate(pool, df, q, calibration)
            frame = pd.DataFrame(dict(actual=df.nsw_demand.loc[forecast.index], forecast=forecast))
            frame.index.name = "timestamp"
            frame.to_csv(folder / "predictions.csv.gz")
            pd.DataFrame(events, columns=["signal_day", "effective", "rolling_mape", "threshold", "train_start",
                                          "train_end"]).to_csv(folder / "retrains.csv", index=False)
            year = dayahead.market_day(frame.index).year
            row = dict(strategy=f"error-triggered q={q:.2f}", threshold=threshold, retrains=len(events),
                       last_retrain=events[-1]["effective"] if events else None)
            for label, mask in (("2015–2024", year < 2025), ("2025–2026.10", year >= 2025), ("overall", year >= 2015)):
                row[f"{label} mape"] = dayahead.mape(frame.actual[mask], frame.forecast[mask])
                row[f"{label} mae"] = dayahead.mae(frame.actual[mask], frame.forecast[mask])
            summary.append(row)
            annual += [dict(strategy=row["strategy"], year=y, mape=dayahead.mape(g.actual, g.forecast))
                       for y, g in frame.groupby(year)]
            print(row, flush=True)
    pd.DataFrame(summary).to_csv(OUT / "strategy_comparison.csv", index=False)
    pd.DataFrame(annual).to_csv(OUT / "strategy_annual.csv", index=False)
    (OUT / "protocol.json").write_text(json.dumps(dict(
        model="N-BEATSx exp2 + solar, 8 networks (seeds 42-49) averaged, 39 refit epochs", config=CONFIG,
        detector=f"rolling {WINDOW}-day mean daily MAPE of the averaged forecast > quantile q of its 2014 values",
        calibration="same 8-network model fitted on 2010-2013 (39 epochs), evaluated on 2014",
        quantiles=[0.95, 0.90, 0.99], main_quantile=0.95, max_retrains=MAX_RETRAINS, min_gap_days=MIN_GAP_DAYS,
        retrain_window="four years up to the signal day", initial_fit="frozen backtest 2010-2014 fits"), indent=2))


if __name__ == "__main__":
    main()
