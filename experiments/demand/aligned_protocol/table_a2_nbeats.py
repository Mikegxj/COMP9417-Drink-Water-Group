"""Table A2, N-BEATSx row: midday / evening bias and MAPE of the frozen 8-network N-BEATSx ensemble.

Forecast = mean of the eight frozen radiation networks (seeds 42-49, results/demand/solar_backtest_clean/solar),
the same ensemble as Table 3 (overall 5.73% / 397 MW, checked below).
Periods use the interval start time (AEST): midday 10:00-14:30, evening 17:00-20:30 (inclusive).
Bias = mean signed percentage error, 100 * (forecast - actual) / actual; positive = overprediction.
Years follow the market day (interval start date).

    python -m experiments.demand.aligned_protocol.table_a2_nbeats            # writes the table
    python -m experiments.demand.aligned_protocol.table_a2_nbeats --export   # also writes the ensemble forecast
"""
import argparse

import numpy as np
import pandas as pd

from experiments.demand import ROOT
from harness import dayahead

SRC = ROOT / "results/demand/solar_backtest_clean/solar"
OUT = ROOT / "results/demand/aligned_protocol/report"
SEEDS = range(42, 50)


def ensemble(strategy="frozen"):
    frames = [pd.read_csv(SRC / f"seed_{s}/backtest/nbeats/{strategy}_predictions.csv.gz",
                          index_col="timestamp", parse_dates=True) for s in SEEDS]
    if not all(f.index.equals(frames[0].index) and f.actual.equals(frames[0].actual) for f in frames):
        raise ValueError("Seed predictions are not aligned")
    return frames[0][["actual"]].assign(forecast=pd.concat([f.forecast for f in frames], axis=1).mean(axis=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true",
                        help="write the half-hourly 8-network mean forecasts (frozen and periodic) as csv.gz")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    frame = ensemble("frozen")
    overall = dayahead.mape(frame.actual, frame.forecast), dayahead.mae(frame.actual, frame.forecast)
    if abs(overall[0] - 5.728) > 0.005:
        raise ValueError(f"Ensemble does not reproduce Table 3: {overall}")

    start = frame.index - pd.Timedelta(minutes=30)
    hour = start.hour + start.minute / 60
    year = dayahead.market_day(frame.index).year
    pe = 100 * (frame.forecast - frame.actual) / frame.actual
    masks = {"midday": (hour >= 10) & (hour <= 14.5), "evening": (hour >= 17) & (hour <= 20.5)}
    years = {"2015–2016": (year >= 2015) & (year <= 2016), "2025–2026": year >= 2025}

    row = {"Forecast": "Frozen N-BEATSx (8-network radiation ensemble)"}
    for p, m in masks.items():
        for label, y in years.items():
            sel = np.asarray(m & y)
            row[f"{p} bias {label} (%)"] = pe[sel].mean()
            row[f"{p} MAPE {label} (%)"] = pe[sel].abs().mean()
            row[f"{p} n {label}"] = int(sel.sum())
    table = pd.DataFrame([row])
    table.to_csv(OUT / "table_a2_nbeats.csv", index=False)
    print(f"Check vs Table 3: overall MAPE {overall[0]:.3f}%, MAE {overall[1]:.1f} MW")
    print(table.T.to_string(header=False))

    if args.export:
        for strategy in ("frozen", "periodic"):
            path = OUT / f"nbeats_8net_{strategy}_predictions.csv.gz"
            ensemble(strategy).to_csv(path, float_format="%.3f")
            print("wrote", path)


if __name__ == "__main__":
    main()
