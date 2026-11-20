"""TFT, TCN and LSTM under the MLP-aligned protocol, with the holiday flags (exp2).

The earlier TFT/TCN/LSTM Stage 1 numbers chose the best epoch on 2014 itself, and TCN/LSTM never had the
holiday flags, so they were not comparable with the MLP and N-BEATSx. This re-runs them with the same
procedure as clean_stage1.py (N-BEATSx):

  stage1   per seed: train 2010-2012, early-stop on 2013 (cap 160, 320 if not stopped, patience 20)
           -> best epoch E; refit 2010-2013 for E epochs with the same seed; predict 2014 (report only).
  backtest per seed: frozen = 2010-2014 fit; periodic = refits at the start of 2017/19/21/23/25 on the
           previous four years. Epochs = median inner best epoch over seeds 42-44.

Architecture configurations stay at the Stage 1 search choices (results/demand/formal_report/selection.csv);
only the holiday flags are added.

    python -m experiments.demand.aligned_protocol.aligned_neural stage1 --model tft --seed 42
    python -m experiments.demand.aligned_protocol.aligned_neural backtest --model tft --seed 42 [--frozen-only]
    python -m experiments.demand.aligned_protocol.aligned_neural summarize
"""
import argparse
import json

import numpy as np
import pandas as pd

from experiments.demand import ROOT
from experiments.demand.backtest.formal_backtest import neural_refit, run_model
from experiments.demand.config_search.tune_demand import neural_trial
from harness import dayahead
from src.demand.neural import DailyWindows

OUTPUT = ROOT / "results/demand/aligned_protocol"
DATA = ROOT / "data/nem_weather_halfhourly_2010_2026.csv"
SEEDS = [42, 43, 44]
CONFIGS = {  # Stage 1 search choices + holiday flags
    "tft": dict(window=336, width=32, weather=True, lr=0.002, holidays=True),
    "tcn": dict(window=480, width=32, weather=True, lr=0.001, holidays=True),
    "lstm": dict(window=336, width=32, weather=True, lr=0.002, holidays=True),
}
PERIODS = {"2015–2024": lambda y: y < 2025, "2025–2026.10": lambda y: y >= 2025, "overall": lambda y: y >= 2015}


def stage1(model, seed):
    config = CONFIGS[model]
    folder = OUTPUT / "stage1" / model / f"seed_{seed}"
    if (folder / "summary.json").exists():
        print("done", folder)
        return
    df = dayahead.load_dataset(DATA)
    days = dayahead.market_day(df.index)
    inner = DailyWindows(df.loc[days.year <= 2013], config, pd.Timestamp("2010-01-01"),
                         pd.Timestamp("2012-12-31"), pd.Timestamp("2013-12-31"))
    report = neural_trial(model, config, inner, seed, folder / "inner", 160)
    if report["stop_reason"] == "budget":
        report = neural_trial(model, config, inner, seed, folder / "inner", 320)
    epochs = report["best_epoch"]
    (folder / "refit").mkdir(parents=True, exist_ok=True)
    pred = neural_refit(model, config, epochs, df.loc[days.year <= 2014], pd.Timestamp("2010-01-01"),
                        pd.Timestamp("2013-12-31"), pd.Timestamp("2014-12-31"), folder / "refit", seed=seed)
    frame = pd.DataFrame(dict(actual=df.nsw_demand.loc[pred.index], forecast=pred))
    frame.index.name = "timestamp"
    if len(frame) != 365 * 48 or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Unexpected 2014 predictions")
    frame.to_csv(folder / "predictions_2014.csv.gz")
    summary = dict(model=model, seed=seed, config=config, inner_best_epoch=epochs, inner_2013_mape=report["mape"],
                   inner_stop_reason=report["stop_reason"],
                   mape_2014=dayahead.mape(frame.actual, frame.forecast),
                   mae_2014=dayahead.mae(frame.actual, frame.forecast))
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


def refit_epochs(model):
    epochs = [json.loads((OUTPUT / "stage1" / model / f"seed_{s}/summary.json").read_text())["inner_best_epoch"]
              for s in SEEDS]
    return int(np.median(epochs))


def backtest(model, seed, frozen_only):
    root = OUTPUT / "backtest_runs" / model / f"seed_{seed}"
    (root / model).mkdir(parents=True, exist_ok=True)
    selected = dict(model=model, config=CONFIGS[model], refit_epochs=refit_epochs(model), refit_seed=seed,
                    device="cpu")
    if frozen_only:
        selected["frozen_only"] = True
    (root / model / "selected.json").write_text(json.dumps(selected, indent=2))
    run_model(model, dayahead.load_dataset(DATA), root)


def summarize():
    rows = []
    for model in CONFIGS:
        frames = []
        for seed in SEEDS:
            path = OUTPUT / "stage1" / model / f"seed_{seed}/summary.json"
            if path.exists():
                rows.append(json.loads(path.read_text()))
                frames.append(pd.read_csv(path.parent / "predictions_2014.csv.gz", index_col=0, parse_dates=True))
        if len(frames) == len(SEEDS):
            mean = frames[0].forecast * 0 + pd.concat([f.forecast for f in frames], axis=1).mean(axis=1)
            rows.append(dict(model=model, seed="mean_forecast", mape_2014=dayahead.mape(frames[0].actual, mean),
                             mae_2014=dayahead.mae(frames[0].actual, mean)))
    stage = pd.DataFrame(rows)
    stage.to_csv(OUTPUT / "stage1.csv", index=False)
    print(stage.drop(columns="config", errors="ignore").round(3).to_string(index=False))
    records = []
    for model in CONFIGS:
        for strategy in ("frozen", "periodic"):
            frames = {}
            for seed in SEEDS:
                path = OUTPUT / "backtest_runs" / model / f"seed_{seed}/backtest/{model}/{strategy}_predictions.csv.gz"
                if path.exists():
                    frames[seed] = pd.read_csv(path, index_col="timestamp", parse_dates=True)
            if not frames:
                continue
            if len(frames) == len(SEEDS):
                first = next(iter(frames.values()))
                if not all(f.index.equals(first.index) for f in frames.values()):
                    raise ValueError("Seed predictions are not aligned")
                frames["mean_forecast"] = first[["actual"]].assign(
                    forecast=pd.concat([f.forecast for f in list(frames.values())], axis=1).mean(axis=1))
            for seed, frame in frames.items():
                year = dayahead.market_day(frame.index).year
                for label, rule in PERIODS.items():
                    sub = frame[rule(year)]
                    records.append(dict(model=model, strategy=strategy, seed=seed, period=label,
                                        mape=dayahead.mape(sub.actual, sub.forecast),
                                        mae=dayahead.mae(sub.actual, sub.forecast)))
                if seed == "mean_forecast" or len(frames) == 1:
                    frame.to_csv(OUTPUT / f"{model}_{strategy}_{'mean' if seed == 'mean_forecast' else seed}.csv.gz")
    if records:
        table = pd.DataFrame(records)
        table.to_csv(OUTPUT / "backtest.csv", index=False)
        print(table.pivot_table(index=["model", "strategy", "seed"], columns="period", values="mape",
                                aggfunc="first").round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["stage1", "backtest", "summarize"])
    parser.add_argument("--model", choices=list(CONFIGS))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--frozen-only", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.step == "stage1":
        stage1(args.model, args.seed)
    elif args.step == "backtest":
        backtest(args.model, args.seed, args.frozen_only)
    else:
        summarize()
