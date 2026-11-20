"""Report tables and figures for the six demand models, all under the MLP-aligned protocol.

Sources (per-half-hour predictions, all with the three holiday flags):
  GAM, LightGBM  results/demand/holiday_ablation (2014), results/demand/formal_exp2 (2015-2026)
  N-BEATSx       results/demand/clean_stage1/exp2 (2014), results/demand/solar_backtest_clean/exp2 (2015-2026)
  N-BEATSx final results/demand/clean_stage1/solar, results/demand/solar_backtest_clean/solar (8 seeds, averaged)
  TFT, TCN, LSTM results/demand/aligned_protocol (aligned_neural.py)
Neural rows are single networks: mean and standard deviation over seeds 42-44.

    python -m experiments.demand.aligned_protocol.report_tables
"""
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "nsw_mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.demand import ROOT
from harness import dayahead

R = ROOT / "results/demand"
OUT = R / "aligned_protocol/report"
SEEDS = [42, 43, 44]
NAMES = {"gam": "GAM", "lightgbm": "LightGBM", "nbeats": "N-BEATSx", "tft": "TFT", "tcn": "TCN", "lstm": "LSTM"}
PERIODS = {"2015–2024": lambda y: y < 2025, "2025–Oct 2026": lambda y: y >= 2025, "2015–Oct 2026": lambda y: y >= 2015}


def read(path, column="forecast"):
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    return frame[column]


def stage1_runs():
    """{model: list of 2014 forecast series}."""
    abl = pd.read_csv(R / "holiday_ablation/predictions_2014.csv.gz", index_col=0, parse_dates=True)
    runs = {"gam": [abl.gam_exp2], "lightgbm": [abl.lightgbm_exp2],
            "nbeats": [read(R / f"clean_stage1/exp2/seed_{s}/predictions_2014.csv.gz") for s in SEEDS]}
    for m in ("tft", "tcn", "lstm"):
        runs[m] = [read(R / f"aligned_protocol/stage1/{m}/seed_{s}/predictions_2014.csv.gz") for s in SEEDS]
    final = [read(R / f"clean_stage1/solar/seed_{s}/predictions_2014.csv.gz") for s in range(42, 50)]
    return runs, final, abl.actual


def backtest_runs(strategy):
    runs = {m: [read(R / f"formal_exp2/backtest/{m}/{strategy}_predictions.csv.gz")] for m in ("gam", "lightgbm")}
    runs["nbeats"] = [read(R / f"solar_backtest_clean/exp2/seed_{s}/backtest/nbeats/{strategy}_predictions.csv.gz")
                      for s in SEEDS]
    for m in ("tft", "tcn", "lstm"):
        paths = [R / f"aligned_protocol/backtest_runs/{m}/seed_{s}/backtest/{m}/{strategy}_predictions.csv.gz"
                 for s in SEEDS]
        if all(p.exists() for p in paths):
            runs[m] = [read(p) for p in paths]
    final = [read(R / f"solar_backtest_clean/solar/seed_{s}/backtest/nbeats/{strategy}_predictions.csv.gz")
             for s in range(42, 50)]
    return runs, final


def baselines(index, demand):
    return {"Same half-hour yesterday": demand.shift(48).loc[index],
            "Same half-hour last week": demand.shift(48 * 7).loc[index]}


def scores(actual, forecasts, mask=slice(None)):
    m = np.array([dayahead.mape(actual[mask], f[mask]) for f in forecasts])
    a = np.array([dayahead.mae(actual[mask], f[mask]) for f in forecasts])
    return m.mean(), (m.std(ddof=1) if len(m) > 1 else np.nan), a.mean()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = dayahead.load_dataset(ROOT / "data/nem_weather_halfhourly_2010_2026.csv")
    demand = df.nsw_demand

    # Stage 1 (2014)
    runs, final, actual = stage1_runs()
    rows = []
    for m, forecasts in runs.items():
        for f in forecasts:
            if not f.index.equals(actual.index):
                raise ValueError(f"{m} 2014 index mismatch")
        mape, sd, mae = scores(actual, forecasts)
        rows.append(dict(model=NAMES[m], mape=mape, sd=sd, mae=mae))
    ens = pd.concat(final, axis=1).mean(axis=1)
    rows.append(dict(model="N-BEATSx final (solar, 8-network average)", mape=dayahead.mape(actual, ens), sd=np.nan,
                     mae=dayahead.mae(actual, ens)))
    for name, f in baselines(actual.index, demand).items():
        rows.append(dict(model=name, mape=dayahead.mape(actual, f), sd=np.nan, mae=dayahead.mae(actual, f)))
    stage1 = pd.DataFrame(rows)
    stage1.to_csv(OUT / "stage1_2014.csv", index=False)
    print(stage1.round(3).to_string(index=False))

    # Stage 2
    annual = []
    for strategy in ("frozen", "periodic"):
        runs, final = backtest_runs(strategy)
        index = runs["gam"][0].index
        act = demand.loc[index]
        year = dayahead.market_day(index).year
        table = dict(runs)
        table["final"] = [pd.concat(final, axis=1).mean(axis=1)]
        rows = []
        for m, forecasts in table.items():
            for f in forecasts:
                if not f.index.equals(index):
                    raise ValueError(f"{m} {strategy} index mismatch")
            label = NAMES.get(m, "N-BEATSx final (solar, 8-network average)")
            row = dict(model=label)
            for p, rule in PERIODS.items():
                mape, sd, mae = scores(act, forecasts, rule(year))
                row.update({f"{p} MAPE": mape, f"{p} sd": sd, f"{p} MAE": mae})
            rows.append(row)
            for y in sorted(set(year)):
                annual.append(dict(strategy=strategy, model=label, year=y,
                                   mape=np.mean([dayahead.mape(act[year == y], f[year == y]) for f in forecasts])))
        if strategy == "frozen":
            for name, f in baselines(index, demand).items():
                row = dict(model=name)
                for p, rule in PERIODS.items():
                    mask = rule(year)
                    row.update({f"{p} MAPE": dayahead.mape(act[mask], f[mask]), f"{p} MAE": dayahead.mae(act[mask], f[mask])})
                rows.append(row)
                for y in sorted(set(year)):
                    annual.append(dict(strategy="baseline", model=name, year=y,
                                       mape=dayahead.mape(act[year == y], f[year == y])))
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / f"stage2_{strategy}.csv", index=False)
        print(strategy)
        print(frame.round(3).to_string(index=False))
    annual = pd.DataFrame(annual)
    annual.to_csv(OUT / "annual.csv", index=False)

    # Figure: frozen annual MAPE of the six models and both baselines
    colors = {"GAM": "#1b9e77", "LightGBM": "#d95f02", "N-BEATSx": "#7570b3", "TFT": "#e7298a", "TCN": "#66a61e",
              "LSTM": "#e6ab02"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    ax = axes[0]
    frozen = annual[annual.strategy == "frozen"]
    for name, color in colors.items():
        sub = frozen[frozen.model == name]
        ax.plot(sub.year, sub.mape, marker="o", ms=3, color=color, label=name)
    for name, style in (("Same half-hour yesterday", "--"), ("Same half-hour last week", ":")):
        sub = annual[annual.model == name]
        ax.plot(sub.year, sub.mape, style, color="black", label=name.replace("Same half-hour ", "Baseline: "))
    ax.set_title("(a) Frozen models (fitted on 2010–2014)")
    ax.set_xlabel("Year")
    ax.set_ylabel("MAPE (%)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=.3)
    ax = axes[1]
    periodic = annual[annual.strategy == "periodic"]
    for name, color in colors.items():
        sub = periodic[periodic.model == name]
        if len(sub):
            ax.plot(sub.year, sub.mape, marker="o", ms=3, color=color, label=name)
    sub = periodic[periodic.model.str.startswith("N-BEATSx final")]
    ax.plot(sub.year, sub.mape, marker="s", ms=3, color="black", label="N-BEATSx final (+solar, 8 networks)")
    for y in (2017, 2019, 2021, 2023, 2025):
        ax.axvline(y - .5, color="grey", lw=.6, alpha=.5)
    ax.set_title("(b) Periodic retraining (4-year window)")
    ax.set_xlabel("Year")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_annual_mape.png", dpi=200)
    adaptation_figure()
    print("figures saved")


def adaptation_figure():
    """(a) Final N-BEATSx (solar, 8-network average): frozen, periodic and error-triggered retraining by year,
    with retraining dates; (b) yearly MAPE change from adding solar radiation (periodic, 3-seed mean)."""
    base = R / "adaptation_aligned/nbeats"
    triggered = pd.read_csv(base / "strategy_annual.csv").pivot(index="year", columns="strategy", values="mape")
    annual = pd.DataFrame(index=triggered.index)
    for strategy in ("frozen", "periodic"):
        forecast = pd.concat([read(R / f"solar_backtest_clean/solar/seed_{s}/backtest/nbeats/{strategy}_predictions.csv.gz")
                              for s in range(42, 50)], axis=1).mean(axis=1)
        frame = pd.read_csv(R / f"solar_backtest_clean/solar/seed_42/backtest/nbeats/{strategy}_predictions.csv.gz",
                            index_col=0, parse_dates=True)[["actual"]].assign(forecast=forecast)
        year = dayahead.market_day(frame.index).year
        annual[strategy] = [dayahead.mape(g.actual, g.forecast) for _, g in frame.groupby(year)]
    for column in triggered:
        annual[column] = triggered[column]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    styles = {"frozen": ("Frozen", "#999999", "-"), "periodic": ("Periodic (every 2 years)", "black", "-"),
              "error-triggered q=0.95": ("Error-triggered, q = 0.95", "#d95f02", "--"),
              "error-triggered q=0.99": ("Error-triggered, q = 0.99", "#7570b3", "--")}
    for column, (label, color, style) in styles.items():
        ax.plot(annual.index, annual[column], style, marker="o", ms=3, color=color, label=label)
    for q, color in (("0.95", "#d95f02"), ("0.99", "#7570b3")):
        dates = pd.to_datetime(pd.read_csv(base / f"error_drift_q{q}/retrains.csv").effective)
        position = dates.dt.year + (dates.dt.dayofyear - 1) / 365.25 - .5
        ax.plot(position, np.full(len(dates), 1.3 if q == "0.95" else 1.0), "|", ms=8, mew=2, color=color)
    ax.set_title("(a) Final N-BEATSx: retraining strategies")
    ax.set_xlabel("Year")
    ax.set_ylabel("MAPE (%)")
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    ax = axes[1]
    solar = pd.read_csv(R / "solar_backtest_clean/annual.csv")
    p = solar[solar.strategy == "periodic"].pivot_table(index="year", columns="variant", values="mape")
    f = solar[solar.strategy == "frozen"].pivot_table(index="year", columns="variant", values="mape")
    width = .4
    ax.bar(p.index - width / 2, p.solar - p.exp2, width, color="#1b9e77", label="Periodic retraining")
    ax.bar(f.index + width / 2, f.solar - f.exp2, width, color="#bbbbbb", label="Frozen (2010–2014 fit)")
    ax.axhline(0, color="black", lw=.8)
    ax.set_title("(b) Change in N-BEATSx MAPE from adding solar radiation")
    ax.set_xlabel("Year")
    ax.set_ylabel("MAPE difference (pp)")
    ax.legend(fontsize=7)
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "fig_adaptation_solar.png", dpi=200)


if __name__ == "__main__":
    main()
