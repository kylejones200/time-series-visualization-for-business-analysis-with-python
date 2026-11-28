from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.style.use(Path(__file__).resolve().parent.parent / "article.mplstyle")

np.random.seed(42)


@dataclass
class Config:
    csv_path: str = "2001-2025 Net_generation_United_States_all_sectors_monthly.csv"
    freq: str = "MS"


def load_series(cfg: Config) -> pd.Series:
    p = Path(cfg.csv_path)
    df = pd.read_csv(p, header=None, usecols=[0, 1], names=["date", "value"], sep=",")
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    s = df.dropna().sort_values("date").set_index("date")["value"].asfreq(cfg.freq)
    return s


def main(plot: bool = False):
    cfg = Config()
    s = load_series(cfg)
    yoy = s.pct_change(12) * 100.0
    yearly = s.resample("Y").mean()
    if plot:
        fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=False)
        ax[0].plot(s.index, s.values, label="EIA monthly")
        ax[0].legend()
        ax[1].bar(yearly.index.year, yearly.values, label="Yearly mean")
        ax[1].legend()
        ax[2].plot(yoy.index, yoy.values, color="tab:orange", label="YoY %")
        ax[2].axhline(0, color="k", lw=0.5)
        ax[2].legend()
        plt.savefig("eia_viz.png")


if __name__ == "__main__":
    main()
