"""Generated from Jupyter notebook: Line Plot with Moving Average

Magics and shell lines are commented out. Run with a normal Python interpreter."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import timesmith as ts
from statsmodels.tsa.seasonal import seasonal_decompose

plt.style.use(Path(__file__).with_name("article.mplstyle"))


def plot_timeseries(data, title, xlabel, ylabel, figsize):
    """Plot each column of a DataFrame against its index on one axes."""
    fig, ax = plt.subplots(figsize=figsize)
    for column in data.columns:
        ax.plot(data.index, data[column], label=column)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.legend()
    return fig, ax


def plot_heatmap(data, title, xlabel, ylabel, figsize):
    """Plot a DataFrame as a heatmap with its column and index labels."""
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(data.values, aspect="auto")
    ax.set_xticks(range(len(data.columns)), data.columns)
    ax.set_yticks(range(len(data.index)), data.index)
    fig.colorbar(image, ax=ax)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    return fig, ax


def notebook_step_001() -> None:
    "\nThis dataset provides a simple time series to demonstrate different visualization methods.\nUses timesmith for the rolling-window feature and matplotlib for the plots.\n"
    np.random.seed(42)
    time = pd.date_range(start="2023-01-01", periods=100, freq="D")
    data = {
        "Date": time,
        "Value": 100
        + 2 * np.arange(100)
        + np.sin(np.linspace(0, 10, 100)) * 10
        + np.random.normal(0, 5, 100),
    }
    df = pd.DataFrame(data)
    df.set_index("Date", inplace=True)


def use_timesmith_s_rollingfeaturizer_to_calculate_m() -> None:
    rolling_feat = ts.RollingFeaturizer(windows=[7], functions=["mean"])
    rolling_features = rolling_feat.fit_transform(df[["Value"]])
    df["Moving_Avg"] = rolling_features["rolling_mean_7"]
    plot_df = pd.DataFrame(
        {"Original Data": df["Value"], "7-Day Moving Average": df["Moving_Avg"]},
        index=df.index,
    )
    plot_timeseries(
        plot_df,
        title="Time Series with Moving Average",
        xlabel="Date",
        ylabel="Value",
        figsize=(10, 6),
    )


def visualize_each_component() -> None:
    decomposed = seasonal_decompose(df["Value"], period=30, model="additive")
    decomp_df = pd.DataFrame(
        {
            "Trend": decomposed.trend,
            "Seasonal": decomposed.seasonal,
            "Residual": decomposed.resid,
        },
        index=df.index,
    )
    for component in ["Trend", "Seasonal", "Residual"]:
        plot_timeseries(
            decomp_df[[component]],
            title=f"{component} Component",
            xlabel="Date",
            ylabel=component,
            figsize=(10, 3),
        )


def prepare_data_for_heatmap() -> None:
    df_reset = df.reset_index()
    df_reset["Day_of_Week"] = df_reset["Date"].dt.day_name()
    df_reset["Month"] = df_reset["Date"].dt.month
    pivot_table = df_reset.pivot_table(
        values="Value", index="Day_of_Week", columns="Month", aggfunc="mean"
    )
    plot_heatmap(
        pivot_table,
        title="Heatmap of Daily Values",
        xlabel="Month",
        ylabel="Day of Week",
        figsize=(10, 6),
    )


def create_a_second_series() -> None:
    df["Value_2"] = df["Value"] + np.random.normal(loc=0, scale=10, size=len(df))
    multi_series_df = pd.DataFrame(
        {"Series 1": df["Value"], "Series 2": df["Value_2"]}, index=df.index
    )
    plot_timeseries(
        multi_series_df,
        title="Multiple Time Series Comparison",
        xlabel="Date",
        ylabel="Value",
        figsize=(10, 6),
    )


def notebook_step_006() -> None:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Value"], mode="lines", name="Value"))
    fig.add_annotation(
        x=df.index[50],
        y=df["Value"].iloc[50],
        text="Notable Point",
        showarrow=True,
        arrowhead=1,
    )
    fig.update_layout(
        title="Interactive Line Plot", xaxis_title="Date", yaxis_title="Value"
    )
    fig.show()


def dual_axis_plot_with_plotly() -> None:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Value"], name="Series 1", yaxis="y1"))
    fig.add_trace(go.Scatter(x=df.index, y=df["Value_2"], name="Series 2", yaxis="y2"))
    fig.update_layout(
        title="Dual Axis Plot",
        xaxis=dict(title="Date"),
        yaxis=dict(title="Series 1", side="left"),
        yaxis2=dict(title="Series 2", overlaying="y", side="right"),
    )
    fig.show()


def time_series_with_range_slider_for_interactive_zo() -> None:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Value"], mode="lines", name="Value"))
    fig.update_layout(
        title="Time Series with Range Slider",
        xaxis=dict(rangeslider=dict(visible=True), type="date"),
    )
    fig.show()


def main() -> None:
    notebook_step_001()
    use_timesmith_s_rollingfeaturizer_to_calculate_m()
    visualize_each_component()
    prepare_data_for_heatmap()
    create_a_second_series()
    notebook_step_006()
    dual_axis_plot_with_plotly()
    time_series_with_range_slider_for_interactive_zo()


if __name__ == "__main__":
    main()
