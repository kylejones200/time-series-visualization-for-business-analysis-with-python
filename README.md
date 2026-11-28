# Time Series Visualization for Business Analysis with Python

This project demonstrates time series visualization techniques for business analysis.

## Business context

Time series visualization helps us see data patterns, trends, seasonality, and anomalies. By visualizing time series data, we can gain valuable insights that guide modeling choices, such as whether to include seasonal adjustments, trends, or frequency resampling.

<figcaption>Photo by <a class="markup--anchor markup--figure-anchor" rel="photo-creator noopener" target="_blank">Chinh Le Duc</a> on <a class="markup--anchor markup--figure-anchor"

This article explores techniques for visualizing time series using Python libraries like matplotlib, pandas, and seaborn, with a focus on resampling to change observation frequencies.

## Article

Medium article: [Time Series Visualization for Business Analysis with Python](https://medium.com/@kylejones_47003/time-series-visualization-for-business-analysis-with-python-5df695543d4a)

## Project Structure

```
.
├── README.md
├── article.md                    # The article as published
├── 2024-12-18_Time-Series-Visualization-for-Business-Analysis-with-Python-5df695543d4a.py  # Article code
├── visualization.ipynb           # Notebooks (+ .py exports): visualization, plotly,
├── plotly.ipynb                  #   animation plots, US power outage map
├── ts_viz_animations/            # Animation classes split from the notebooks
├── polars_duckdb/                # Polars + DuckDB version (main.py, core.py)
├── config.yaml                   # Settings for the Polars + DuckDB version
├── article.mplstyle              # Shared matplotlib style
├── pyproject.toml / uv.lock / requirements.txt
└── tests/                        # Smoke tests
```

## Quick start

```bash
uv sync
uv run python polars_duckdb/main.py --output-dir images
```

The notebooks run with `uv run --with jupyter jupyter lab`. Plotting code loads `article.mplstyle` for a
consistent figure style.

## Configuration

`config.yaml` sets the inputs for `polars_duckdb/main.py`:
- Data source or synthetic generation
- Visualization options (time_series, seasonal_decomposition)
- Seasonal period for decomposition
- Output settings

## Visualization Types

### Time Series Plot
- Basic line plot of time series
- Clean, minimalist design

### Multiple Series
- Compare multiple time series
- Useful for business metrics

### Seasonal Decomposition
- Trend, seasonal, and residual components
- Helps understand patterns

## Caveats

- By default, generates synthetic business data.
- Seasonal period should match data frequency.
- Visualizations are optimized for business reporting.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).