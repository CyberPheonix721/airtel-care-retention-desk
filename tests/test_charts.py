"""Part C, Task 5: assertions on the properties of the three charts (no picture is ever saved).

Run from the repository root:  pytest -q tests/test_charts.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist  # noqa: E402


def tickets():
    return pd.read_csv("data/clean/tickets.csv")


def features():
    return pd.read_csv("outputs/subscriber_features.csv")


def test_city_bar_title_has_a_digit():
    fig = chart_city_bar(tickets())
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)


def test_city_bar_starts_at_zero_and_has_no_legend():
    fig = chart_city_bar(tickets())
    ax = fig.axes[0]
    assert ax.get_ylim()[0] == 0
    assert ax.get_legend() is None
    plt.close(fig)


def test_histogram_title_has_a_digit():
    fig = chart_resolution_hist(tickets())
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)


def test_histogram_has_more_than_five_bars():
    fig = chart_resolution_hist(tickets())
    ax = fig.axes[0]
    assert len(ax.patches) > 5
    plt.close(fig)


def test_heatmap_title_has_a_digit():
    fig = chart_corr_heatmap(features())
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)
