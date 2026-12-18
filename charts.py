"""Part C, Task 5: three chart functions. Each returns a matplotlib Figure and never saves a file.

Every title states the chart's finding with its number, so the tests can check that the title holds a digit.
"""
import matplotlib

matplotlib.use("Agg")                # draw off-screen: no window, no file

import matplotlib.pyplot as plt      # noqa: E402  (must come after matplotlib.use)
import seaborn as sns                # noqa: E402

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def closed_only(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    """Mean resolution hours of closed tickets in the four metro cities, as bars."""
    metro = closed_only(tickets)
    metro = metro[metro["city"].isin(METRO_CITIES)]
    means = metro.groupby("city")["resolution_hours"].mean().reindex(METRO_CITIES)
    slowest = means.idxmax()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color="#4C72B0")
    ax.set_ylim(bottom=0)            # bars must start at zero, or differences look bigger than they are
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s is slowest: %.1f h mean resolution vs %.1f h in %s"
                 % (slowest, means.max(), means.min(), means.idxmin()))
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution hours of closed tickets."""
    hours = closed_only(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(hours, bins=40, color="#55A868")
    ax.axvline(hours.median(), color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Closed tickets")
    ax.set_title("Right-skewed: median %.1f h, but mean %.1f h pulled up by a long tail"
                 % (hours.median(), hours.mean()))
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of outputs/subscriber_features.csv."""
    numeric = features.select_dtypes("number")
    corr = numeric.corr()
    with_churn = corr["churned"].drop(["churned", "retention_offer_declined"], errors="ignore")
    strongest = with_churn.abs().idxmax()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, ax=ax, cmap="RdBu_r", vmin=-1, vmax=1, center=0, annot=True, fmt=".2f",
                annot_kws={"size": 7}, cbar=True)
    ax.set_title("Strongest link with churn: %s (r = %.2f)" % (strongest, with_churn[strongest]))
    fig.tight_layout()
    return fig
