"""Step 4 - exploratory data analysis: summary tables (monthly trend, category
comparison, teacher share, segment demand, target correlations) and the figures
saved to reports/figures for the paper. Descriptive only - nothing here is a model input.

Verified in pipeline_notebooks/04_eda.ipynb.
"""
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

from src.feature_engineering import PRICE_LABELS, RATING_LABELS, EXPERIENCE_LABELS, DURATION_LABELS

BAR_COLOR = "#257de0"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "#e6e6e6"
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
CATEGORY_ORDERS = {"price_band": PRICE_LABELS, "rating_tier": RATING_LABELS, "experience_tier": EXPERIENCE_LABELS, "duration_bucket": DURATION_LABELS}
SEGMENT_COLUMNS = ["experience_tier", "price_band", "course_complexity",
                   "rating_tier", "duration_bucket", "expertise_match_score"]
CORRELATION_FEATURES = ["past_enrollments", "past_avg_monthly_revenue", "YearsOfExperience",
                        "teacher_rating_score", "CoursePrice", "CourseDuration", "CourseRating",
                        "course_complexity", "expertise_match_score", "has_been_purchased"]
TARGETS = ["h2_enrollments", "h2_revenue"]
THOUSANDS = FuncFormatter(lambda value,position: f"{value / 1000:.0f}k")


def restore_category_order(features):
  new_df = features.copy()
  for column,label in CATEGORY_ORDERS.items():
    new_df[column] = pd.Categorical(features[column], ordered = True, categories = label)
  return new_df


def monthly_trend(merged):
  trend = merged.groupby(merged['TransactionDate'].dt.month).agg(
      enrollments = ("TransactionID", "count"), revenue = ("Amount", "sum")
  )
  trend.index = MONTH_LABELS
  return trend


def category_comparision(merged):
  comparision = merged.groupby('CourseCategory').agg(
      enrollments = ("TransactionID", "count"), revenue = ("Amount", "sum")
  ).sort_values("revenue")
  return comparision


def teacher_share(merged, top=10):
  share = merged['TeacherName'].value_counts(normalize = True) * 100
  return share.head(top).sort_values()


def segment_demand(features, column):
  demand = features.groupby(by = column, observed=True)['h2_enrollments'].agg(["mean", "count"])
  return demand


def target_correlations(features):
  correlations = pd.DataFrame({target: features[CORRELATION_FEATURES].corrwith(features[target]) for target in TARGETS})
  return correlations.sort_values("h2_enrollments")


def apply_style():
  plt.rcParams.update({
    "figure.dpi": 150, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.edgecolor": GRID_COLOR, "axes.labelcolor": MUTED_COLOR, "text.color": TEXT_COLOR,
    "xtick.color": MUTED_COLOR, "ytick.color": MUTED_COLOR, "axes.grid": True,
    "grid.color": GRID_COLOR, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
  })


def save_figure(fig, name, fig_dir):
  Path(fig_dir).mkdir(parents = True, exist_ok = True)
  path = Path(fig_dir) / f"{name}.png"
  fig.tight_layout()
  fig.savefig(path, bbox_inches = "tight")
  plt.close(fig)
  return path


def plot_monthly_trend(trend, figure_dir):
  fig, axes = plt.subplots(2, 1, figsize = (8,5), sharex=True)
  for ax, column in zip(axes, ["enrollments", "revenue"]):
    ax.plot(trend.index, trend[column], color = BAR_COLOR, linewidth = 2, marker = "o", markersize = 4)
    ax.set_ylim(0, trend[column].max() * 1.15)
    ax.set_title(f"Monthly {column} (2025)", loc = "left")
  axes[1].yaxis.set_major_formatter(THOUSANDS)
  return save_figure(fig, "01_monthly_trend", figure_dir)


def plot_category_comparision(comparision, figure_dir):
  fig, axes = plt.subplots(1, 2, figsize = (10,5), sharey = True)
  for ax, column in zip(axes, ["enrollments", "revenue"]):
    ax.barh(comparision.index, comparision[column], color = BAR_COLOR, height = 0.7)
    ax.set_title(f"{column.capitalize()} by category", loc = "left")
    ax.grid(axis = "y", visible = False)
  axes[1].xaxis.set_major_formatter(THOUSANDS)
  return save_figure(fig, "02_category_comparision", figure_dir)


def plot_teacher_share(share, figure_dir):
  fig, axes = plt.subplots(figsize=(7, 4.5))
  axes.barh(share.index, share.values, color = BAR_COLOR, height = 0.7)
  for name, value in share.items():
    axes.text(value + 0.4, name, f"{value:.1f}%", fontsize=8, va = "center")
  axes.set_title("Share of all enrollments - top 10 teachers", loc = "left")
  axes.set_xlabel("% of enrollments")
  axes.grid(axis = "y", visible = False)
  return save_figure(fig, "03_teacher_share", figure_dir)


def plot_segment_demand(features, figure_dir):
  fig, axes = plt.subplots(2, 3, figsize = (10,6), sharey=True)
  for axis, column in zip(axes.flat, SEGMENT_COLUMNS):
    demand = segment_demand(features, column)
    labels = [str(label) for label in demand.index]
    axis.bar(labels, demand["mean"], color = BAR_COLOR, width = 0.6)
    for label, value in zip(labels, demand["mean"]):
      axis.text(label, value + 0.3, f"{value:.1f}", fontsize=8, ha = "center")
    axis.set_title(column, loc = "left")
    axis.grid(axis="x", visible = False)
  axes[0,0].set_ylabel("Mean Jul-Dec enrollments")
  axes[1,0].set_ylabel("Mean Jul-Dec enrollments")
  return save_figure(fig, "04_segment_demand", figure_dir)


def plot_target_distribution(features, figure_dir):
  fig, axes = plt.subplots(figsize = (7,4))
  axes.hist(features["h2_enrollments"], bins = range(0, features["h2_enrollments"].max() + 2), color = BAR_COLOR, edgecolor = "white", linewidth=1)
  axes.set_title("Jul-Dec enrollments per course-teacher offering", loc = "left")
  axes.set_xlabel("Enrollments")
  axes.set_ylabel("Offerings")
  return save_figure(fig, "05_target_distribution", figure_dir)


def plot_history_vs_future(features, figure_dir):
  fig, axes = plt.subplots(figsize = (6, 5))
  axes.scatter(features["past_enrollments"], features["h2_enrollments"], s = 14, color = BAR_COLOR, alpha = 0.5)
  r = features["past_enrollments"].corr(features["h2_enrollments"])
  axes.set_title(f"Jan-Jun vs Jul-Dec enrollments (r = {r:.2f})", loc = "left")
  axes.set_xlabel("Jan-Jun enrollments (past enrollments)")
  axes.set_ylabel("Jul-Dec enrollments (target)")
  return save_figure(fig, "06_history_vs_future", figure_dir)


def plot_target_correlations(correlations, figure_dir):
  fig, axes = plt.subplots(1, 2, figsize = (10,4.5), sharey = True)
  for ax, column in zip(axes, TARGETS):
    ax.barh(correlations.index, correlations[column], color = BAR_COLOR, height = 0.7)
    ax.axvline(0, color = MUTED_COLOR, linewidth = 1)
    ax.set_xlim(-0.2,1)
    ax.set_title(f"Correlation with {column}", loc = "left")
    ax.grid(axis = "y", visible = False)
  return save_figure(fig, "07_target_correlations", figure_dir)
