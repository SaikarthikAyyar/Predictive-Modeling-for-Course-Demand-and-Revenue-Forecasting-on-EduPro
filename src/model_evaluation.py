"""Step 7 - model evaluation: loads the five saved models, scores them on the test
rows (MAE, R2, RMSE for enrollments and revenue) next to a no-model reference,
backtests the best model over every offering, and sums the forecast by course and
by category. Three charts are saved to reports/figures.

Verified in pipeline_notebooks/07_model_evaluation.ipynb.
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_predict

from src.eda import BAR_COLOR, MUTED_COLOR, THOUSANDS, save_figure
from src.model_training import MODELS, TARGET, cross_validator, model_file, rmse
from src.preprocessing import FEATURES

PREDICTED_COLOR = "#f47230"
BEST_MODEL_FROM_GRID_CV_ON_TRAIN = "Random Forest"


def load_models(model_dir):
  return {name: joblib.load(Path(model_dir) / model_file(name)) for name in MODELS}


def predict_enrollments(model, data):
  return np.clip(model.predict(data[FEATURES]), 0, None)


def score(actual,predicted):
  return {'MAE': mean_absolute_error(actual,predicted), 'r2_score': r2_score(actual,predicted),
          'RMSE': rmse(actual,predicted)}


def score_models(models, data):
  predictions = {name: predict_enrollments(model,data) for name, model in models.items()}
  predictions["Same as last half"] = data["past_enrollments"]
  scores = []
  for name, enrollments in predictions.items():
    demand = score(data[TARGET], enrollments)
    revenue = score(data["h2_revenue"], enrollments * data["CoursePrice"])
    scores.append({"model": name, **{f"enrollments_{k}": v for k,v in demand.items()},
                   **{f"revenue_{k}": v for k,v in revenue.items()}})
  return pd.DataFrame(scores).set_index("model").sort_values("enrollments_RMSE")


def backtest_forecast(model, data):
  X = data[FEATURES]
  Y = data[TARGET]
  forecast = data.copy()
  prediction = cross_val_predict(clone(model), X, Y, cv=cross_validator())
  forecast["Predicted enrollments"] = np.clip(prediction, 0, None)
  forecast["Predicted revenue"] = forecast["Predicted enrollments"] * forecast["CoursePrice"]
  return forecast


def summarize_forecast(forecast, by):
  return forecast.groupby(by).agg(actual_enrollments=("h2_enrollments", "sum"),
                                  predicted_enrollments=("Predicted enrollments", "sum"),
                                  actual_revenue=("h2_revenue", "sum"),
                                  predicted_revenue=("Predicted revenue", "sum")).sort_values("actual_revenue", ascending=False)


def plot_model_scores(scores,figure_dir):
  fig, axes = plt.subplots(1,2,figsize=(10,3.8), sharey=True)
  ordered = scores.iloc[::-1]
  for axis, column, title in zip(axes, ["enrollments_RMSE", "revenue_RMSE"],
                                 ["Enrollments RMSE(test)", "Revenue RMSE(test)"]):
    axis.barh(ordered.index, ordered[column], color=BAR_COLOR, height=0.6)
    for name, value in ordered[column].items():
      axis.text(value, name, f"{value:.2f}" if value < 100 else
                f"{value:.0f}", va="center", fontsize=8)
    axis.set_title(title, loc="left")
    axis.set_xlim(0, ordered[column].max() * 1.15)
    axis.grid(axis="y", visible=False)
  return save_figure(fig, "08_model_scores", figure_dir)


def plot_actual_vs_predicted(actual, predicted, name, figure_dir):
  fig, axis = plt.subplots(figsize=(6,5))
  axis.scatter(actual, predicted, s=16, color=BAR_COLOR, alpha=0.5)
  limit = max(actual.max(), predicted.max()) * 1.05
  axis.plot([0, limit], [0, limit], color=MUTED_COLOR, linewidth=1, linestyle="--")
  axis.set_title(f"{name}:Actual vs Predicted enrollments on test data", loc="left")
  axis.set_xlabel("Actual Jul-Dec enrollments")
  axis.set_ylabel("Predicted Jul-Dec enrollments")
  return save_figure(fig, "09_actual_vs_predicted", figure_dir)


def plot_category_forecast(categories, figure_dir):
  ordered = categories.iloc[::-1]
  positions = np.arange(len(ordered))
  fig, axis = plt.subplots(figsize=(8,6))
  axis.barh(positions + 0.2, ordered["actual_revenue"], color=BAR_COLOR, height=0.36, label="actual")
  axis.barh(positions - 0.2, ordered["predicted_revenue"], color=PREDICTED_COLOR,
            height = 0.36, label="predicted")
  axis.set_yticks(positions)
  axis.set_yticklabels(ordered.index)
  axis.xaxis.set_major_formatter(THOUSANDS)
  axis.set_title("Jul-Dec revenue by category", loc="left")
  axis.grid(axis="y", visible=False)
  axis.legend(frameon=False, loc="lower right")
  return save_figure(fig, "10_category_forecast", figure_dir)
