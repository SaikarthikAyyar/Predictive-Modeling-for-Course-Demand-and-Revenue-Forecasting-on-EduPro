"""Step 6 - model training: the five models (Linear, Lasso, Ridge, Random Forest,
Gradient Boosting) with their tuning grids, each in one Pipeline with the
preprocessor, tuned by 5-fold cross-validation on the training rows only and saved
to models/. The models predict Jul-Dec enrollments; revenue is derived as
max(predicted enrollments, 0) x CoursePrice.

Verified in pipeline_notebooks/06_model_training.ipynb.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import Pipeline

from src.preprocessing import build_processor, FEATURES, RANDOM_STATE

TARGET = "h2_enrollments"
CV_FOLDS = 5
SCORING = "neg_root_mean_squared_error"
MODELS = {
    "Linear Regression": (LinearRegression(), {}),
    "Lasso": (Lasso(), {"model__alpha": [0.001,0.01, 0.1, 1]}),
    "Ridge": (Ridge(), {"model__alpha": [0.01, 0.1, 1, 10, 100]}),
    "Random Forest": (RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
                      {"model__max_depth": [None, 5, 10], "model__min_samples_leaf": [1,3,5]}),
    "Gradient Boosting": (GradientBoostingRegressor(random_state=RANDOM_STATE),
                          {"model__n_estimators": [50, 100, 200], "model__learning_rate": [0.02, 0.05, 0.1],
                           "model__max_depth": [2, 3]}),

}


def build_pipeline(model):
  return Pipeline([("preprocessor", build_processor()), ("model", model)])


def cross_validator():
  return KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def teach_parameters(model, grid, X, Y):
  training = GridSearchCV(build_pipeline(model), grid, cv=cross_validator(), scoring=SCORING)
  return training.fit(X, Y)


def train_models(train_data):
  X = train_data[FEATURES]
  Y = train_data[TARGET]
  findings = {}
  for name, (model, grid) in MODELS.items():
    findings[name] = teach_parameters(model, grid, X, Y)
  return findings


def cv_results(findings):
  results = []
  for name, find in findings.items():
    results.append({"model": name, "cv_rmse": round(-find.best_score_,3), "cv_params": find.best_params_})
  return pd.DataFrame(results).set_index("model").sort_values("cv_rmse")


def rmse(actual,predicted):
  return mean_squared_error(actual,predicted) ** 0.5


def model_file(name):
  return name.lower().replace(" ", "_") + ".joblib"


def save_models(findings,model_dir):
  Path(model_dir).mkdir(parents=True, exist_ok=True)
  paths = []
  for name, model in findings.items():
    joblib.dump(model.best_estimator_, f"{model_dir}/{model_file(name)}")
    paths.append(f"{model_dir}/{model_file(name)}")
  return paths
