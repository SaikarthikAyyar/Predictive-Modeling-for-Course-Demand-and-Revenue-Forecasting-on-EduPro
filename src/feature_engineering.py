"""Step 3 - feature engineering on the course x teacher offerings: course features
(price band, duration bucket, rating tier, level encoding), instructor features
(experience tier, teacher rating score, expertise match) and historical features
from the H1 (Jan-Jun) history.

The functions work on any frame with the needed columns, so the app runs the same
code on one user-entered row (history = 0 for a new course).

Verified in pipeline_notebooks/03_feature_engineering.ipynb.
"""
import numpy as np
import pandas as pd

PRICE_BINS = [-np.inf, 0, 150, 300, np.inf]
PRICE_LABELS = ["Free", "Low", "Medium", "High"]
DURATION_BINS = [0, 15, 30, np.inf]
DURATION_LABELS = ["Short", "Medium", "Long"]
RATING_BINS = [0, 2.5, 3.5, 5]
RATING_LABELS = ["Low", "Average", "High"]
EXPERIENCE_BINS = [0, 3, 8, np.inf]
EXPERIENCE_LABELS = ["Junior", "Mid", "Senior"]
LEVEL_ORDER = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}
HISTORY_MONTHS = 6


def add_course_features(df):
  new_df = df.copy()
  new_df["price_band"] = pd.cut(df["CoursePrice"], bins=PRICE_BINS, labels=PRICE_LABELS)
  new_df["duration_bucket"] = pd.cut(df["CourseDuration"], bins=DURATION_BINS, labels=DURATION_LABELS)
  new_df["rating_tier"] = pd.cut(df["CourseRating"], bins=RATING_BINS, labels=RATING_LABELS, include_lowest=True)
  new_df["course_complexity"] = df["CourseLevel"].map(LEVEL_ORDER)
  return new_df


def add_instructor_features(df):
  new_df = df.copy()
  new_df["experience_tier"] = pd.cut(df["YearsOfExperience"], bins=EXPERIENCE_BINS, labels=EXPERIENCE_LABELS)
  new_df["teacher_rating_score"] = df["TeacherRating"] / 5
  new_df["expertise_match_score"] = (df['CourseCategory'] == df['Expertise']).astype(int)
  return new_df


def add_history_features(df):
  new_df = df.copy()
  new_df["past_enrollments"] = df["h1_enrollments"]
  new_df["past_avg_monthly_revenue"] = df["h1_revenue"] / HISTORY_MONTHS
  new_df["revenue_per_enrollment"] = (df["h1_revenue"] / df["h1_enrollments"].replace(0, np.nan)).fillna(df['CoursePrice'])
  new_df["has_been_purchased"] = (df["h1_enrollments"] > 0).astype(int)
  return new_df


def build_features(offerings):
  new_course_features_df = add_course_features(offerings)
  new_instructor_features_df = add_instructor_features(new_course_features_df)
  feature_engineered_df = add_history_features(new_instructor_features_df)
  return feature_engineered_df
