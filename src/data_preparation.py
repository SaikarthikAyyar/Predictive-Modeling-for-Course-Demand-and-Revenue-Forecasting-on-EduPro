"""Step 2 - merge Courses, Transactions and Teachers; build course x teacher offerings
with H1 (Jan-Jun) history and H2 (Jul-Dec) targets; course, category and teacher summaries.

Verified in pipeline_notebooks/02_data_preparation.ipynb.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TEACHER_FIELDS = ["TeacherID", "TeacherName", "Expertise", "YearsOfExperience", "TeacherRating"]
RATING_COLUMNS = {"courses": "CourseRating", "teachers": "TeacherRating"}
HISTORY_LAST_MONTH = 6
SPARSE_MAX_ENROLLMENTS = 2
OFFERING_ATTRIBUTES = ["CourseName", "CourseCategory", "CourseType", "CourseLevel", "CoursePrice",
                       "CourseDuration", "CourseRating", "TeacherName", "Expertise", "YearsOfExperience", "TeacherRating"]


def fill_missing_ratings(data):
  data = {name: df.copy() for name, df in data.items()}
  filled_data = {}
  for sheet, column in RATING_COLUMNS.items():
    filled_data[column] = int(data[sheet][column].isna().sum())
    data[sheet][column] = data[sheet][column].fillna(data[sheet][column].median())
  return data, filled_data


def merge_sheets(data):
  merged = (data['transactions']
            .merge(data['courses'], on= "CourseID", how = "left", validate = "many_to_one")
            .merge(data['teachers'][TEACHER_FIELDS], on = "TeacherID", how = "left", validate = "many_to_one"))
  if len(merged) != len(data['transactions']):
    raise ValueError("The merge resulted in removal of some transactions")
  merged["Half"] = np.where(merged["TransactionDate"].dt.month <= HISTORY_LAST_MONTH, "H1", "H2")
  return merged


def build_offerings(merged):
  keys = ["CourseID","TeacherID"]
  enrollments = merged.pivot_table(index = keys, columns = "Half", values = "TransactionID", aggfunc = "count", fill_value= 0)
  revenue = merged.pivot_table(index = keys, columns = "Half", values = "Amount", aggfunc = "sum", fill_value = 0)
  history = pd.DataFrame({
      "h1_enrollments": enrollments["H1"],
      "h1_revenue": revenue["H1"],
      "h2_enrollments": enrollments["H2"],
      "h2_revenue": revenue["H2"],
  }).reset_index()
  attributes  = merged.drop_duplicates(keys)[keys + OFFERING_ATTRIBUTES]
  offerings = history.merge(attributes, on = keys, how = "left", validate = "one_to_one")
  offerings['total_enrollments'] = offerings['h1_enrollments'] + offerings['h2_enrollments']
  offerings['is_sparse'] = offerings['total_enrollments'] <= SPARSE_MAX_ENROLLMENTS

  return offerings.sort_values(keys).reset_index(drop = True)


def summarize(merged,by):
  summary = merged.groupby(by).agg(
      enrollments = ("TransactionID", "count"),
      revenue = ("Amount", "sum"),
      h1_enrollments = ("Half", lambda s: int((s == "H1").sum())),
      h2_enrollments = ("Half", lambda s: int((s == "H2").sum())),
  ).reset_index()
  return summary.sort_values("revenue", ascending = False).reset_index(drop = True)


def save_outputs(outputs, processed_dir):
  processed_dir = Path(processed_dir)
  processed_dir.mkdir(exist_ok=True, parents=True)
  for name,df in outputs.items():
    df.to_csv(processed_dir / f"{name}.csv", index = False)
  return sorted(p.name for p in processed_dir.glob("*.csv"))
