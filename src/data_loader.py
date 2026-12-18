"""Step 1 - load and validate the Courses, Teachers and Transactions sheets.

Verified in pipeline_notebooks/01_data_loader.ipynb.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SHEETS = ["courses","teachers","transactions"]

EXPECTED_COLUMNS = {
    "courses": ["CourseID", "CourseName", "CourseCategory", "CourseType",
                "CourseLevel", "CoursePrice", "CourseDuration", "CourseRating"],
    "teachers": ["TeacherID", "TeacherName", "Age", "Gender", "Expertise",
                 "YearsOfExperience", "TeacherRating"],
    "transactions": ["TransactionID", "UserID", "CourseID", "TransactionDate",
                     "Amount", "PaymentMethod", "TeacherID"],
}

NUMERIC_COLUMNS = {
    "courses": ["CoursePrice", "CourseDuration", "CourseRating"],
    "teachers": ["YearsOfExperience", "TeacherRating"],
    "transactions": ["Amount"],
}

ID_COLUMNS = {
    "courses": ["CourseID"],
    "teachers": ["TeacherID"],
    "transactions": ["TransactionID"],
}


def verify_checksums(raw_dir):
  raw_dir = Path(raw_dir)
  results = {}
  for line in (raw_dir / "CHECKSUMS.sha256").read_text().splitlines():
    checksum, filename = line.split()
    filename = filename.lstrip("*")
    path = raw_dir / filename
    if not path.exists():
      results[filename] = "missing"
      continue
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    results[filename] = actual == checksum
  changed = [name for name, ok in results.items() if not ok]
  if changed:
      raise ValueError(f"Raw files differ from the backup: {changed}")
  return results


def load_raw(raw_dir):
  raw_dir = Path(raw_dir)
  data = {name: pd.read_csv(raw_dir / f"{name}.csv") for name in SHEETS}
  data["transactions"]["TransactionDate"] = pd.to_datetime(data["transactions"]["TransactionDate"], format="%d/%m/%Y")
  return data


def validate(data):
  rows = []
  for name, df in data.items():
    missing_cols = set(EXPECTED_COLUMNS[name]) - set(df.columns)
    if missing_cols:
      raise ValueError(f"Sheet '{name}' is missing columns: {missing_cols}")

    # Check if any specified numeric column is not of a numeric data type
    not_numeric = [c for c in NUMERIC_COLUMNS[name] if not np.issubdtype(df[c].dtype, np.number)]
    if not_numeric:
      raise ValueError(f"Sheet '{name}' has non-numeric columns: {not_numeric}")

    rows.append({
        "sheet": name,
        "rows": len(df),
        "cols": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicated_rows": int(df.duplicated().sum()),
        "not_numeric": not_numeric,
        "duplicated_ids": int(df[ID_COLUMNS[name]].duplicated().sum()),
    })
  return pd.DataFrame(rows)


def check_integrity(data):
  transactions, courses, teachers = data["transactions"], data["courses"], data["teachers"]
  priced = transactions.merge(courses[["CourseID", "CoursePrice"]], on="CourseID")
  return {
      "unknown_course_ids": set(transactions["CourseID"]) - set(courses["CourseID"]),
      "unknown_teacher_ids": set(transactions["TeacherID"]) - set(teachers["TeacherID"]),
      "rows_lost_in_merge": len(transactions) - len(priced),
      "amount_not_matching_price": int(((priced["Amount"] - priced["CoursePrice"]).abs() > 0.01).sum()),
      "free_courses_with_price": courses[(courses["CourseType"] == "Free") & (courses["CoursePrice"] > 0)].shape[0],
      "first_date": transactions["TransactionDate"].min(),
      "last_date": transactions["TransactionDate"].max(),
  }
