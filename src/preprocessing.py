"""Step 5 - preprocessing: the role of every column (IDs, targets, leakage, redundant,
numeric and categorical features), the correlation check, the 80/20 train/test split
and the preprocessor (StandardScaler for numeric, OneHotEncoder for categorical).
The preprocessor is fitted inside each model's Pipeline in step 6, on training data only.

Verified in pipeline_notebooks/05_preprocessing.ipynb.
"""
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ID_COLUMNS = ["CourseID", "TeacherID", "CourseName", "TeacherName"]
TARGETS = ["h2_enrollments", "h2_revenue"]
LEAKAGE_COLUMNS = ["total_enrollments", "is_sparse"]
REDUNDANT_COLUMNS = {"h1_enrollments": "same as past enrollments",
                     "h1_revenue": "6 X past_avg_monthly_revenue",
                     "TeacherRating": "teacher rating score X 5",
                     "revenue_per_enrollment": "same as CoursePrice",
                     "CourseType": "Free exactly when CoursePrice is 0",
                     "CourseLevel": "encoded as course complexity",
                     "Expertise": "its relation to the course is expertise_match_score"}
NUMERIC_FEATURES = ["past_enrollments", "past_avg_monthly_revenue", "YearsOfExperience",
                    "teacher_rating_score", "CoursePrice", "CourseDuration", "CourseRating",
                    "course_complexity", "expertise_match_score", "has_been_purchased"]
CATEGORICAL_FEATURES = ["CourseCategory", "price_band", "duration_bucket", "rating_tier",
                        "experience_tier"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CORRELATION_THRESHOLD = 0.9
TEST_SIZE = 0.2
RANDOM_STATE = 42


def correlated_pairs(df, column, threshold=CORRELATION_THRESHOLD):
  corr = df[column].corr().abs()
  pairs = []
  for i, first in enumerate(column):
    for second in column[i+1:]:
      if corr.loc[first, second] > threshold:
        pairs.append((first, second, round(corr.loc[first, second], 3)))
  return pairs


def select_columns(features):
  return features[ID_COLUMNS + FEATURES + TARGETS]


def split_data(df):
  return train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def build_processor():
  return ColumnTransformer([
      ("numeric", StandardScaler(), NUMERIC_FEATURES),
      ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)
  ])
