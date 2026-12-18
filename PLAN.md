# Project plan - Predictive Modeling for Course Demand and Revenue Forecasting on EduPro

Cumulative: new decisions are appended, nothing is overwritten.

## 2026-12-17 - Data profile (from the four sheets)

| Sheet | Rows | Notes |
|---|---|---|
| courses | 60 | 12 categories x 5 courses; 38 Free (price 0), 22 Paid; one Paid course priced 0.78 (CR00028); two course names repeat in different categories (NLP, Deep Learning) - IDs are unique |
| teachers | 60 | Expertise spread unevenly (Digital Marketing 11 ... Programming 1) |
| transactions | 10,000 | 1 Jan - 30 Dec 2025, dates are DD/MM/YYYY; carries UserID, CourseID, TeacherID, Amount, PaymentMethod |
| users | 3,000 | not used by the spec; contains emails - kept out of git |

- No missing values, no duplicate rows or IDs, every CourseID/TeacherID/UserID in transactions exists in its master sheet.
- Amount always equals CoursePrice, so revenue = enrollments x price. Free courses have 0 revenue.
- Teachers are not tied to one course: each course is sold through 7-30 teachers. TC00040 and TC00042 handle ~60% of all transactions.

## Design decisions

1. **Unit of prediction = course x teacher "offering" (887 pairs)**, not course alone.
   Evidence: at course level (60 rows) enrollments barely vary (140-196) and H1 vs H2 correlation is -0.07, so there is nothing to learn. At offering level H1 vs H2 correlation is 0.93, and teacher experience correlates 0.79 with enrollments. This also lets the app take instructor experience & rating as inputs, as the spec requires.
2. **Time split for historical features**: Jan-Jun 2025 = history (past enrollment count, past average revenue, revenue per enrollment), Jul-Dec 2025 = target period. This is a real forecast with no leakage.
3. **Targets**: Enrollment Count (model), Course Revenue = predicted enrollments x price (exact, since Amount = price), Category Revenue = sum of course revenue by category.
4. **Raw data safety**: data/raw is never written to; a read-only copy plus SHA-256 checksums lives in `../_data_backups/Predictive-Modeling-for-Course-Demand-and-Revenue-Forecasting-on-EduPro/`. Step 1 verifies the checksums before anything runs.

## Pipeline steps (one src file each, one Colab notebook each)

| # | Step | File | Spec section |
|---|---|---|---|
| 1 | Load & validate the four sheets | src/data_loader.py | Data Preparation |
| 2 | Merge Courses-Transactions-Teachers, aggregate to offering level, H1/H2 split, sparse offerings | src/data_preparation.py | Data Preparation |
| 3 | Price bands, duration buckets, rating tiers, level encoding, experience buckets, teacher rating score, expertise-category match, past enrollment/revenue/revenue per enrollment | src/feature_engineering.py | Feature Engineering |
| 4 | One-hot/label encoding, scaling, drop highly correlated features | src/preprocessing.py | Data Preprocessing |
| 5 | Linear, Ridge, Lasso, Random Forest, Gradient Boosting | src/model_training.py | Model Development |
| 6 | MAE, RMSE, R2 + revenue/category roll-up | src/model_evaluation.py | Model Evaluation |
| 7 | Price sensitivity, instructor rating influence, level/category effects | src/feature_importance.py | Feature Importance |
| 8 | Dashboard: demand prediction, revenue forecasts, importance explorer, category comparison; inputs price/duration/level/instructor experience & rating | app.py | Streamlit |
| 9 | Research paper (EDA, insights, recommendations) + executive summary | paper/ | Deliverables |

## 2026-12-17 - Spec traceability, model comparison and model choice

### Every spec item -> data -> step
| Spec item | How the data supports it | Step |
|---|---|---|
| Predict Enrollment Count per course | count of transactions per course x teacher offering, rolled up to course | 2, 5 |
| Predict Course Revenue per course | Amount = CoursePrice, so revenue = predicted enrollments x price | 6 |
| Predict Category Revenue | sum of course revenue over CourseCategory (12 categories) | 6 |
| Fields: Courses sheet (spec heading says "Teachers Sheet" - a typo, the fields are Courses) | all 8 columns present | 1 |
| Fields: Teachers sheet (TeacherID, Expertise, YearsOfExperience, TeacherRating) | present | 1 |
| Fields: Transactions (TransactionID, CourseID, TransactionDate, Amount) | present; TeacherID is also there and is what links teachers to courses | 1 |
| Merge Courses <-> Transactions <-> Teachers | on CourseID and TeacherID | 2 |
| Aggregate transactions at course level | course x teacher offering, then course and category roll-ups | 2 |
| Handle missing ratings / sparse enrollments | ratings: none missing, still guarded with median fill; sparse: half the offerings have 0-1 sales in a half-year - kept, flagged, and handled by log target / min-count rule decided in step 2 | 2 |
| Course features: price bands, duration buckets, rating tiers, level encoding | from CoursePrice, CourseDuration, CourseRating, CourseLevel | 3 |
| Instructor features: experience buckets, teacher rating score, expertise-category match | from YearsOfExperience, TeacherRating, Expertise vs CourseCategory (match in 41% of sales) | 3 |
| Historical: past enrollment count, past average revenue, revenue per enrollment | from Jan-Jun 2025 transactions | 3 |
| Encode (one-hot / label), normalize, drop highly correlated features | | 4 |
| Baseline: Linear, Ridge, Lasso; Advanced: Random Forest, Gradient Boosting | | 5 |
| MAE, RMSE, R2 | on the held-out test set | 6 |
| Feature importance: price sensitivity, instructor rating influence, level & category effects, business insights | | 7 |
| EDA | needed for the paper | 4a (new) |
| App: demand prediction dashboard, revenue forecast visuals, feature importance explorer, category-level demand comparison | | 8 |
| App inputs: course price, duration, level, instructor experience & rating | plus category and the model to use | 8 |
| Research paper (EDA, insights, recommendations), live Streamlit dashboard, executive summary for government stakeholders | | 9 |

### Model training, testing and comparison (user requirement)
- All five models (Linear, Ridge, Lasso, Random Forest, Gradient Boosting) are trained on the same training offerings and tested on the same held-out test offerings (fixed random_state, 80/20 split).
- Ridge/Lasso alpha and the tree models' main settings are tuned with cross-validation on the training set only; the test set is touched once, for the final comparison.
- Output: one comparison table (MAE, RMSE, R2 on test, plus CV score) and a chart; the best model is named with the reason.
- All five fitted models are saved to models/, so the app can use any of them.
- App: a model dropdown (default = best model) - predictions, revenue forecast and feature importance all follow the chosen model, and its test metrics are shown next to the result.

### New step
- **4a - EDA** (src/eda.py): distributions, enrollments/revenue by category, level, price band, teacher experience; monthly trend; figures saved to reports/figures for the paper and app.

## 2026-12-17 - Naming rule (user requirement)
The project title is used exactly, with no changes: **Predictive Modeling for Course Demand and Revenue Forecasting on EduPro**.
- Research paper title: exactly that title.
- GitHub repository: `Predictive-Modeling-for-Course-Demand-and-Revenue-Forecasting-on-EduPro` (GitHub does not allow spaces in repo names and turns each space into a hyphen; nothing else changes). Local folder and backup folder use the same name.
- Streamlit app title: exactly the title.

## 2026-12-17 - Users sheet decision (user)
Keep 3 sheets only. users.csv is not loaded, validated, used in EDA or used as a feature; it stays in the local read-only backup and out of git.

## 2026-12-17 - Step 2 design (data preparation)
- Merge: transactions LEFT JOIN courses (many_to_one) LEFT JOIN teachers[TeacherID, Expertise, YearsOfExperience, TeacherRating] (many_to_one) -> 10,000 x 18, row count asserted unchanged. TeacherName/Age/Gender not carried (not in spec fields).
- Half: H1 = Jan-Jun (5,011 sales), H2 = Jul-Dec (4,989).
- Offerings = the 887 course x teacher pairs that sold at least once in 2025 (never-seen pairs are not assumed offered). 192 sold only in H1, 202 only in H2 (no history - the "new offering" case the app also faces), 493 in both.
- Missing ratings: median fill guard (0 filled today).
- Sparse enrollments: kept, not dropped (dropping would remove half the data and bias towards big offerings); flagged is_sparse = 2 or fewer sales in the year (444 offerings). Skew handled in step 4 (log target is a candidate).
- Outputs (data/processed): merged_transactions.csv, offerings.csv, course_summary.csv (60), category_summary.csv (12).
- Category revenue: AI 202,750.67 highest; Machine Learning 133.38 (only CR00028 is paid); Marketing 0 (all free).

## 2026-12-18 - TeacherName kept as a display label (user)
TeacherName is carried through merged, offerings and teacher_summary so the app and paper can show names next to IDs. It is a label only: never a model feature (dropped in step 4 like CourseName). Teacher Age and Gender are still not carried. merged = 10,000 x 19, offerings = 887 x 19.

## 2026-12-18 - notebooks/ renamed to pipeline_notebooks/ (user)
The Colab notebooks are the step-by-step pipeline runs with every output visible; src/ holds the same pipeline as importable modules used by the app.
