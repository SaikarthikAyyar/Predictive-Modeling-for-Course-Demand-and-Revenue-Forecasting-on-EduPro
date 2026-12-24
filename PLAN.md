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

## 2026-12-18 - Commenting phase (user requirement)
Order: implementation -> Streamlit hosting -> **commenting phase** -> research paper.
In the commenting phase the user writes their own line-by-line interpretation comments in every implementation file. Claude checks each comment for (a) a correct explanation of what the line does and why, and (b) whether it shows real understanding; wrong or vague comments are pointed out with the correct reasoning, and the user rewrites them. Code must not change: after commenting, the code is checked to be identical apart from comments, and the pipeline is re-run to confirm the same outputs.

## 2026-12-18 - Final step list (supersedes the numbering above; EDA moved after feature engineering so it can use the bands/buckets)
| # | Step | File | Status |
|---|---|---|---|
| 1 | Load & validate | src/data_loader.py | done |
| 2 | Data preparation | src/data_preparation.py | done |
| 3 | Feature engineering | src/feature_engineering.py | in progress |
| 4 | EDA (figures for paper + app) | src/eda.py | |
| 5 | Preprocessing (encode, scale, drop correlated/leaky columns, train/test split) | src/preprocessing.py | |
| 6 | Model training - Linear, Ridge, Lasso, Random Forest, Gradient Boosting (CV tuning) | src/model_training.py | |
| 7 | Model evaluation - MAE/RMSE/R2 comparison, best model, course & category revenue forecast | src/model_evaluation.py | |
| 8 | Feature importance - price sensitivity, instructor rating, level & category effects | src/feature_importance.py | |
| 9 | Streamlit app (model dropdown) | app.py | |
| 10 | Streamlit Cloud deployment | - | |
| 11 | Commenting phase (user comments, Claude validates) | all | |
| 12 | Research paper + executive summary + video, shared via Google Drive | paper/ | |

## 2026-12-18 - Step 3 design (feature engineering)
Functions take any frame with the needed columns, so the app can run the same code on one user-entered row (history = 0 for a new course).
- price_band: Free (0) / Low (<=150) / Medium (<=300) / High (>300). Spec says low/medium/high; Free is added because 38 of 60 courses cost 0 and mixing them into Low would hide the paid/free split. Paid thresholds split the 22 paid courses ~7/6/9.
- duration_bucket: Short (<=15h) / Medium (<=30) / Long (>30) - near the quartile/median cut points of course duration.
- rating_tier: Low (<=2.5) / Average (<=3.5) / High (>3.5).
- level_encoded: Beginner 1, Intermediate 2, Advanced 3 (ordinal - the levels have an order).
- experience_bucket: Junior (<=3y) / Mid (4-8) / Senior (>8).
- teacher_rating_score: TeacherRating / 5 (0-1).
- expertise_match_score: 1 if Expertise == CourseCategory else 0. A 0.5 "related field" score was tested and rejected: related pairs average 4.64 H2 enrollments vs 5.00 for no match, so partial credit adds no signal.
- past_enrollments = h1_enrollments; past_avg_monthly_revenue = h1_revenue / 6; revenue_per_enrollment = h1_revenue / h1_enrollments, CoursePrice when no history (equals CoursePrice for every row since Amount = price - expected to be dropped as redundant in step 5); has_history = h1_enrollments > 0.
- LEAKAGE: h2_enrollments, h2_revenue (targets), total_enrollments and is_sparse (both include H2) must never be model inputs - dropped in step 5.

## 2026-12-18 - Step 3 done (verified in pipeline_notebooks/03_feature_engineering.ipynb)
Final column names (user's choice, supersede the design names above): level_encoded -> course_complexity, experience_bucket -> experience_tier, has_history -> has_been_purchased (= purchased at least once in the Jan-Jun history period). teacher_rating_score kept as the spec wording (a "knowledge assessment" name was rejected - TeacherRating is a rating, not a knowledge test).
Output: data/processed/feature_engineered_df.csv, 887 x 30, 0 missing in the 11 new features. Fixed during review: revenue_per_enrollment bracket bug (fillna was applied to the denominator -> 165 NaN and 37 wrong zeros).
Checks: price Free 618 / High 105 / Low 89 / Medium 75; duration Long 420 / Medium 296 / Short 171; rating High 370 / Low 302 / Average 215; complexity 1:305 2:228 3:354; experience Junior 282 / Mid 365 / Senior 240; teacher_rating_score 0.21-0.994; expertise matches 298; has_been_purchased 685; past enrollments 5011; past avg monthly revenue total 77174.87; revenue_per_enrollment == CoursePrice on every row (drop in step 5).
Signal: mean H2 enrollments Senior 14.85 vs Junior 2.36 / Mid 2.08; price band Free 5.23 / Low 6.53 / Medium 5.71 / High 7.11 (weak price effect).

## 2026-12-18 - Step 4 design (EDA)
Inputs: merged_transactions.csv (monthly, category, teacher views) and feature_engineered_df.csv (offering-level demand views). EDA is descriptive over the whole year; nothing here is fed to a model.
src/eda.py = table functions (reused by the app) + matplotlib figure functions writing PNGs to reports/figures (for the paper). Bands are re-ordered after CSV load with the labels imported from src.feature_engineering.
Figures: 01 monthly trend (enrollments and revenue as two panels, no dual axis); 02 enrollments vs revenue by category; 03 top-10 teacher share; 04 mean Jul-Dec enrollments by 6 segments (shared y); 05 target distribution (integer bins); 06 Jan-Jun vs Jul-Dec scatter; 07 correlations with both targets. One series per panel -> one color (#257de0), recessive grid, k-formatted revenue.
Findings (verified locally):
- No seasonality: monthly enrollments 762-899, revenue 66,984-83,353.
- Demand is flat across categories (806-916 enrollments) but revenue is not: AI, Business and PM = 60.7% of 911,323.47 - revenue is price-driven, demand is not.
- Two teachers hold 60.9% of enrollments: Yolanda Levine 30.6% (21 yrs, 4.97) and Kimberly Miller 30.2% (24 yrs, 4.58), 55 offerings each.
- **The experience effect is mostly these two teachers.** All offerings: Senior 14.85 vs Junior 2.36 / Mid 2.08, YoE corr 0.777, teacher rating 0.542. Without them (777 offerings): Senior 4.11, YoE corr 0.143, rating 0.076; past_enrollments stays strong (0.772). Paper and feature-importance step must say this, not "experience drives demand" in general.
- Target is heavily skewed: median 1, mean 5.62, max 64; 192 offerings with 0.
- H1 vs H2 enrollments r = 0.93; past_avg_monthly_revenue vs h2_revenue r = 0.942; price corr with h2_revenue 0.516 but with h2_enrollments only 0.058.
- matplotlib added to requirements (eda.py imports it; the app may reuse the tables).

## 2026-12-18 - Step 4 done (verified in pipeline_notebooks/04_eda.ipynb)
src/eda.py = user's code verbatim; 7 PNGs regenerated locally from the module into reports/figures (identical to the Colab output). User kept the spelling `comparision` (category_comparision, plot_category_comparision, 02_category_comparision.png) - later steps and the app must use that name.
All findings in the step 4 design entry above were reproduced exactly, including the two-teacher check (777 offerings, Senior 4.11, YoE corr 0.143).
Fixed during review (5 rounds): figure_dir in quotes (saved outside Drive), capitalize without (), yaxis vs xaxis formatter, set_label vs set_xlabel, loop variable shadowing axes, bar(index) vs bar(labels), % on counts, va vs ha, Series.corrwith vs corr, axvline muted=, grid visibe=.

## 2026-12-18 - Step 5 design (preprocessing)
Unit stays the course x teacher offering (887 rows). Output: data/processed/train.csv and test.csv (IDs + features + both targets); the preprocessor itself is NOT saved here - in step 6 it goes inside each model's Pipeline, so it is re-fitted on training folds only (no CV leakage) and the app feeds raw features to the saved pipeline.
- Kept for display/aggregation, never features: CourseID, TeacherID, CourseName, TeacherName.
- Targets: h2_enrollments, h2_revenue. Leakage (dropped): total_enrollments, is_sparse.
- Redundant (dropped): h1_enrollments (= past_enrollments), h1_revenue (= 6 x past_avg_monthly_revenue), TeacherRating (= 5 x teacher_rating_score), revenue_per_enrollment (= CoursePrice), CourseType (Free exactly when price is 0), CourseLevel (= course_complexity), Expertise (its relation to the course is expertise_match_score; avoids 12 weak one-hot columns on 709 rows).
- Correlation check |r| > 0.9 over numeric columns: finds exactly the 4 exact duplicates before the drop, none after.
- Numeric (10, StandardScaler): past_enrollments, past_avg_monthly_revenue, YearsOfExperience, teacher_rating_score, CoursePrice, CourseDuration, CourseRating, course_complexity, expertise_match_score, has_been_purchased.
- Categorical (5, OneHotEncoder handle_unknown=ignore): CourseCategory (12), price_band (4), duration_bucket (3), rating_tier (3), experience_tier (3) -> 35 model columns.
- Split: random 80/20, random_state 42 -> 709 / 178. Test: mean H2 enrollments 6.034 (train 5.522), 23 of the 110 top-two-teacher offerings, all 12 categories in both.
- Scaling fitted on train only: scaler mean of past_enrollments 5.5698 = train mean, not the full-data 5.6494.
- Open for step 6: revenue = predicted enrollments x price (exact, since Amount = price) vs a separate revenue model - decide with evidence there.

## 2026-12-19 - Step 5 done (verified in pipeline_notebooks/05_preprocessing.ipynb)
src/preprocessing.py = user's constants and functions verbatim (imports trimmed to the ones the functions use). User's names: build_processor / processor (not "preprocessor"); correlated_pairs parameter is `column` (holds a list).
train.csv (709 x 21) and test.csv (178 x 21) regenerated locally from the module; same split as Colab (train starts CR00050/TC00042, CR00019/TC00005, CR00005/TC00042).
Checks all as designed: 4 duplicate pairs before / none after, 9 columns dropped as planned, 35 model columns, scaled means 0 / stds 1 on the 10 numeric columns, scaler mean 5.5698 = train (full data 5.6494), new course -> (1, 35).
Fixed during review: near-0/1 checks ran over all 35 columns (one-hot columns are not scaled) -> sliced [:, :10]; scaler train-only check added; CourseType reason corrected to "Free exactly when CoursePrice is 0".

## 2026-12-21 - Step 6 design (model training)
Target: h2_enrollments only. Revenue = max(predicted enrollments, 0) x CoursePrice (exact identity, Amount = price). Evidence (5-fold CV predictions on TRAIN only, test untouched): derived revenue RMSE beats a directly trained revenue model for every algorithm - Linear 606.9 vs 676.5, Ridge 605.1 vs 667.1, Lasso 602.7 vs 672.0, RF 545.5 vs 700.9, GB 579.6 vs 716.1. Course and category revenue (spec targets) = sums of offering revenue in step 7.
Each model = Pipeline([("preprocessor", build_processor()), ("model", ...)]) tuned by GridSearchCV, KFold(5, shuffle, random_state 42), scoring neg RMSE, refit on all 709 train rows. Grids: Ridge alpha 0.01-100; Lasso alpha 0.001-1 (max_iter 10000); RF 300 trees, max_depth None/5/10 x min_samples_leaf 1/3/5; GB n_estimators 50/100/200 x learning_rate 0.02/0.05/0.1 x max_depth 2/3 (widened after the first grid's best sat on its edge).
CV RMSE (local sklearn 1.0.2): RF 2.792 (depth 5, leaf 1), GB 2.857 (lr 0.05, depth 2, 100 trees), Lasso 3.181 (0.01), Ridge 3.194 (10), Linear 3.211. Target std ~9.4, so all are far better than predicting the mean.
Saved: models/<name>.joblib (best_estimator_ = whole pipeline, raw features in). RF ~1 MB, GB ~110 KB, linear ~6 KB.
**Version pinning:** joblib pickles only load reliably in the sklearn version that wrote them, and Streamlit Cloud installs from requirements.txt. Step 6 notebook prints Colab's versions; requirements.txt gets pinned to them and the local regeneration uses a project .venv with the same versions (anaconda has sklearn 1.0.2).
**Out-of-range inputs (app + paper):** only the two dominant teachers have TeacherRating > 4.4 (score > 0.88) or YearsOfExperience > 15. A new course with rating 4.5 is read by the tree models as one of them: RF 18.15 / GB 19.56 enrollments vs ~2.6-2.9 for the linear models; at rating 4.0 all models give ~2.7-3.6. The app must warn when inputs leave the range seen for ordinary teachers.

## 2026-12-23 - Step 6 done (verified in pipeline_notebooks/06_model_training.ipynb)
src/model_training.py = user's constants and functions verbatim (imports trimmed to the ones the functions use). User's names: teach_parameters, train_models, findings, cv_results (columns cv_rmse, cv_params), rmse, model_file, save_models. Lasso uses the default max_iter (the enrollment Lasso converges in 68 iterations).
Colab CV RMSE: RF 2.792, GB 2.857, Lasso 3.181, Ridge 3.194, Linear 3.211. Derived / direct revenue RMSE: Linear 606.9/676.5, Lasso 602.7/672.0, Ridge 605.1/667.1, RF 545.5/700.9, GB 579.6/716.1.
Versions (Colab): Python 3.13.18, scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6, joblib 1.6.0 -> pinned in requirements.txt; streamlit, plotly, matplotlib still unpinned. Streamlit Cloud must run Python 3.13.
The 5 .joblib files must be the Colab ones (sklearn 1.6.1) from Drive models/ - never commit files written by the local anaconda (1.0.2).
Why RF/GB jump on the new-course example (traced locally, for paper + app): the tree models split teacher_rating_score at 0.897 (rating 4.49); every training row above it (87) belongs to Miller or Levine (mean H2 27.02, past_enrollments never below 15; all other rows average 2.51). RF 18.15 = 148 trees averaging 32.6 + 152 trees averaging 4.1; with rating 0.8 no tree exceeds 10. Linear models have no threshold: +0.1 score changes Linear by -0.14. In training, 22 no-history Senior offerings of other teachers average 1.14, so ~3 is the credible forecast and ~18-20 is an artefact.

## 2026-12-23 - Step 7 design (model evaluation)
Loads the 5 saved Colab models, predicts the 178 test rows once (negatives clipped to 0), revenue = prediction x CoursePrice. Metrics: MAE, RMSE, R2 for enrollments and revenue. Reference row "Same as last half" (Jul-Dec = Jan-Jun) shows what no model at all would score.
Test, enrollments MAE/RMSE/R2 | revenue MAE/RMSE/R2 (local reference run):
- RF 1.792/3.266/0.904 | 97.087/296.840/0.957; GB 1.819/3.290/0.903 | 97.253/286.526/0.960; Linear 2.085/3.780/0.872 | 111.026/332.083/0.946; Lasso 2.080/3.795/0.871 | 105.367/321.225/0.949; Ridge 2.077/3.808/0.870 | 106.661/322.249/0.949; Same as last half 2.382/4.024/0.854 | 111.197/367.958/0.934.
Best model = Random Forest: chosen on CV RMSE (2.792), confirmed on test. GB is practically tied and slightly better on revenue RMSE. All five beat the no-model reference.
By teacher group (test, RF): top two 23 rows R2 0.622, others 155 rows MAE 1.238, R2 0.668 - the overall 0.904 is lifted by the gap between the two groups.
Course/category revenue: backtest over all 887 offerings, each predicted by a fold model that did not train on it (RF settings), then summed. Total 439,952 vs actual 448,274 (-1.9%). Category revenue R2 0.983, MAE 3,162; course revenue R2 0.979, MAE 862.
**Honest limits for the paper:** (1) A simple guess - every course gets the average Jan-Jun enrollments x its price - does as well or better at course and category level (figures printed in the notebook), because price differs a lot between courses and demand does not; course-level enrollment R2 is -0.139. The model's value is at offering level (which teacher sells). (2) The 887 offerings are the pairs that sold at least once in 2025, so an offering with no Jan-Jun sales always has at least 1 in Jul-Dec (202 rows, 269 of 4,989 enrollments): forecasts for no-history pairs assume the course sells at all.
Figures 08 model scores, 09 actual vs predicted, 10 category forecast. Tables saved to data/processed: model_scores.csv, course_forecast.csv, category_forecast.csv.

## 2026-12-24 - Step 7 done (verified in pipeline_notebooks/07_model_evaluation.ipynb)
src/model_evaluation.py = user's code verbatim. User's names: BEST_MODEL_FROM_GRID_CV_ON_TRAIN, score keys MAE / r2_score / RMSE (columns enrollments_r2_score, revenue_r2_score), forecast columns "Predicted enrollments" / "Predicted revenue", summary columns predicted_enrollments / predicted_revenue.
All Colab numbers equal the design entry above. Simple guess (83.52 enrollments x price) vs model, MAE / R2: course 631.781/0.986 vs 861.713/0.979; category 2189.660/0.987 vs 3162.321/0.983.
Figures 08-10 are the exact Colab images. The three CSV tables were written locally by this module (same numbers as Colab).
Chart labels in 08 and 09 cleaned by the user in the final notebook run; src and images match it.
