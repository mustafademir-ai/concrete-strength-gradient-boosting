# Concrete Strength Prediction with Gradient Boosting

A machine learning regression project for predicting concrete
compressive strength using **GradientBoostingRegressor**. The project
includes data exploration, data quality checks, correlation analysis,
model evaluation, and hyperparameter tuning.

## Project Overview

The objective is to predict concrete `Strength` using eight numerical
input features:

-   Cement
-   Blast Furnace Slag
-   Fly Ash
-   Water
-   Superplasticizer
-   Coarse Aggregate
-   Fine Aggregate
-   Age

The original dataset contained **1,030 observations and 9 columns**.

## Data Cleaning

-   No missing values were detected.
-   **25 duplicated rows** were identified and removed.
-   After duplicate removal, the dataset contained **1,005 observations
    and 9 columns**.
-   All features are numerical, so categorical encoding was not
    required.

## Zero Value Analysis

Zero values were found in several optional concrete components:

  Feature                Zero Count
  -------------------- ------------
  Blast Furnace Slag            470
  Fly Ash                       541
  Superplasticizer              378

These zero values were retained because they can legitimately indicate
that the corresponding component was not used in a concrete mixture.
Other variables contained no zero values.

## Exploratory Data Analysis

The target variable `Strength` ranges approximately from **2.33 to
82.60**, with an original mean of about **35.82**.

Correlation analysis showed the following relationships with concrete
strength:

  Feature                Correlation with Strength
  -------------------- ---------------------------
  Cement                                      0.49
  Superplasticizer                            0.34
  Age                                         0.34
  Water                                      -0.27
  Fine Aggregate                             -0.19
  Coarse Aggregate                           -0.14
  Blast Furnace Slag                          0.10
  Fly Ash                                    -0.08

`Cement` showed the strongest positive linear correlation with
`Strength`. The analysis also indicated that concrete strength depends
on multiple interacting features rather than a single variable.

A scatter plot of `Cement` versus `Strength`, colored by `Age`, was used
to examine the relationship between cement content, concrete age, and
strength.

The `Strength` distribution was also inspected and did not show severe
skewness requiring a target transformation.

## Train-Test Split

The cleaned dataset was separated into input features (`X`) and target
(`y`), with `Strength` used as the target.

An **80/20 train-test split** with `random_state=15` was used.

## Model

The regression model was built using a Scikit-learn Pipeline containing:

-   `StandardScaler`
-   `GradientBoostingRegressor`

> Gradient Boosting is tree-based and does not inherently require
> feature scaling, but the scaler was retained as part of the consistent
> modeling pipeline used in this project.

## Baseline Gradient Boosting Results

The default GradientBoostingRegressor achieved:

  Metric      Score
  -------- --------
  MAE        3.4544
  RMSE       4.5519
  R²         0.9197

The baseline model explained approximately **91.97%** of the variation
in concrete strength on the test set.

## Actual vs Predicted Analysis

Actual and predicted strength values were compared visually. Most
observations were located close to the ideal prediction line, indicating
strong predictive performance. Some larger individual errors remained,
but there was no major systematic overprediction or underprediction
pattern.

## Hyperparameter Tuning

`RandomizedSearchCV` with **5-fold cross-validation** was used to
optimize the Gradient Boosting model.

The search included:

-   `n_estimators`
-   `learning_rate`
-   `max_depth`
-   `min_samples_split`
-   `min_samples_leaf`

### Best Parameters

``` text
n_estimators = 500
learning_rate = 0.1
max_depth = 3
min_samples_split = 5
min_samples_leaf = 2
```

## Final Tuned Model Results

  Metric     Baseline   Tuned Gradient Boosting
  -------- ---------- -------------------------
  MAE          3.4544                **2.6371**
  RMSE         4.5519                **3.7201**
  R²           0.9197                **0.9463**

Hyperparameter tuning improved all three evaluation metrics. The final
model achieved an **R² of 0.9463**, explaining approximately **94.63% of
the variation in concrete strength on the test set**.

## Conclusion

Gradient Boosting performed strongly on the concrete strength regression
problem even with default parameters. Hyperparameter tuning further
improved performance, reducing MAE and RMSE while increasing R² from
approximately **0.92 to 0.95**.

The final tuned GradientBoostingRegressor provides accurate predictions
of concrete compressive strength based on mixture composition and
concrete age.

## Technologies

-   Python
-   Pandas
-   NumPy
-   Matplotlib
-   Seaborn
-   Scikit-learn
-   Jupyter Notebook

## Suggested Notebook Name

`Concrete_Strength_Gradient_Boosting.ipynb`
