"""
Linear regression with scikit-learn on the California Housing data
(20,640 districts, 8 numeric features, target = median house value in USD).

Source: the copy used in the book "Hands-On Machine Learning" (needs internet).
It has 207 real missing values in `total_bedrooms`, like the Pima data had.

How this differs from the classification scripts:
  * The target is a NUMBER, so predict() returns floats. There are no classes_,
    no predict_proba, and score() is R^2, not accuracy.
  * Metrics are R^2, RMSE and MAE, not accuracy/F1.
  * LinearRegression has almost nothing to tune. The useful "tuning" question is
    whether a regularized cousin (Ridge / Lasso / ElasticNet) does better.
  * The diagnostics that matter are RESIDUALS (prediction errors), not a
    confusion matrix.
  * LinearRegression cannot take NaN (a random forest can), so we impute.

Install:
    pip install scikit-learn pandas
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ---------------------------------------------------------------- 1. Load data
URL = ("https://raw.githubusercontent.com/ageron/handson-ml2/"
       "master/datasets/housing/housing.csv")
df = pd.read_csv(URL)

# `ocean_proximity` is text (categories). Handling it needs a OneHotEncoder, which
# is outside this lesson (and outside what your memory system stores), so we use
# the 8 numeric columns only.
df = df.drop(columns="ocean_proximity")

TARGET = "median_house_value"
X = df.drop(columns=TARGET)
y = df[TARGET]

print(X.shape, "| NaN cells:", int(X.isna().sum().sum()), "->", X.isna().sum()[X.isna().sum() > 0].to_dict())
print(f"Target: min {y.min():,.0f} | median {y.median():,.0f} | max {y.max():,.0f}")
cap = y.max()
print(f"Rows stuck at the maximum ({cap:,.0f}): {(y >= cap).sum()} ({(y >= cap).mean():.1%}) "
      "-> the data was capped, so true prices above it are unknown\n")

# ------------------------------------------------------------ 2. Train/test split
# No stratify= for a continuous target.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------------ 3. Pipeline
# Scaling does NOT change plain linear regression's predictions (the fitted line
# is the same). We scale anyway because (a) the coefficients become comparable
# (each one = effect of +1 standard deviation) and (b) Ridge/Lasso need it.
pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LinearRegression()),
])

# ------------------------------------------------------------------- 4. Train
pipe.fit(X_train, y_train)

# ---------------------------------------------------------------- 5. Evaluate
def report(name, model, X_, y_):
    pred = model.predict(X_)
    rmse = np.sqrt(mean_squared_error(y_, pred))
    print(f"{name:<22} R2 {r2_score(y_, pred):7.4f} | RMSE ${rmse:>9,.0f} | "
          f"MAE ${mean_absolute_error(y_, pred):>9,.0f}")
    return pred

# A model that always predicts the training mean. R2 = 0 means "no better than that".
baseline = Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("model", DummyRegressor(strategy="mean"))]).fit(X_train, y_train)
report("always-the-mean (test)", baseline, X_test, y_test)
pred_test = report("linear regression (test)", pipe, X_test, y_test)
report("linear regression (train)", pipe, X_train, y_train)

# IMPORTANT: this file is sorted by location (the first rows are the Bay Area, the
# middle ones Los Angeles...). Plain cv=5 cuts it into 5 consecutive blocks, so each
# fold tests on a region the model never saw: R2 0.585 with folds from 0.52 to 0.69.
# Shuffled folds mix the regions and give the honest picture (about 0.63).
# train_test_split already shuffled for us, but cross-validation on the raw file does not.
cv_folds = KFold(n_splits=5, shuffle=True, random_state=42)
cv = cross_val_score(pipe, X, y, cv=cv_folds, scoring="r2")
print("5-fold CV R2 (shuffled):", cv.round(4), "| mean =", round(cv.mean(), 4), "\n")

# ------------------------------------------- 6. What did the model learn?
# Each coefficient = change in predicted price for +1 standard deviation of that
# feature, with the other features held fixed.
model = pipe.named_steps["model"]
coef = pd.Series(model.coef_, index=X.columns)
print(f"Intercept (average predicted price): ${model.intercept_:,.0f}")
print("Coefficients (USD per +1 std of the feature):")
print(coef.reindex(coef.abs().sort_values(ascending=False).index).round(0).to_string(), "\n")

# Features that measure nearly the same thing make coefficients unstable: the model
# can trade weight between them, so individual signs/sizes are NOT trustworthy.
group = ["total_rooms", "total_bedrooms", "households", "population"]
print("Correlation inside the 'size' group (multicollinearity check):")
print(X[group].corr().round(2).to_string(), "\n")

# ------------------------------------------- 7. Residual diagnostics
resid = y_test.to_numpy() - pred_test
print(f"Mean residual: ${resid.mean():,.0f}  (should be close to 0)")
print(f"Predictions below zero: {(pred_test < 0).sum()} of {len(pred_test)} "
      "(a line has no floor, a price does)")

at_cap = (y_test >= cap).to_numpy()
print(f"MAE on capped rows:     ${np.abs(resid[at_cap]).mean():,.0f}  (n={at_cap.sum()})")
print(f"MAE on all other rows:  ${np.abs(resid[~at_cap]).mean():,.0f}  (n={(~at_cap).sum()})")

# Errors that depend on the price level mean the straight line is the wrong shape.
bins = pd.qcut(pred_test, 5, labels=["lowest 20%", "20-40%", "40-60%", "60-80%", "highest 20%"])
by_bin = pd.DataFrame({"bin": bins, "resid": resid}).groupby("bin", observed=True)["resid"]
print("\nMean error by predicted-price group (+ = model too low):")
print(by_bin.mean().round(0).to_string(), "\n")

# ------------------------------------------- 8. "Tuning": does regularization help?
# LinearRegression has no hyperparameters that matter (fit_intercept, positive).
# The real question is whether penalizing large coefficients (Ridge = shrink,
# Lasso = shrink + drop features, ElasticNet = mix) beats plain least squares.
# The grid swaps the whole final step.
param_grid = [
    {"model": [LinearRegression()], "model__positive": [False, True]},
    {"model": [Ridge()], "model__alpha": [0.01, 0.1, 1, 10, 100, 1000]},
    {"model": [Lasso(max_iter=20000)], "model__alpha": [0.001, 0.01, 0.1, 1, 10]},
    {"model": [ElasticNet(max_iter=20000)], "model__alpha": [0.001, 0.01, 0.1, 1],
     "model__l1_ratio": [0.2, 0.5, 0.8]},
]
grid = GridSearchCV(pipe, param_grid, cv=cv_folds, scoring="r2", n_jobs=-1, error_score="raise")
grid.fit(X_train, y_train)

res = pd.DataFrame(grid.cv_results_)
res["family"] = res["param_model"].map(lambda m: type(m).__name__)
best_per_family = res.loc[res.groupby("family")["mean_test_score"].idxmax()]
print("Best cross-validated R2 per model family:")
print(best_per_family[["family", "mean_test_score", "std_test_score"]]
      .sort_values("mean_test_score", ascending=False).round(4).to_string(index=False))
print("\nWinner:", type(grid.best_params_["model"]).__name__,
      {k: v for k, v in grid.best_params_.items() if k != "model"})
print("Winner test R2:", round(grid.best_estimator_.score(X_test, y_test), 4), "\n")

# ----------------------------------------------------------- 9. New predictions
new_districts = pd.DataFrame([
    {"longitude": -122.23, "latitude": 37.88, "housing_median_age": 41, "total_rooms": 880,
     "total_bedrooms": 129, "population": 322, "households": 126, "median_income": 8.3},
    {"longitude": -118.30, "latitude": 34.05, "housing_median_age": 20, "total_rooms": 3000,
     "total_bedrooms": np.nan, "population": 2500, "households": 800, "median_income": 2.5},
])
# predict() returns plain numbers. The missing total_bedrooms is filled by the
# pipeline's imputer, exactly as in training.
for i, p in enumerate(pipe.predict(new_districts), start=1):
    print(f"District {i}: predicted median house value = ${p:,.0f}")
