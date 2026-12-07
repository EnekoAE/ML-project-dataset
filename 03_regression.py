import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.model_selection import GroupKFold, GridSearchCV, cross_validate
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, HuberRegressor, RANSACRegressor, LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (mean_absolute_error, root_mean_squared_error,
                             mean_absolute_percentage_error, r2_score)


os.makedirs("figures", exist_ok=True)

# --- Datos: mismo dataset limpio + host_id del raw, como en clasificacion ---
df = pd.read_csv("dataset/dataset_euskadi_clean.csv")
raw = pd.read_csv("dataset/dataset_euskadi_raw.csv", usecols=["host_id"])
assert len(df) == len(raw)
df["host_id"] = raw["host_id"].values

# Quitamos los 708 alojamientos sin precio (no se puede entrenar sin target)
df = df[df["price_num"].notna()].reset_index(drop=True)
y = df["price_num"]
print("listings with price:", len(df))
print(y.describe().round(2))

# Inputs: los del alojamiento y el host + ubicacion + contexto municipal.
# NO usamos estimated_revenue_l365d (se calcula con el precio -> data leakage)
# ni host_is_superhost (es el target de la otra tarea).
num_cols = [
    "accommodates", "bedrooms", "beds", "bathrooms_num", "num_amenities",
    "minimum_nights", "availability_30", "availability_365",
    "number_of_reviews", "number_of_reviews_ltm", "reviews_per_month",
    "review_scores_rating", "review_scores_cleanliness",
    "review_scores_location", "review_scores_value",
    "hosts_time_as_host_years", "calculated_host_listings_count",
    "latitude", "longitude",
    "pob_2025", "renta_disponible_2024", "plazas_reate_por_1000_hab",
    "plazas_trad_por_1000_hab",
]
cat_cols = ["neighbourhood_group_cleansed", "room_type", "host_identity_verified"]

X = df[num_cols + cat_cols]
groups = df["host_id"]

# --- Split por host (igual que en clasificacion): 1 de 5 grupos es el test ---
splitter = GroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
g_train, g_test = groups.iloc[train_idx], groups.iloc[test_idx]

print("train size:", len(X_train), "test size:", len(X_test))
print("hosts in both sets:", len(set(g_train) & set(g_test)))
print("median price train:", y_train.median(), "test:", y_test.median())


# --- Preprocesado dentro del Pipeline ---
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler()),
])
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols),
])


def make_model(regressor, poly=False):
    """Pipeline + target en log: el modelo aprende log(1+precio) y predice en euros.
    El precio es muy asimetrico (mediana 160, maximo 10.850)."""
    steps = [("prep", preprocessor)]
    if poly:
        steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
    steps.append(("reg", regressor))
    return TransformedTargetRegressor(regressor=Pipeline(steps),
                                      func=np.log1p, inverse_func=np.expm1)


cv = GroupKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {"mae": "neg_mean_absolute_error",
           "rmse": "neg_root_mean_squared_error",
           "mape": "neg_mean_absolute_percentage_error",
           "r2": "r2"}

P = "regressor__reg__"   # prefijo de los hiperparametros dentro del pipeline
models = {
    "Linear (Ridge)": (
        make_model(Ridge()),
        {P + "alpha": [0.1, 1, 10, 100]}),
    "Polynomial d=2 (Ridge)": (
        make_model(Ridge(), poly=True),
        {P + "alpha": [10, 100, 1000, 10000]}),
    "Huber": (
        make_model(HuberRegressor(max_iter=2000)),
        {P + "epsilon": [1.35, 1.75, 2.5],
         P + "alpha": [0.0001, 0.01, 1]}),
    "RANSAC": (
        make_model(RANSACRegressor(LinearRegression(), random_state=42)),
        {P + "residual_threshold": [None, 0.3, 0.5, 1.0],
         P + "max_trials": [100, 300]}),
    "KNN": (
        make_model(KNeighborsRegressor()),
        {P + "n_neighbors": [5, 11, 21, 41],
         P + "weights": ["uniform", "distance"]}),
    "Random Forest": (
        make_model(RandomForestRegressor(random_state=42, n_jobs=-1)),
        {P + "n_estimators": [200, 400],
         P + "max_depth": [10, 20, None],
         P + "min_samples_leaf": [1, 5]}),
}

if os.path.exists("regression_gridsearch.joblib"):
    results = joblib.load("regression_gridsearch.joblib")
else:
    results = {}
    for name, (model, grid) in models.items():
        # refit por MAE: con outliers tan grandes el RMSE lo dominan unos pocos pisos
        gs = GridSearchCV(model, grid, cv=cv, scoring=scoring, refit="mae", n_jobs=-1)
        gs.fit(X_train, y_train, groups=g_train)
        results[name] = gs
        print(name, "best MAE:", round(-gs.best_score_, 2), gs.best_params_)
    joblib.dump(results, "regression_gridsearch.joblib")


# --- Tabla de CV (solo train) ---
rows = []
for name, gs in results.items():
    i = gs.best_index_
    rows.append({
        "model": name,
        "cv_mae": round(-gs.cv_results_["mean_test_mae"][i], 2),
        "cv_mae_std": round(gs.cv_results_["std_test_mae"][i], 2),
        "cv_rmse": round(-gs.cv_results_["mean_test_rmse"][i], 2),
        "cv_rmse_std": round(gs.cv_results_["std_test_rmse"][i], 2),
        "cv_r2": round(gs.cv_results_["mean_test_r2"][i], 3),
        "best_params": {k.replace(P, ""): v for k, v in gs.best_params_.items()},
    })
cv_table = pd.DataFrame(rows).sort_values("cv_mae")
print(cv_table.to_string(index=False))
cv_table.to_csv("regression_cv_results.csv", index=False)


# --- Test ---
baseline = make_model(DummyRegressor(strategy="median")).fit(X_train, y_train)
final_models = {"Baseline (median)": baseline}
for name, gs in results.items():
    final_models[name] = gs.best_estimator_


def metrics(y_true, y_pred):
    return {"mae": mean_absolute_error(y_true, y_pred),
            "rmse": root_mean_squared_error(y_true, y_pred),
            "mape": mean_absolute_percentage_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
            "r2_log": r2_score(np.log1p(y_true), np.log1p(y_pred))}


rows = []
preds = {}
for name, model in final_models.items():
    preds[name] = model.predict(X_test)
    rows.append({"model": name, **metrics(y_test, preds[name])})
test_table = pd.DataFrame(rows).round(3).sort_values("mae")
print(test_table.to_string(index=False))
test_table.to_csv("regression_test_results.csv", index=False)

# Mismas metricas quitando los precios > 1000 del test, para ver el efecto de los outliers
mask = y_test <= 1000
rows = [{"model": n, **metrics(y_test[mask], p[mask.values])} for n, p in preds.items()]
test_no_outliers = pd.DataFrame(rows).round(3).sort_values("mae")
print("test without prices > 1000 (n=%d):" % mask.sum())
print(test_no_outliers.to_string(index=False))
test_no_outliers.to_csv("regression_test_results_le1000.csv", index=False)


# --- Figura 5: MAE y R2 por fold en CV ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, metric, sign in zip(axes, ["mae", "r2"], [-1, 1]):
    data = []
    for gs in results.values():
        i = gs.best_index_
        data.append([sign * gs.cv_results_["split%d_test_%s" % (k, metric)][i] for k in range(5)])
    ax.boxplot(data)
    ax.set_xticks(range(1, len(results) + 1))
    ax.set_xticklabels(list(results.keys()), rotation=25, ha="right")
    ax.set_title(metric.upper() + " per fold" + (" (EUR)" if metric == "mae" else ""))
plt.tight_layout()
plt.savefig("figures/reg_cv_folds.png", dpi=200, bbox_inches="tight")
plt.close()


# --- Figura 6: predicho vs real y residuos del mejor modelo ---
# El modelo final se elige por la CV (no por el test, para no hacer trampa)
best_name = cv_table.iloc[0]["model"]
print("selected model (best CV MAE):", best_name)
best_model = final_models[best_name]
y_pred = preds[best_name]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(y_test, y_pred, s=8, alpha=0.4)
lims = [10, max(y_test.max(), y_pred.max())]
axes[0].plot(lims, lims, "k--", label="Perfect prediction")
axes[0].set_xscale("log"); axes[0].set_yscale("log")
axes[0].set_xlabel("Real price (EUR, log scale)"); axes[0].set_ylabel("Predicted price (EUR, log scale)")
axes[0].set_title("Predicted vs real (%s, test)" % best_name)
axes[0].legend()

resid = np.log1p(y_test) - np.log1p(y_pred)
axes[1].scatter(np.log1p(y_pred), resid, s=8, alpha=0.4)
axes[1].axhline(0, color="k", ls="--")
axes[1].set_xlabel("log(1 + predicted price)"); axes[1].set_ylabel("Residual (log scale)")
axes[1].set_title("Residuals (%s, test)" % best_name)
plt.tight_layout()
plt.savefig("figures/reg_pred_vs_real.png", dpi=200, bbox_inches="tight")
plt.close()


# --- Figura 7: importancia por permutacion del mejor modelo ---
pi = permutation_importance(best_model, X_test, y_test, scoring="neg_mean_absolute_error",
                            n_repeats=10, random_state=42, n_jobs=-1)
importance = pd.Series(pi.importances_mean, index=X_test.columns).sort_values()
importance.to_csv("regression_importance.csv")
importance.tail(12).plot.barh(figsize=(7, 5))
plt.xlabel("Increase in MAE (EUR) when the feature is shuffled")
plt.title("Permutation importance (%s, test)" % best_name)
plt.tight_layout()
plt.savefig("figures/reg_importance.png", dpi=200, bbox_inches="tight")
plt.close()


# --- CV repetida con todos los datos (otra semilla), como en clasificacion ---
cv_repeat = GroupKFold(n_splits=5, shuffle=True, random_state=7)
rows = []
for name, gs in results.items():
    s = cross_validate(clone(gs.best_estimator_), X, y, groups=groups,
                       cv=cv_repeat, scoring=scoring, n_jobs=-1)
    row = {"model": name}
    for m in scoring:
        v = -s["test_" + m] if m != "r2" else s["test_" + m]
        row[m] = "%.3f +- %.3f" % (v.mean(), v.std())
    rows.append(row)
repeat_table = pd.DataFrame(rows)
print(repeat_table.to_string(index=False))
repeat_table.to_csv("regression_repeated_cv_results.csv", index=False)
