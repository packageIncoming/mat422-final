"""H2. Does gradient boosting beat the best linear model by at least 0.05 R²?

    python src/h2_boosting.py
    python src/h2_boosting.py --verified    # only rows whose weight and label were both confirmed
"""
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from h1_baseline_ols import NUTRIENTS, SEED, TARGET, load, r2, split

NUMERIC = NUTRIENTS + ["log_package_g", "is_liquid"]
THRESHOLD = 0.05
MACROS = ["protein_100g", "fat_100g", "carbohydrates_100g"]
BRAND_REPEATS = 3


def group_folds(groups, seed, n_splits=5):
    """Folds that keep each group together, built by hand so they are the same on every machine."""
    groups = np.asarray(groups, dtype=str)
    names = np.unique(groups)
    order = np.random.RandomState(seed).permutation(len(names))
    fold_of = dict(zip(names[order], np.arange(len(names)) % n_splits))
    fold = np.array([fold_of[g] for g in groups])
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(n_splits)]


def brand_of(df):
    return df.kroger_brand.fillna(df.brand_name).fillna("unknown").to_numpy()


def label_key(df):
    cols = ["category", "package_g"] + [f for f in NUMERIC if f.endswith("_100g")]
    return df[cols].round(2).astype(str).agg("|".join, axis=1).to_numpy()


def linear(model, numeric=NUMERIC):
    pre = ColumnTransformer([("num", StandardScaler(), numeric),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), ["category"])])
    return make_pipeline(pre, model)


def boosting(numeric=NUMERIC, **params):
    encode = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    pre = ColumnTransformer([("cat", encode, ["category"]), ("num", "passthrough", numeric)])
    model = HistGradientBoostingRegressor(categorical_features=[0], max_iter=1000, early_stopping=True,
                                          n_iter_no_change=20, validation_fraction=0.1, random_state=SEED, **params)
    return make_pipeline(pre, model)


def scores(y, pred, shelf):
    resid = y - pred
    return {"r2": r2(y, resid), "r2_shelf_price": r2(shelf, resid),
            "rmse": np.sqrt(np.mean(resid ** 2)), "mae": np.mean(np.abs(resid))}


def bootstrap_gap(y, resid_a, resid_b, rng, n=1000):
    gaps = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        gaps.append(r2(y[i], resid_b[i]) - r2(y[i], resid_a[i]))
    gaps = np.array(gaps)
    return np.percentile(gaps, 2.5), np.percentile(gaps, 97.5), (gaps >= THRESHOLD).mean()


def cluster_bootstrap_gap(y, resid_a, resid_b, groups, rng, n=1000):
    """Bootstrap the R² gap by resampling whole groups, so the rows of one brand stay together."""
    key = np.arange(len(y)) if groups is None else np.asarray(groups)
    sums = pd.DataFrame({"g": key, "n": 1.0, "y": y, "yy": y ** 2, "a": resid_a ** 2, "b": resid_b ** 2}) \
        .groupby("g").sum().to_numpy()
    gaps = []
    for _ in range(n):
        s = sums[rng.integers(0, len(sums), len(sums))].sum(0)
        gaps.append((s[3] - s[4]) / (s[2] - s[1] ** 2 / s[0]))
    gaps = np.array(gaps)
    return np.percentile(gaps, 2.5), np.percentile(gaps, 97.5), (gaps >= THRESHOLD).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verified", action="store_true")
    a = ap.parse_args()
    tag = "_verified" if a.verified else ""
    rng = np.random.default_rng(SEED)

    df = load(a.verified)
    train, test = split(df)
    y_train, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()
    shelf = np.log(test.price.to_numpy())
    cv = KFold(5, shuffle=True, random_state=SEED)

    ols_cv = cross_val_score(linear(LinearRegression()), train, y_train, cv=cv, scoring="r2")
    ridge = GridSearchCV(linear(Ridge()), {"ridge__alpha": np.logspace(-2, 3, 11)}, cv=cv, scoring="r2")
    ridge.fit(train, y_train)
    alpha = ridge.best_params_["ridge__alpha"]
    ridge_cv = ridge.cv_results_["mean_test_score"][ridge.best_index_]
    ridge_sd = ridge.cv_results_["std_test_score"][ridge.best_index_]
    ols = linear(LinearRegression()).fit(train, y_train)
    best_name = "ridge" if ridge_cv >= ols_cv.mean() else "OLS"
    best_linear = ridge.best_estimator_ if best_name == "ridge" else ols
    print(f"OLS cv R2 {ols_cv.mean():.4f}, ridge cv R2 {ridge_cv:.4f} at alpha {alpha:g}, best linear is {best_name}")

    grid = {"histgradientboostingregressor__learning_rate": [0.05, 0.1],
            "histgradientboostingregressor__max_leaf_nodes": [15, 31, 63]}
    gbt = GridSearchCV(boosting(), grid, cv=cv, scoring="r2")
    gbt.fit(train, y_train)
    params = {k.split("__")[1]: v for k, v in gbt.best_params_.items()}
    gbt_cv = gbt.cv_results_["mean_test_score"][gbt.best_index_]
    gbt_sd = gbt.cv_results_["std_test_score"][gbt.best_index_]
    n_trees = gbt.best_estimator_[-1].n_iter_
    print(f"boosting cv R2 {gbt_cv:.4f} with {params}, {n_trees} trees")
    pd.DataFrame(gbt.cv_results_)[["params", "mean_test_score", "std_test_score"]] \
        .to_csv(f"results/h2_boosting_grid{tag}.csv", index=False)

    base_cols = ["log_package_g", "is_liquid"]
    gbt_base = boosting(base_cols, **params).fit(train, y_train)
    lin_base = linear(Ridge(alpha=alpha) if best_name == "ridge" else LinearRegression(), base_cols).fit(train, y_train)

    preds = {
        "linear, category + package size": lin_base.predict(test),
        "OLS, full": ols.predict(test),
        f"ridge, full (alpha {alpha:g})": ridge.best_estimator_.predict(test),
        "boosting, category + package size": gbt_base.predict(test),
        "boosting, full": gbt.best_estimator_.predict(test),
    }
    cv_r2 = {"OLS, full": (ols_cv.mean(), ols_cv.std()), f"ridge, full (alpha {alpha:g})": (ridge_cv, ridge_sd),
             "boosting, full": (gbt_cv, gbt_sd)}
    rows = []
    for name, pred in preds.items():
        row = {"model": name, **scores(y_test, pred, shelf)}
        row["cv_r2_mean"], row["cv_r2_sd"] = cv_r2.get(name, (np.nan, np.nan))
        rows.append(row)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(f"results/h2_metrics{tag}.csv", index=False)
    print(metrics.round(4).to_string(index=False))

    linear_key = f"ridge, full (alpha {alpha:g})" if best_name == "ridge" else "OLS, full"
    e_lin, e_gbt = y_test - preds[linear_key], y_test - preds["boosting, full"]
    e_lin_base, e_gbt_base = y_test - preds["linear, category + package size"], y_test - preds["boosting, category + package size"]
    gap_rows = []
    for label, target, ea, eb in (
            ("boosting vs best linear, price per 100 g", y_test, e_lin, e_gbt),
            ("boosting vs best linear, shelf price", shelf, e_lin, e_gbt),
            ("nutrients in the linear model, price per 100 g", y_test, e_lin_base, e_lin),
            ("nutrients in boosting, price per 100 g", y_test, e_gbt_base, e_gbt),
            ("nutrients in boosting, shelf price", shelf, e_gbt_base, e_gbt)):
        lo, hi, share = bootstrap_gap(target, ea, eb, rng)
        gap_rows.append({"comparison": label, "r2_gain": r2(target, eb) - r2(target, ea),
                         "ci_low": lo, "ci_high": hi, "share_of_resamples_at_or_above_0.05": share})
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(f"results/h2_gap{tag}.csv", index=False)
    pd.DataFrame({"upc": test.upc, "category": test.category, "actual": y_test, "ridge": preds[linear_key],
                  "boosting": preds["boosting, full"]}).to_csv(f"results/h2_test_predictions{tag}.csv", index=False)
    print(gaps.round(4).to_string(index=False))
    h2 = gaps.r2_gain.iloc[0]
    print(f"\nH2 on the registered target: gain {h2:.4f}, threshold {THRESHOLD}, "
          f"{'SUPPORTED' if h2 >= THRESHOLD else 'NOT SUPPORTED'}")

    y_all = df[TARGET].to_numpy()
    twins, brand = label_key(df), brand_of(df)
    rng_splits = np.random.default_rng(SEED + 1)
    folds = [("random folds", 1, cv, None), ("identical products kept together", 1, group_folds(twins, SEED), twins)]
    folds += [("brands kept together", i + 1, group_folds(brand, SEED + i), brand) for i in range(BRAND_REPEATS)]
    lin_model = linear(Ridge(alpha=alpha) if best_name == "ridge" else LinearRegression())
    split_rows = []
    for name, repeat, splitter, groups in folds:
        p_lin = cross_val_predict(lin_model, df, y_all, cv=splitter)
        p_gbt = cross_val_predict(boosting(**params), df, y_all, cv=splitter)
        lo, hi, share = cluster_bootstrap_gap(y_all, y_all - p_lin, y_all - p_gbt, groups, rng_splits)
        split_rows.append({"split": name, "repeat": repeat, "linear_r2": r2(y_all, y_all - p_lin),
                           "boosting_r2": r2(y_all, y_all - p_gbt),
                           "gain": r2(y_all, y_all - p_gbt) - r2(y_all, y_all - p_lin), "ci_low": lo, "ci_high": hi,
                           "share_of_resamples_at_or_above_0.05": share})
    splits = pd.DataFrame(split_rows)
    splits.to_csv(f"results/h2_splits{tag}.csv", index=False)
    print("\nout-of-fold R2 over the whole dataset, three ways of making the folds")
    print(splits.round(4).to_string(index=False))
    held_out = splits[splits.split == "brands kept together"]
    print(f"brands kept together, mean of {BRAND_REPEATS} repeats: linear {held_out.linear_r2.mean():.4f}, "
          f"boosting {held_out.boosting_r2.mean():.4f}, gain {held_out.gain.mean():.4f} "
          f"(repeats from {held_out.gain.min():.4f} to {held_out.gain.max():.4f})")

    imp = permutation_importance(gbt.best_estimator_, test, y_test, n_repeats=10, random_state=SEED,
                                 scoring="r2")
    columns = list(test.columns)
    used = ["category"] + NUMERIC
    importance = pd.DataFrame({"feature": used, "r2_drop": [imp.importances_mean[columns.index(c)] for c in used],
                               "sd": [imp.importances_std[columns.index(c)] for c in used]}) \
        .sort_values("r2_drop", ascending=False)
    importance.to_csv(f"results/h2_importance{tag}.csv", index=False)
    print("\npermutation importance of the boosting model on the test set")
    print(importance.round(4).to_string(index=False))

    pre = ridge.best_estimator_[0]
    X = pre.transform(train)
    coefs = ridge.best_estimator_[-1].coef_[:len(NUMERIC)]
    top = []
    rng_macro = np.random.default_rng(SEED + 2)
    for _ in range(500):
        i = rng_macro.integers(0, X.shape[0], X.shape[0])
        b = Ridge(alpha=alpha).fit(X[i], y_train[i]).coef_[:len(NUMERIC)]
        top.append(MACROS[int(np.argmax([b[NUMERIC.index(m)] for m in MACROS]))])
    top = pd.Series(top).value_counts(normalize=True)
    top.rename_axis("largest_macro").rename("share_of_refits").to_csv(f"results/h2_macro_bootstrap{tag}.csv")
    ridge_coefs = pd.DataFrame({"feature": NUMERIC, "ridge_coef": coefs,
                                "ols_coef": ols[-1].coef_[:len(NUMERIC)]})
    ridge_coefs.to_csv(f"results/h2_ridge_coefs{tag}.csv", index=False)
    print("\nstandardized coefficients")
    print(ridge_coefs.round(4).to_string(index=False))
    print("largest macro coefficient across 500 bootstrap refits of ridge:", top.round(3).to_dict())

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].scatter(preds["boosting, full"], y_test, s=3, alpha=0.3)
    lim = [y_test.min(), y_test.max()]
    ax[0].plot(lim, lim, color="k", lw=1)
    ax[0].set(xlabel="predicted log(price per 100 g)", ylabel="actual", title="Boosting, test set")
    order = importance.iloc[::-1]
    ax[1].barh(order.feature, order.r2_drop, xerr=order.sd)
    ax[1].set(xlabel="drop in test R² when the feature is shuffled", title="Permutation importance")
    fig.tight_layout()
    fig.savefig(f"figures/h2_boosting{tag}.png", dpi=150)


if __name__ == "__main__":
    main()
