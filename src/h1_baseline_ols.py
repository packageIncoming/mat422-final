"""H1. Category-mean baseline and OLS via QR on log(price per 100 g).

    python src/h1_baseline_ols.py
    python src/h1_baseline_ols.py --verified    # only rows whose weight and label were both confirmed
"""
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.stats as st
import statsmodels.api as sm
from sklearn.model_selection import KFold, train_test_split
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

SEED = 422
MIN_CATEGORY = 10
NUTRIENTS = ["protein_100g", "fat_100g", "carbohydrates_100g", "fiber_100g",
             "sugars_100g", "sodium_100g", "calories_100g"]
TARGET = "log_price_100g"


def design(df, cols, categories=None, stats=None):
    X = df[cols].to_numpy(float)
    if stats is None:
        stats = (X.mean(0), X.std(0))
    X = (X - stats[0]) / stats[1]
    names = list(cols)
    parts = [np.ones((len(df), 1)), X]
    if categories is not None:
        dummies = np.column_stack([(df.category == c).to_numpy(float) for c in categories[1:]])
        parts.append(dummies)
        names += list(categories[1:])
    return np.hstack(parts), ["intercept"] + names, stats


def ols_qr(X, y):
    Q, R = np.linalg.qr(X)
    return np.linalg.solve(R, Q.T @ y)


def r2(y, resid):
    return 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))


def scores(y, pred, shelf=None):
    resid = y - pred
    out = {"r2": r2(y, resid)}
    if shelf is not None:
        out["r2_shelf_price"] = r2(shelf, resid)
    out.update({"rmse": np.sqrt(np.mean(resid ** 2)), "mae": np.mean(np.abs(resid))})
    return out


def category_mean(train, test):
    means = train.groupby("category")[TARGET].mean()
    return test.category.map(means).fillna(train[TARGET].mean()).to_numpy()


def fit_predict(train, test, cols, use_category):
    cats = sorted(train.category.unique()) if use_category else None
    Xtr, names, stats = design(train, cols, cats)
    Xte, _, _ = design(test, cols, cats, stats)
    beta = ols_qr(Xtr, train[TARGET].to_numpy())
    return Xte @ beta, beta, names, Xtr


def load(verified=False):
    df = pd.read_parquet("data/dataset.parquet")
    if verified:
        df = df[df.verified].copy()
    counts = df.food_category.value_counts()
    small = df.food_category.isna() | df.food_category.map(counts).lt(MIN_CATEGORY)
    df["category"] = df.food_category.where(~small, "Other")
    print(f"{len(df)} rows, {df.category.nunique()} categories, {int(small.sum())} rows moved to Other")
    return df


def split(df):
    return train_test_split(df, test_size=0.2, random_state=SEED, stratify=df.category)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verified", action="store_true")
    a = ap.parse_args()
    tag = "_verified" if a.verified else ""

    df = load(a.verified)
    train, test = split(df)
    numeric = NUTRIENTS + ["log_package_g", "is_liquid"]
    specs = {
        "nutrients only": (NUTRIENTS + ["is_liquid"], False),
        "package size only": (["log_package_g"], False),
        "nutrients + package size": (numeric, False),
        "category + package size (baseline)": (["log_package_g", "is_liquid"], True),
        "full (nutrients + package size + category)": (numeric, True),
    }

    rows = []
    y_test = test[TARGET].to_numpy()
    shelf = np.log(test.price.to_numpy())
    preds = {}
    rows.append({"model": "global mean", "params": 1,
                 **scores(y_test, np.full(len(test), train[TARGET].mean()), shelf)})
    rows.append({"model": "category mean", "params": train.category.nunique(),
                 **scores(y_test, category_mean(train, test), shelf)})
    for name, (cols, use_cat) in specs.items():
        pred, beta, names, Xtr = fit_predict(train, test, cols, use_cat)
        preds[name] = pred
        rows.append({"model": "OLS " + name, "params": len(beta), **scores(y_test, pred, shelf)})

    kf = KFold(5, shuffle=True, random_state=SEED)
    cv = {r["model"]: [] for r in rows[1:]}
    for a, b in kf.split(train):
        tr, va = train.iloc[a], train.iloc[b]
        yv = va[TARGET].to_numpy()
        cv["category mean"].append(scores(yv, category_mean(tr, va))["r2"])
        for name, (cols, use_cat) in specs.items():
            cv["OLS " + name].append(scores(yv, fit_predict(tr, va, cols, use_cat)[0])["r2"])
    for r in rows[1:]:
        r["cv_r2_mean"], r["cv_r2_sd"] = np.mean(cv[r["model"]]), np.std(cv[r["model"]])
    metrics = pd.DataFrame(rows)
    metrics.to_csv(f"results/h1_metrics{tag}.csv", index=False)
    print(metrics.round(4).to_string(index=False))

    base = y_test - preds["category + package size (baseline)"]
    full = y_test - preds["full (nutrients + package size + category)"]
    rng = np.random.default_rng(SEED)
    gaps = []
    for _ in range(1000):
        i = rng.integers(0, len(y_test), len(y_test))
        gaps.append(r2(y_test[i], full[i]) - r2(y_test[i], base[i]))
    gap = r2(y_test, full) - r2(y_test, base)
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    print(f"\nR2 gain from the nutrients over category + package size: {gap:.4f} (95% bootstrap CI {lo:.4f} to {hi:.4f})")
    print(f"test RMSE {np.sqrt(np.mean(base ** 2)):.4f} -> {np.sqrt(np.mean(full ** 2)):.4f}")
    pd.DataFrame([{"comparison": "full vs category + package size", "r2_gain": gap, "ci_low": lo, "ci_high": hi}]) \
        .to_csv(f"results/h1_nutrient_gain{tag}.csv", index=False)

    pred, beta, names, Xtr = fit_predict(train, test, numeric, True)
    y_train = train[TARGET].to_numpy()
    fit = sm.OLS(y_train, Xtr).fit()
    assert np.allclose(fit.params, beta, atol=1e-6)
    robust = fit.get_robustcov_results("HC3")
    coefs = pd.DataFrame({"feature": names, "coef": beta, "se_hc3": robust.bse, "p_hc3": robust.pvalues})
    coefs.to_csv(f"results/h1_coefs{tag}.csv", index=False)
    k = len(numeric) + 1
    print("\nstandardized coefficients, full model")
    print(coefs.iloc[1:k].round(4).to_string(index=False))
    cat = coefs.iloc[k:].sort_values("coef")
    print(f"\nreference category: {sorted(train.category.unique())[0]}")
    print("cheapest categories given the label\n", cat.head(8)[["feature", "coef"]].round(2).to_string(index=False))
    print("most expensive categories given the label\n", cat.tail(8)[["feature", "coef"]].round(2).to_string(index=False))

    Xn = Xtr[:, :k]
    vif = pd.Series([variance_inflation_factor(Xn, i) for i in range(1, k)], index=numeric)
    print("\nVIF\n", vif.round(1).to_string())
    print("condition number of the numeric block", round(np.linalg.cond(Xn), 1))
    bp = het_breuschpagan(fit.resid, Xtr)
    print(f"Breusch-Pagan LM={bp[0]:.0f} p={bp[1]:.2g}")
    print(f"train residual skew={st.skew(fit.resid):.2f} excess kurtosis={st.kurtosis(fit.resid):.2f}")

    contrast = np.zeros(len(names))
    contrast[list(names).index("protein_100g")], contrast[list(names).index("fat_100g")] = 1, -1
    t = robust.t_test(contrast)
    size_coef = beta[list(names).index("log_package_g")] / train.log_package_g.std(ddof=0)
    tests = {"protein_minus_fat": float(np.ravel(t.effect)[0]), "protein_minus_fat_se": float(np.ravel(t.sd)[0]),
             "protein_minus_fat_p": float(np.ravel(t.pvalue)[0]), "shelf_price_elasticity_to_package_size": 1 + size_coef,
             "breusch_pagan_lm": bp[0], "breusch_pagan_p": bp[1], "max_vif": vif.max(),
             "condition_number": np.linalg.cond(Xn), "residual_skew": st.skew(fit.resid),
             "residual_excess_kurtosis": st.kurtosis(fit.resid)}
    pd.Series(tests).rename_axis("quantity").rename("value").to_csv(f"results/h1_tests{tag}.csv")
    print(f"protein minus fat {tests['protein_minus_fat']:.4f} (p={tests['protein_minus_fat_p']:.2f}), "
          f"shelf price elasticity to package size {tests['shelf_price_elasticity_to_package_size']:.3f}")

    resid = y_test - pred
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ax[0].scatter(pred, y_test, s=3, alpha=0.3)
    lim = [y_test.min(), y_test.max()]
    ax[0].plot(lim, lim, color="k", lw=1)
    ax[0].set(xlabel="predicted log(price per 100 g)", ylabel="actual", title="Full OLS, test set")
    ax[1].scatter(pred, resid, s=3, alpha=0.3)
    ax[1].axhline(0, color="k", lw=1)
    ax[1].set(xlabel="predicted", ylabel="residual", title="Residuals vs fitted")
    st.probplot(resid, plot=ax[2])
    ax[2].set_title("Q-Q plot of residuals")
    fig.tight_layout()
    fig.savefig(f"figures/h1_diagnostics{tag}.png", dpi=150)

    out = test[["upc", "description", "kroger_description", "category", "price", "package_g", "price_100g"]].copy()
    out["predicted_price_100g"] = np.exp(pred)
    out["residual"] = resid
    out.to_csv(f"results/h1_test_predictions{tag}.csv", index=False)
    by_cat = out.groupby("category").residual.agg(["mean", "std", "count"])
    print("\ntest residual sd by category, largest\n", by_cat[by_cat["count"] >= 20].sort_values("std").tail(6).round(2).to_string())
    worst = out.reindex(out.residual.abs().sort_values(ascending=False).index).head(12)
    pd.set_option("display.width", 220, "display.max_colwidth", 48)
    print("\nlargest test errors\n", worst[["kroger_description", "category", "price", "package_g", "price_100g", "predicted_price_100g"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
