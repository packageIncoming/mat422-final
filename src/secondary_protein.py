"""Secondary questions from the plan.

  1. Which categories are priced above or below what their label predicts?
  2. How does the picture change when the target is price per gram of protein?
  3. Logistic regression: is a product a cheap source of protein (below the median price per gram)?

    python src/secondary_protein.py
    python src/secondary_protein.py --verified
"""
import argparse
import ast

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from h1_baseline_ols import NUTRIENTS, SEED, load, r2, split
from h2_boosting import NUMERIC, boosting, brand_of, group_folds, linear

MIN_ROWS = 40
PROTEIN = "log_price_per_g_protein"


def label_only_boosting(params):
    """Boosting on the label and package size, with no category."""
    pre = ColumnTransformer([("num", "passthrough", NUMERIC)])
    model = HistGradientBoostingRegressor(max_iter=1000, early_stopping=True, n_iter_no_change=20,
                                          validation_fraction=0.1, random_state=SEED, **params)
    return make_pipeline(pre, model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verified", action="store_true")
    a = ap.parse_args()
    tag = "_verified" if a.verified else ""

    df = load(a.verified)
    try:
        grid = pd.read_csv(f"results/h2_boosting_grid{tag}.csv")
        params = ast.literal_eval(grid.loc[grid.mean_test_score.idxmax(), "params"])
        params = {key.split("__")[1]: v for key, v in params.items()}
    except FileNotFoundError:
        params = {"learning_rate": 0.1, "max_leaf_nodes": 63}
    cv = KFold(5, shuffle=True, random_state=SEED)
    label_only = lambda: label_only_boosting(params)

    train, test = split(df)
    y = test.log_price_100g.to_numpy()
    rows = []
    for name, model in (("boosting, category + package size", boosting(["log_package_g", "is_liquid"], **params)),
                        ("boosting, label + package size, no category", label_only()),
                        ("boosting, label + package size + category", boosting(**params))):
        resid = y - model.fit(train, train.log_price_100g).predict(test)
        rows.append({"model": name, "r2": r2(y, resid), "r2_shelf_price": r2(np.log(test.price.to_numpy()), resid)})
    y_all = df.log_price_100g.to_numpy()
    held_out = group_folds(brand_of(df), SEED)
    for row, model in zip(rows, (boosting(["log_package_g", "is_liquid"], **params), label_only(), boosting(**params))):
        row["r2_brands_held_out"] = r2(y_all, y_all - cross_val_predict(model, df, y_all, cv=held_out))
    versus = pd.DataFrame(rows)
    versus.to_csv(f"results/secondary_label_vs_category{tag}.csv", index=False)
    print("R2 on log(price per 100 g): the label against the category")
    print(versus.round(4).to_string(index=False))
    print()

    df["resid_100g"] = df.log_price_100g - cross_val_predict(label_only(), df, df.log_price_100g, cv=cv)
    pro = df[df[PROTEIN].notna()].copy()
    pro["resid_protein"] = pro[PROTEIN] - cross_val_predict(label_only(), pro, pro[PROTEIN], cv=cv)
    print(f"label-only boosting, out of fold: R2 {r2(df.log_price_100g.to_numpy(), df.resid_100g.to_numpy()):.4f} on price per 100 g, "
          f"{r2(pro[PROTEIN].to_numpy(), pro.resid_protein.to_numpy()):.4f} on price per gram of protein ({len(pro)} rows with protein)")

    cat = df.groupby("category").agg(n=("price_100g", "size"), median_price_100g=("price_100g", "median"),
                                     premium_100g=("resid_100g", lambda s: np.exp(s.mean())))
    cat_pro = pro.groupby("category").agg(n_protein=("price_per_g_protein", "size"),
                                          median_price_per_g_protein=("price_per_g_protein", "median"),
                                          median_protein_100g=("protein_100g", "median"),
                                          premium_protein=("resid_protein", lambda s: np.exp(s.mean())))
    cat = cat.join(cat_pro)
    cat = cat[(cat.n >= MIN_ROWS) & (cat.index != "Other")]
    cat.to_csv(f"results/secondary_categories{tag}.csv")
    both = cat[cat.n_protein >= MIN_ROWS]
    pd.set_option("display.width", 200)
    print(f"\n{len(cat)} categories with at least {MIN_ROWS} products, {len(both)} of them with at least {MIN_ROWS} that contain protein")
    print("\npriced furthest below what the label predicts (1.00 = as predicted)")
    print(cat.sort_values("premium_100g").head(8)[["n", "premium_100g"]].round(2).to_string())
    print("\npriced furthest above what the label predicts")
    print(cat.sort_values("premium_100g").tail(8)[["n", "premium_100g"]].round(2).to_string())
    rho_raw = spearmanr(both.median_price_100g, both.median_price_per_g_protein).correlation
    rho_premium = spearmanr(both.premium_100g, both.premium_protein).correlation
    print(f"\nrank correlation across categories, price per 100 g against price per gram of protein: {rho_raw:.3f}")
    print(f"rank correlation of the label-adjusted premiums under the two targets: {rho_premium:.3f}")
    print("\ncheapest protein, median dollars per gram")
    print(both.sort_values("median_price_per_g_protein").head(10)[["n_protein", "median_protein_100g", "median_price_per_g_protein", "median_price_100g"]].round(3).to_string())
    print("\nmost expensive protein")
    print(both.sort_values("median_price_per_g_protein").tail(6)[["n_protein", "median_protein_100g", "median_price_per_g_protein", "median_price_100g"]].round(3).to_string())

    train, test = train[train[PROTEIN].notna()], test[test[PROTEIN].notna()]
    y_train, y_test = train[PROTEIN].to_numpy(), test[PROTEIN].to_numpy()
    shelf = np.log(test.price.to_numpy())
    rows = []
    only_protein = np.polyfit(np.log(train.protein_100g), y_train, 1)
    resid = y_test - np.polyval(only_protein, np.log(test.protein_100g))
    rows.append({"model": "log(protein per 100 g) alone", "r2": r2(y_test, resid), "r2_shelf_price": np.nan})
    for name, model in (("ridge, full", linear(Ridge(alpha=1.0))), ("boosting, full", boosting(**params))):
        resid = y_test - model.fit(train, y_train).predict(test)
        rows.append({"model": name, "r2": r2(y_test, resid), "r2_shelf_price": r2(shelf, resid)})
    models = pd.DataFrame(rows)
    models.to_csv(f"results/secondary_models{tag}.csv", index=False)
    print("\ntest R2 when the target is log(price per gram of protein)")
    print(models.round(4).to_string(index=False))

    cutoff = train.price_per_g_protein.median()
    z_train, z_test = (train.price_per_g_protein < cutoff).astype(int), (test.price_per_g_protein < cutoff).astype(int)
    rows = []
    for name, cols in (("label + size + category", NUMERIC), ("without protein", [c for c in NUMERIC if c != "protein_100g"])):
        clf = linear(LogisticRegression(max_iter=2000), cols).fit(train, z_train)
        p = clf.predict_proba(test)[:, 1]
        rows.append({"features": name, "accuracy": accuracy_score(z_test, p > 0.5), "auc": roc_auc_score(z_test, p),
                     "share_cheap_in_test": z_test.mean()})
        if name.startswith("label"):
            coefs = pd.DataFrame({"feature": cols, "coef": clf[-1].coef_[0][:len(cols)]})
            coefs["odds_ratio_per_sd"] = np.exp(coefs.coef)
            coefs.to_csv(f"results/secondary_logistic_coefs{tag}.csv", index=False)
    logit = pd.DataFrame(rows)
    logit.to_csv(f"results/secondary_logistic{tag}.csv", index=False)
    print(f"\nlogistic regression: is the product below the median of ${cutoff:.3f} per gram of protein")
    print(logit.round(4).to_string(index=False))
    print(coefs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
