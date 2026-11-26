"""Within each category, how much do the nutrients add once package size is known?

    python src/h1_within_category.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from h1_baseline_ols import NUTRIENTS, SEED, TARGET, r2

MIN_ROWS = 150


def oof(df, cols):
    X = df[cols].to_numpy(float)
    y = df[TARGET].to_numpy()
    pred = np.zeros(len(df))
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(X):
        mu, sd = X[a].mean(0), X[a].std(0)
        keep = sd > 0
        Xa = np.column_stack([np.ones(len(a)), (X[a][:, keep] - mu[keep]) / sd[keep]])
        Xb = np.column_stack([np.ones(len(b)), (X[b][:, keep] - mu[keep]) / sd[keep]])
        pred[b] = Xb @ np.linalg.lstsq(Xa, y[a], rcond=None)[0]
    return y - pred


def main():
    df = pd.read_parquet("data/dataset.parquet")
    rows, size_res, full_res, ys = [], [], [], []
    for cat, g in df.groupby("food_category"):
        if len(g) < MIN_ROWS:
            continue
        y = g[TARGET].to_numpy()
        e_size = oof(g, ["log_package_g"])
        e_full = oof(g, ["log_package_g"] + NUTRIENTS)
        rows.append({"category": cat, "n": len(g), "r2_size": r2(y, e_size), "r2_size_nutrients": r2(y, e_full)})
        size_res.append(e_size); full_res.append(e_full); ys.append(y)
    out = pd.DataFrame(rows)
    out["gain"] = out.r2_size_nutrients - out.r2_size
    out = out.sort_values("gain", ascending=False)
    out.to_csv("results/h1_within_category.csv", index=False)
    y, es, ef = map(np.concatenate, (ys, size_res, full_res))
    print(f"{len(out)} categories with at least {MIN_ROWS} products, {len(y)} rows")
    print(f"pooled out-of-fold R2: size per category {r2(y, es):.4f}, plus nutrients per category {r2(y, ef):.4f}")
    print(f"categories where nutrients gain more than 0.05: {(out.gain > 0.05).sum()}, lose: {(out.gain < 0).sum()}")
    pd.set_option("display.width", 200)
    print(out.head(12).round(3).to_string(index=False))
    print(out.tail(6).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
