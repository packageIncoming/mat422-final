"""Stage 1 of the plan (exploratory analysis) and two items the plan promised that no other script covers.

Writes figures 15 to 18, the tables behind them, and MAPE on raw price for the H2 models.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from h1_baseline_ols import NUTRIENTS, load, split
from make_figures import BLUE, DIVERGING, GRAY, INK, INK2, NICE, cell_grid, header, save, signed


def price_by_group(df):
    stats = {}
    for col in ["price_100g", "price_per_g_protein"]:
        q = df.groupby("group")[col].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()
        q.columns = [f"{col}_p{int(c * 100)}" for c in q.columns]
        stats[col] = q
    out = pd.concat([df.groupby("group").size().rename("n"), *stats.values()], axis=1)
    out = out.sort_values("price_100g_p50")
    out.to_csv("results/eda_price_by_group.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    y = np.arange(len(out))
    panels = [("price_100g", "Price per 100 g ($, log scale)"), ("price_per_g_protein", "Price per gram of protein ($, log scale)")]
    for ax, (col, label) in zip(axes, panels):
        ax.hlines(y, out[f"{col}_p10"], out[f"{col}_p90"], color=GRAY, lw=1.5)
        ax.hlines(y, out[f"{col}_p25"], out[f"{col}_p75"], color=BLUE, lw=5)
        ax.scatter(out[f"{col}_p50"], y, s=28, color="white", edgecolor=INK, linewidth=1, zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{g} ({n:,})" for g, n in zip(out.index, out.n)])
    header(fig, "The ranking of food groups depends on the denominator. Meat is costly per 100 g and the cheapest protein",
           "Median (dot), middle half (thick bar) and middle 80% (thin line) of each food group. Groups are sorted by price per 100 g.")
    save(fig, "fig15_eda_price_by_group")


def nutrient_correlations(df):
    corr = df[NUTRIENTS].corr()
    corr.to_csv("results/eda_nutrient_correlations.csv")
    names = [NICE[c] for c in NUTRIENTS]
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    cell_grid(ax, len(names), len(names))
    for i in range(len(names)):
        for j in range(len(names)):
            v = corr.iloc[i, j]
            ax.text(j, i, signed(v, ".2f"), ha="center", va="center", fontsize=9, color="white" if abs(v) > 0.6 else INK)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    header(fig, "Calories move with fat and carbohydrates. Sodium moves with nothing",
           "Correlation between the seven label values per 100 g. Red is positive, blue is negative.")
    save(fig, "fig16_eda_nutrient_correlations")


def protein_vs_price(df):
    x, y = df.protein_100g, df.log_price_100g
    rows = [{"pair": "protein per 100 g, log price per 100 g", "pearson": x.corr(y), "spearman": x.corr(y, method="spearman")}]
    for col in NUTRIENTS:
        rows.append({"pair": f"{col}, log price per 100 g", "pearson": df[col].corr(y),
                     "spearman": df[col].corr(y, method="spearman")})
    pd.DataFrame(rows[1:]).to_csv("results/eda_nutrient_price_correlations.csv", index=False)

    bins = pd.cut(x, [0, 1, 2.5, 5, 7.5, 10, 15, 20, 30, 80], include_lowest=True)
    med = df.groupby(bins, observed=True).agg(protein=("protein_100g", "median"), log_price=("log_price_100g", "median"))
    shown = df.sample(6000, random_state=422)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(shown.protein_100g, np.exp(shown.log_price_100g), s=5, color=GRAY, alpha=0.35, linewidth=0)
    ax.plot(med.protein, np.exp(med.log_price), color=BLUE, lw=2, marker="o", markersize=5, markeredgecolor="white")
    ax.set_yscale("log")
    ax.set_xlim(-1, 50)
    ax.set_xlabel("Protein (g per 100 g)")
    ax.set_ylabel("Price per 100 g ($, log scale)")
    ax.text(med.protein.iloc[-1] + 1, np.exp(med.log_price.iloc[-1]), "median", color=BLUE, va="center", fontsize=9)
    header(fig, f"More protein goes with a higher price per 100 g (rank correlation {rows[0]['spearman']:.2f})",
           "Each dot is one product (6,000 shown). The line is the median price in nine protein bands.")
    save(fig, "fig17_eda_protein_vs_price")


def components_by_group(df):
    train, _ = split(df)
    mean, sd = train[NUTRIENTS].mean(), train[NUTRIENTS].std(ddof=0)
    _, _, vt = np.linalg.svd(((train[NUTRIENTS] - mean) / sd).to_numpy(), full_matrices=False)
    scores = ((df[NUTRIENTS] - mean) / sd).to_numpy() @ vt[:2].T
    if (vt[0] @ np.ones(len(NUTRIENTS))) < 0:
        scores[:, 0] *= -1
    groups = [g for g in df.group.value_counts().index if g != "Other"]
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.2), sharex=True, sharey=True)
    lim_x, lim_y = np.percentile(scores[:, 0], [0.5, 99.5]), np.percentile(scores[:, 1], [0.5, 99.5])
    for ax, g in zip(axes.ravel(), groups):
        inside = (df.group == g).to_numpy()
        ax.scatter(scores[~inside, 0], scores[~inside, 1], s=2, color=GRAY, alpha=0.15, linewidth=0, rasterized=True)
        ax.scatter(scores[inside, 0], scores[inside, 1], s=3, color=BLUE, alpha=0.5, linewidth=0, rasterized=True)
        ax.set_title(g, fontsize=8.5, color=INK2, loc="left")
        ax.set_xlim(lim_x)
        ax.set_ylim(lim_y)
    for ax in axes[-1]:
        ax.set_xlabel("Component 1")
    for ax in axes[:, 0]:
        ax.set_ylabel("Component 2")
    header(fig, "Food groups overlap in the space of the first two components",
           "Every product on components 1 and 2. Each panel colors one of the 12 food groups blue and leaves the rest gray.")
    save(fig, "fig18_h3_components_by_group")


def mape():
    pred = pd.read_csv("results/h2_test_predictions.csv")
    rows = []
    for model in ["ridge", "boosting"]:
        err = np.abs(np.exp(pred[model] - pred.actual) - 1)
        rows.append({"model": model, "mape_raw_price": err.mean(), "median_ape_raw_price": err.median(),
                     "share_within_25pct": (err <= 0.25).mean()})
    out = pd.DataFrame(rows)
    out.to_csv("results/mape.csv", index=False)
    print(out.round(4).to_string(index=False))


def energy_adjusted(df):
    """The Drewnowski check. Nutrients only, calories included, no category and no package size."""
    import statsmodels.api as sm
    train, _ = split(df)
    X = train[NUTRIENTS]
    X = sm.add_constant((X - X.mean()) / X.std(ddof=0))
    fit = sm.OLS(train.log_price_100g, X).fit().get_robustcov_results("HC3")
    out = pd.DataFrame({"feature": X.columns, "coef": fit.params, "se_hc3": fit.bse, "p_hc3": fit.pvalues}).iloc[1:]
    out.to_csv("results/eda_energy_adjusted_coefs.csv", index=False)
    print(out.round(4).to_string(index=False))


def main():
    df = load(False)
    groups = pd.read_csv("data/category_groups.csv").set_index("food_category").group
    df["group"] = df.food_category.map(groups).fillna("Other")
    price_by_group(df[df.group != "Other"])
    nutrient_correlations(df)
    protein_vs_price(df)
    components_by_group(df)
    energy_adjusted(df)
    mape()


if __name__ == "__main__":
    main()
