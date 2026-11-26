"""Draw every figure for the paper from the saved results.

    python src/make_figures.py            # all figures
    python src/make_figures.py 6 7        # only figures 6 and 7

Run the model scripts first. This script fits nothing, it only reads data/ and results/.
"""
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
BLUE, DARK_BLUE, LIGHT_BLUE = "#257de0", "#0f4a96", "#cce3fd"
ORANGE, AQUA, RED, GRAY = "#f47230", "#00b894", "#ec4647", "#b4b4b4"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#eaf3fe", "#b6d5f8", "#6aabf1", "#1b64be"])
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#1b64be", "#84b9f3", "#efefef", "#f29a9a", "#dc3c3d"])
NICE = {"protein_100g": "Protein", "fat_100g": "Fat", "carbohydrates_100g": "Carbohydrates", "fiber_100g": "Fiber",
        "sugars_100g": "Sugars", "sodium_100g": "Sodium", "calories_100g": "Calories",
        "log_package_g": "Package size (log)", "is_liquid": "Sold as a liquid", "category": "Category",
        "price_100g": "Price"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 9, "figure.facecolor": "white", "savefig.dpi": 200,
})


def signed(value, fmt):
    return format(value, fmt).replace("-", "−")


def cell_grid(ax, n_rows, n_cols):
    ax.tick_params(length=0)
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.hlines(np.arange(0.5, n_rows - 1), -0.5, n_cols - 0.5, color="white", lw=2)
    ax.vlines(np.arange(0.5, n_cols - 1), -0.5, n_rows - 0.5, color="white", lw=2)
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)


def header(fig, title, subtitle, left=0.02):
    height = fig.get_figheight()
    fig.text(left, 1 - 0.22 / height, title, fontsize=12, fontweight="bold", va="top", ha="left")
    fig.text(left, 1 - 0.50 / height, subtitle, fontsize=9.5, color=INK2, va="top", ha="left")


def save(fig, name, top_inches=0.85):
    fig.tight_layout(rect=(0, 0, 1, 1 - top_inches / fig.get_figheight()))
    fig.savefig(f"figures/{name}.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", f"figures/{name}.png")


def fig01():
    log = pd.read_csv("data/filter_log.csv")
    start = log.index[log.step == "joined on UPC"][0]
    steps = log.iloc[start:][~log.iloc[start:].step.str.startswith("of those")].reset_index(drop=True)
    names = ["Matched on UPC", "Sold by unit", "Serving in g or ml", "Serving of 5 g or more", "Same product in both sources",
             "Package weight consistent", "Serving fits in the package", "Label physically possible",
             "USDA label agrees with Kroger's", "Price outliers trimmed"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    y = np.arange(len(steps))[::-1]
    ax.barh(y, steps.rows, height=0.55, color=BLUE)
    for i, (yy, rows) in enumerate(zip(y, steps.rows)):
        drop = "" if i == 0 else f"   −{steps.rows[i - 1] - rows:,}"
        ax.text(rows + 150, yy, f"{rows:,}", va="center", ha="left", fontsize=9)
        ax.text(rows + 2050, yy, drop, va="center", ha="left", fontsize=9, color=INK2)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 26500)
    ax.set_xlabel("Products remaining after each step")
    ax.xaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
    ax.grid(axis="y", visible=False)
    header(fig, f"{steps.rows.iloc[0]:,} matched products become {steps.rows.iloc[-1]:,} after cleaning",
           "Products left after each cleaning step. Grey numbers are the products removed at that step.")
    save(fig, "fig01_data_funnel")


def fig02():
    m = pd.read_csv("results/h1_metrics.csv").set_index("model")
    rows = [("Category mean", "category mean"), ("Nutrition label only", "OLS nutrients only"),
            ("Package size only", "OLS package size only"), ("Label + package size", "OLS nutrients + package size"),
            ("Category + package size", "OLS category + package size (baseline)"),
            ("Label + package size + category", "OLS full (nutrients + package size + category)")]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.9), gridspec_kw={"width_ratios": [2.1, 1]})
    y = np.arange(len(rows))[::-1]
    values = [m.loc[key, "r2"] for _, key in rows]
    ax[0].barh(y, values, height=0.55, color=[GRAY] * 5 + [BLUE])
    ax[0].axvline(0.60, color=INK2, lw=1)
    for yy, v in zip(y, values):
        ax[0].text(v + 0.012, yy, f"{v:.2f}", va="center", fontsize=9,
                   bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax[0].text(0.605, len(rows) - 0.42, "H1 threshold 0.60", fontsize=8.5, color=INK2, va="bottom")
    ax[0].set_yticks(y, [name for name, _ in rows])
    ax[0].set_xlim(0, 0.9)
    ax[0].set_ylim(-0.6, len(rows) - 0.1)
    ax[0].set_xlabel("Test R², price per 100 g")
    ax[0].set_title("What each linear model knows", loc="left", fontsize=10, color=INK2)
    ax[0].grid(axis="y", visible=False)
    full = m.loc["OLS full (nutrients + package size + category)"]
    ax[1].bar([0, 1], [full.r2, full.r2_shelf_price], width=0.45, color=[BLUE, DARK_BLUE])
    for x, v in zip([0, 1], [full.r2, full.r2_shelf_price]):
        ax[1].text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=9)
    ax[1].axhline(0.60, color=INK2, lw=1)
    ax[1].text(1.42, 0.61, "0.60", fontsize=8.5, color=INK2, ha="right", va="bottom")
    ax[1].set_xticks([0, 1], ["Scored on price\nper 100 g", "Scored on\nshelf price"])
    ax[1].set_ylim(0, 0.9)
    ax[1].set_xlim(-0.6, 1.5)
    ax[1].set_ylabel("Test R²")
    ax[1].set_title("Full model, two yardsticks", loc="left", fontsize=10, color=INK2)
    ax[1].grid(axis="x", visible=False)
    header(fig, f"The linear model clears 0.60 on price per 100 g ({full.r2:.2f}) but not on shelf price ({full.r2_shelf_price:.2f})",
           "Test-set R² of ordinary least squares. The right panel scores the same predictions two ways.")
    save(fig, "fig02_h1_linear_models")


def fig03():
    c = pd.read_csv("results/h1_coefs.csv").iloc[1:10].sort_values("coef").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    y = np.arange(len(c))
    ax.axvline(0, color=AXIS, lw=1)
    ax.errorbar(c.coef, y, xerr=1.96 * c.se_hc3, fmt="none", ecolor=INK2, elinewidth=1.2, capsize=0)
    ax.scatter(c.coef, y, s=42, color=BLUE, zorder=3, edgecolor="white", linewidth=1.2)
    for yy, v in zip(y, c.coef):
        ax.text(0.295, yy, signed(v, "+.3f"), va="center", ha="right", fontsize=9)
    ax.set_yticks(y, [NICE[f] for f in c.feature])
    ax.set_xlim(-0.5, 0.30)
    ax.set_xticks(np.arange(-0.5, 0.21, 0.1))
    ax.set_xlabel("Change in log(price per 100 g) for one standard deviation more of the feature")
    ax.grid(axis="y", visible=False)
    header(fig, "Package size dominates the linear model, and protein and fat are tied",
           "Standardized OLS coefficients with 95% intervals (robust standard errors). Category effects not shown.")
    save(fig, "fig03_h1_coefficients")


def fig04():
    w = pd.read_csv("results/h1_within_category.csv").sort_values("gain").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.8, 8.2))
    y = np.arange(len(w))
    ax.hlines(y, w.r2_size, w.r2_size_nutrients, color=AXIS, lw=1.6, zorder=1)
    ax.scatter(w.r2_size, y, s=30, color=GRAY, zorder=2, label="Package size only", edgecolor="white", linewidth=1)
    ax.scatter(w.r2_size_nutrients, y, s=30, color=BLUE, zorder=3, label="Package size + nutrition label",
               edgecolor="white", linewidth=1)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(y, [f"{c} ({n})" for c, n in zip(w.category, w.n)], fontsize=8.5)
    ax.set_ylim(-0.8, len(w) - 0.2)
    ax.set_xlabel("Out-of-fold R² inside the category")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.5)
    helped = int((w.gain > 0.05).sum())
    header(fig, f"Inside a category the label clearly helps in {helped} of {len(w)}",
           "Each row is one USDA category with at least 150 products (count in brackets). A model is fit inside the category.")
    save(fig, "fig04_h1_within_category", top_inches=0.75)


def fig05():
    p = pd.read_csv("results/h2_test_predictions.csv")
    m = pd.read_csv("results/h2_metrics.csv").set_index("model")
    ridge = [k for k in m.index if k.startswith("ridge")][0]
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.5), sharex=True, sharey=True)
    lim = [p.actual.min() - 0.1, p.actual.max() + 0.1]
    for a, col, color, name, key in ((ax[0], "ridge", GRAY, "Ridge (best linear)", ridge),
                                     (ax[1], "boosting", BLUE, "Gradient boosting", "boosting, full")):
        a.scatter(p[col], p.actual, s=5, color=color, alpha=0.45, linewidth=0)
        a.plot(lim, lim, color=INK, lw=1)
        a.set_title(f"{name}: R² = {m.loc[key, 'r2']:.2f}", loc="left", fontsize=10, color=INK2)
        a.set_xlabel("Predicted log(price per 100 g)")
        a.set_xlim(lim)
        a.set_ylim(lim)
    ax[0].set_ylabel("Actual log(price per 100 g)")
    gap = m.loc["boosting, full", "r2"] - m.loc[ridge, "r2"]
    header(fig, f"Boosting follows price more closely than the best linear model (+{gap:.2f} R²)",
           f"Each dot is one of {len(p):,} test products. Dots on the line are predicted exactly.")
    save(fig, "fig05_h2_predicted_vs_actual")


def fig06():
    s = pd.read_csv("results/h2_splits.csv")
    order = ["random folds", "identical products kept together", "brands kept together"]
    names = ["Random folds", "Identical products\nkept together", "Whole brands\nheld out"]
    mean = s.groupby("split")[["linear_r2", "boosting_r2", "gain"]].mean().loc[order]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(3)[::-1]
    ax[0].hlines(y, mean.linear_r2, mean.boosting_r2, color=AXIS, lw=1.6)
    ax[0].scatter(mean.linear_r2, y, s=46, color=GRAY, zorder=3, label="Ridge", edgecolor="white", linewidth=1.2)
    ax[0].scatter(mean.boosting_r2, y, s=46, color=BLUE, zorder=3, label="Boosting", edgecolor="white", linewidth=1.2)
    for yy, (_, r) in zip(y, mean.iterrows()):
        ax[0].text(r.linear_r2 - 0.008, yy, f"{r.linear_r2:.2f}", ha="right", va="center", fontsize=9)
        ax[0].text(r.boosting_r2 + 0.008, yy, f"{r.boosting_r2:.2f}", ha="left", va="center", fontsize=9)
    ax[0].set_yticks(y, names)
    ax[0].set_xlim(0.62, 0.92)
    ax[0].set_ylim(-0.6, 2.75)
    ax[0].set_xlabel("Out-of-fold R², price per 100 g")
    ax[0].set_title("Level of each model", loc="left", fontsize=10, color=INK2)
    ax[0].grid(axis="y", visible=False)
    ax[0].legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.0))
    ax[1].axvline(0.05, color=INK2, lw=1)
    ax[1].text(0.052, 2.62, "H2 threshold 0.05", fontsize=8.5, color=INK2, va="center")
    for yy, name in zip(y, order):
        rows = s[s.split == name].reset_index(drop=True)
        offsets = np.linspace(0.16, -0.16, len(rows)) if len(rows) > 1 else [0]
        for off, (_, r) in zip(offsets, rows.iterrows()):
            ax[1].plot([r.ci_low, r.ci_high], [yy + off, yy + off], color=INK2, lw=1.2)
            ax[1].scatter(r.gain, yy + off, s=40, color=BLUE, zorder=3, edgecolor="white", linewidth=1.2)
        ax[1].text(rows.ci_high.max() + 0.006, yy, f"+{rows.gain.mean():.3f}", va="center", fontsize=9)
    ax[1].set_yticks(y, [""] * 3)
    ax[1].set_xlim(0, 0.175)
    ax[1].set_ylim(-0.6, 2.75)
    ax[1].set_xlabel("Gain of boosting over ridge, R² (95% interval)")
    ax[1].set_title("Size of the gain", loc="left", fontsize=10, color=INK2)
    ax[1].grid(axis="y", visible=False)
    held = mean.loc["brands kept together", "gain"]
    header(fig, f"Boosting's lead shrinks from {mean.gain.iloc[0]:.2f} to {held:.2f} when whole brands are held out",
           "Three ways of splitting the data. The brand split is repeated three times, one dot per repeat.")
    save(fig, "fig06_h2_splits")


def fig07():
    h1 = pd.read_csv("results/h1_metrics.csv").set_index("model")
    v = pd.read_csv("results/secondary_label_vs_category.csv")
    groups = ["Linear model", "Boosting", "Boosting, whole\nbrands held out"]
    series = [("Category + package size", GRAY), ("Nutrition label + package size", BLUE), ("All three", DARK_BLUE)]
    values = np.array([
        [h1.loc["OLS category + package size (baseline)", "r2"], h1.loc["OLS nutrients + package size", "r2"],
         h1.loc["OLS full (nutrients + package size + category)", "r2"]],
        v.r2.to_numpy(), v.r2_brands_held_out.to_numpy()])
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    width = 0.2
    for j, (name, color) in enumerate(series):
        x = np.arange(3) + (j - 1) * (width + 0.03)
        ax.bar(x, values[:, j], width=width, color=color, label=name)
        for xx, val in zip(x, values[:, j]):
            ax.text(xx, val + 0.012, f"{val:.2f}", ha="center", fontsize=9)
    ax.set_xticks(np.arange(3), groups)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("R², price per 100 g")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0, 1.0), columnspacing=1.5, handlelength=1.2)
    header(fig, "In a linear model the category beats the label. In boosting the label beats the category",
           "R² with three sets of inputs. Linear and boosting on the test set, the last group with whole brands held out.")
    save(fig, "fig07_label_vs_category", top_inches=0.75)


def fig08():
    imp = pd.read_csv("results/h2_importance.csv").sort_values("r2_drop").reset_index(drop=True)
    label = imp.feature.str.endswith("_100g")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    y = np.arange(len(imp))
    ax.barh(y[~label], imp.r2_drop[~label], height=0.55, color=GRAY, label="Package size, category, liquid flag")
    ax.barh(y[label], imp.r2_drop[label], height=0.55, color=BLUE, label="Nutrition label")
    for yy, val in zip(y, imp.r2_drop):
        ax.text(val + 0.01, yy, f"{val:.3f}", va="center", fontsize=9)
    ax.set_yticks(y, [NICE[f] for f in imp.feature])
    ax.set_xlim(0, 0.82)
    ax.set_xlabel("Drop in test R² when the feature is shuffled")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    top = NICE[imp[label].feature.iloc[-1]].lower()
    header(fig, f"Package size and category carry the boosting model, and {top} leads the label",
           "Permutation importance on the test set, 10 shuffles per feature.")
    save(fig, "fig08_h2_importance")


def fig09():
    p = pd.read_csv("results/h3_pca.csv").iloc[0]
    ratio = np.array([p[f"pc{i}"] for i in range(1, 8)])
    cum = np.cumsum(ratio)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    x = np.arange(1, 8)
    ax.bar(x, ratio, width=0.5, color=GRAY, label="Each component")
    ax.plot(x, cum, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.2, label="Cumulative")
    ax.axhline(0.80, color=INK2, lw=1)
    ax.text(7.45, 0.81, "H3 threshold 80%", fontsize=8.5, color=INK2, ha="right", va="bottom")
    ax.annotate(f"{cum[2]:.0%}", (3, cum[2]), textcoords="offset points", xytext=(8, -14), ha="left", fontsize=9)
    ax.annotate(f"{cum[3]:.0%}", (4, cum[3]), textcoords="offset points", xytext=(-6, 9), ha="right", fontsize=9)
    ax.set_xticks(x)
    ax.set_ylim(0, 1.08)
    ax.set_xlim(0.4, 7.6)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Share of variance")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="center right")
    header(fig, f"Three components explain {cum[2]:.0%} of the nutrient variance, short of 80%",
           "PCA of the seven standardized label nutrients, fit on the training set.")
    save(fig, "fig09_h3_variance")


def fig10():
    load = pd.read_csv("results/h3_loadings.csv", index_col=0)[["pc1", "pc2", "pc3"]]
    share = pd.read_csv("results/h3_pca.csv").iloc[0]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.imshow(load.to_numpy(), cmap=DIVERGING, vmin=-0.7, vmax=0.7, aspect="auto")
    for i in range(load.shape[0]):
        for j in range(load.shape[1]):
            v = load.iat[i, j]
            ax.text(j, i, signed(v, "+.2f"), ha="center", va="center", fontsize=9.5, color="white" if abs(v) > 0.5 else INK)
    ax.set_xticks(range(3), [f"PC{j + 1}\n{share[f'pc{j + 1}']:.0%} of variance" for j in range(3)])
    ax.set_yticks(range(len(load)), [NICE[f] for f in load.index])
    cell_grid(ax, len(load), 3)
    header(fig, "Energy density, then sugar against protein, then fiber against fat",
           "Loadings of each nutrient on the first three components. Red is positive, blue is negative.")
    save(fig, "fig10_h3_loadings")


def fig11():
    k = pd.read_csv("results/h3_kmeans.csv")
    best = int(k.loc[k.silhouette.idxmax(), "k"])
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.7), gridspec_kw={"width_ratios": [1, 1.35]})
    ax[0].plot(k.k, k.silhouette, color=GRAY, lw=2)
    ax[0].scatter([best], [k.silhouette.max()], s=50, color=BLUE, zorder=3, edgecolor="white", linewidth=1.2)
    ax[0].annotate(f"k = {best}", (best, k.silhouette.max()), textcoords="offset points", xytext=(8, 4), fontsize=9)
    ax[0].set_ylim(0.25, 0.5)
    ax[0].set_xlabel("Number of clusters k")
    ax[0].set_ylabel("Silhouette score")
    ax[0].set_title("Choosing k", loc="left", fontsize=10, color=INK2)
    series = (("ari_collapsed_group", BLUE, "12 collapsed food groups (the test of H3)", 5),
              ("ari_kroger_department", ORANGE, "20 Kroger departments", -1),
              ("ari_usda_category", AQUA, "148 USDA categories", -7))
    for col, color, name, dy in series:
        ax[1].plot(k.k, k[col], color=color, lw=2, label=name)
        ax[1].annotate(f"{k[col].iloc[-1]:.2f}", (30, k[col].iloc[-1]), textcoords="offset points", xytext=(6, dy), fontsize=9)
    ax[1].scatter([best], [k.ari_collapsed_group[k.k == best].iloc[0]], s=50, color=BLUE, zorder=3, edgecolor="white", linewidth=1.2)
    ax[1].axhline(0.30, color=INK2, lw=1)
    ax[1].text(30, 0.305, "H3 threshold 0.30", fontsize=8.5, color=INK2, ha="right", va="bottom")
    ax[1].set_ylim(0, 0.52)
    ax[1].set_xlim(1, 33)
    ax[1].set_xlabel("Number of clusters k")
    ax[1].set_ylabel("Adjusted Rand index, test set")
    ax[1].set_title("Match between clusters and three groupings of the products", loc="left", fontsize=10, color=INK2)
    ax[1].legend(loc="upper left", fontsize=8.5)
    at_best = k.ari_collapsed_group[k.k == best].iloc[0]
    header(fig, f"Clusters do not match food groups: {at_best:.2f} at the chosen k and {k.ari_collapsed_group.max():.2f} at best",
           "k-means on the first three components. Silhouette picks k on the training set. The dot marks that k.")
    save(fig, "fig11_h3_clusters_vs_categories")


def fig12():
    c = pd.read_csv("results/h3_clusters.csv", index_col=0)
    cols = ["calories_100g", "protein_100g", "fat_100g", "carbohydrates_100g", "sugars_100g", "fiber_100g",
            "sodium_100g", "price_100g"]
    units = ["kcal", "g", "g", "g", "g", "g", "mg", "$"]
    values = c[cols].to_numpy()
    shade = (values - values.min(0)) / (values.max(0) - values.min(0))
    fig, ax = plt.subplots(figsize=(9.6, 3.3))
    ax.imshow(shade, cmap=SEQUENTIAL, vmin=0, vmax=1.15, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            text = f"{values[i, j]:.2f}" if cols[j] == "price_100g" else f"{values[i, j]:.0f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=9.5, color="white" if shade[i, j] > 0.8 else INK)
    ax.set_xticks(range(len(cols)), [f"{NICE[f]}\n({u})" for f, u in zip(cols, units)])
    ax.xaxis.tick_top()
    labels = []
    for i, row in c.iterrows():
        top = "; ".join(part.rsplit(" (", 1)[0] for part in row.top_groups.split("; ")[:2])
        labels.append(f"Cluster {i + 1} ({int(row.n):,})\n{top}")
    ax.set_yticks(range(len(c)), labels, fontsize=8.5)
    cell_grid(ax, len(c), len(cols))
    header(fig, "The four clusters are nutritional types, not grocery aisles",
           "Average per 100 g in each cluster, with its two most common food groups. Darker is higher within the column.")
    save(fig, "fig12_h3_cluster_profiles", top_inches=0.75)


def fig13():
    c = pd.read_csv("results/secondary_categories.csv")
    c = c[c.n_protein >= 40].copy()
    c["cents"] = c.median_price_per_g_protein * 100
    cheap = c.sort_values("cents").head(10)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    ax[0].scatter(c.median_price_100g, c.cents, s=26, color=GRAY, edgecolor="white", linewidth=0.8)
    marked = pd.concat([c.sort_values("cents").head(3), c.sort_values("cents").tail(4),
                        c.sort_values("median_price_100g").tail(2)]).drop_duplicates("category")
    ax[0].scatter(marked.median_price_100g, marked.cents, s=34, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    left_side = {"Pre-Packaged Fruit & Vegetables", "Flours & Corn Meal"}
    for _, r in marked.iterrows():
        name = r.category if len(r.category) <= 32 else r.category[:30] + "…"
        on_left = r.category in left_side
        ax[0].annotate(name, (r.median_price_100g, r.cents), textcoords="offset points",
                       xytext=(-7, -3) if on_left else (7, -3), ha="right" if on_left else "left", fontsize=8)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlim(0.3, 9)
    ax[0].set_xticks([0.3, 0.5, 1, 2, 4], ["$0.30", "$0.50", "$1", "$2", "$4"])
    ax[0].set_yticks([3, 10, 30, 100], ["3¢", "10¢", "30¢", "$1"])
    ax[0].minorticks_off()
    ax[0].set_xlabel("Median price per 100 g of product")
    ax[0].set_ylabel("Median price per gram of protein")
    ax[0].set_title(f"{len(c)} categories, log scales", loc="left", fontsize=10, color=INK2)
    y = np.arange(len(cheap))[::-1]
    ax[1].barh(y, cheap.cents, height=0.55, color=BLUE)
    for yy, v in zip(y, cheap.cents):
        ax[1].text(v + 0.15, yy, f"{v:.1f}¢", va="center", fontsize=9)
    ax[1].set_yticks(y, cheap.category)
    ax[1].set_xlim(0, cheap.cents.max() * 1.18)
    ax[1].set_xlabel("Median cents per gram of protein")
    ax[1].set_title("The ten cheapest sources of protein", loc="left", fontsize=10, color=INK2)
    ax[1].grid(axis="y", visible=False)
    from scipy.stats import spearmanr
    rho = spearmanr(c.median_price_100g, c.cents).correlation
    header(fig, f"Cheap per 100 g does not mean cheap per gram of protein (rank correlation {rho:.2f})",
           "Each dot is one USDA category with at least 40 products that contain protein.")
    save(fig, "fig13_protein_value")


def fig14():
    c = pd.read_csv("results/secondary_categories.csv").sort_values("premium_100g")
    pick = pd.concat([c.head(8), c.tail(8)]).reset_index(drop=True)
    pct = (pick.premium_100g - 1) * 100
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    y = np.arange(len(pick))
    ax.barh(y, pct, height=0.55, color=np.where(pct < 0, BLUE, RED))
    ax.axvline(0, color=AXIS, lw=1)
    for yy, v in zip(y, pct):
        ax.text(v + (1.2 if v > 0 else -1.2), yy, signed(v, "+.0f") + "%", va="center", ha="left" if v > 0 else "right", fontsize=9)
    ax.set_yticks(y, [f"{n} ({k})" for n, k in zip(pick.category, pick.n)], fontsize=8.5)
    ax.set_xlim(-28, 58)
    ax.set_xlabel("Price relative to what the label and package size predict")
    ax.grid(axis="y", visible=False)
    header(fig, "Seafood and deli cost more than their label predicts. Rice dishes and vegetables cost less",
           "Average out-of-fold error of a boosting model that sees the label and package size but not the category.")
    save(fig, "fig14_category_premiums")


FIGURES = [fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09, fig10, fig11, fig12, fig13, fig14]

if __name__ == "__main__":
    wanted = {int(a) for a in sys.argv[1:]} or set(range(1, len(FIGURES) + 1))
    for number, draw in enumerate(FIGURES, 1):
        if number in wanted:
            draw()
