"""H3. Are the seven label nutrients low-dimensional, and do clusters in PCA space match food categories?

    python src/h3_pca_kmeans.py
    python src/h3_pca_kmeans.py --verified    # only rows whose weight and label were both confirmed
"""
import argparse
import ast

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score, silhouette_score

from h1_baseline_ols import NUTRIENTS, SEED, TARGET, load, r2, split
from h2_boosting import boosting, linear

N_COMPONENTS = 3
VARIANCE_THRESHOLD = 0.80
ARI_THRESHOLD = 0.30
K_RANGE = range(2, 31)
PCS = [f"pc{i + 1}" for i in range(N_COMPONENTS)]


def standardize(train, test, transform=None, scale=True):
    a, b = train[NUTRIENTS].to_numpy(float), test[NUTRIENTS].to_numpy(float)
    if transform is not None:
        a, b = transform(a), transform(b)
    mu, sd = a.mean(0), a.std(0) if scale else 1.0
    return (a - mu) / sd, (b - mu) / sd


def pca_svd(Z):
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    flip = np.sign(Vt[np.arange(len(Vt)), np.abs(Vt).argmax(1)])
    return Vt * flip[:, None], S ** 2 / (S ** 2).sum()


def share_explained(Z, Vt, k):
    projected = Z @ Vt[:k].T @ Vt[:k]
    return 1 - ((Z - projected) ** 2).sum() / (Z ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verified", action="store_true")
    a = ap.parse_args()
    tag = "_verified" if a.verified else ""

    df = load(a.verified)
    train, test = split(df)
    train, test = train.copy(), test.copy()

    variants = {"standardized (the test of H3)": {},
                "log(1 + x), then standardized": {"transform": np.log1p},
                "raw units, not standardized": {"scale": False}}
    rows = []
    for name, kwargs in variants.items():
        Zt, Zs = standardize(train, test, **kwargs)
        V, ratio = pca_svd(Zt)
        rows.append({"version": name, **{f"pc{i + 1}": ratio[i] for i in range(len(ratio))},
                     "first_3_train": ratio[:N_COMPONENTS].sum(), "first_3_test": share_explained(Zs, V, N_COMPONENTS),
                     "components_for_80pct": int(np.searchsorted(np.cumsum(ratio), VARIANCE_THRESHOLD) + 1)})
    pca = pd.DataFrame(rows)
    pca.to_csv(f"results/h3_pca{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    print(pca.round(3).to_string(index=False))

    Z_train, Z_test = standardize(train, test)
    Vt, ratio = pca_svd(Z_train)
    loadings = pd.DataFrame(Vt.T, index=NUTRIENTS, columns=[f"pc{i + 1}" for i in range(len(Vt))])
    loadings.to_csv(f"results/h3_loadings{tag}.csv")
    print("\nloadings of the first three components")
    print(loadings[PCS].round(2).to_string())
    first3 = ratio[:N_COMPONENTS].sum()
    print(f"\nH3 part 1: first {N_COMPONENTS} components explain {first3:.3f} of the variance "
          f"({share_explained(Z_test, Vt, N_COMPONENTS):.3f} on the test set), threshold {VARIANCE_THRESHOLD}, "
          f"{'SUPPORTED' if first3 >= VARIANCE_THRESHOLD else 'NOT SUPPORTED'}")

    T_train, T_test = Z_train @ Vt[:N_COMPONENTS].T, Z_test @ Vt[:N_COMPONENTS].T
    group_of = pd.read_csv("data/category_groups.csv").set_index("food_category").group
    assert set(df.food_category.dropna()) <= set(group_of.index), "a category is missing from data/category_groups.csv"
    train["group"] = train.food_category.map(group_of).fillna("Other")
    collapsed = test.food_category.map(group_of).fillna("Other").to_numpy()
    usda = test.category.to_numpy()
    kroger = test.kroger_category.fillna("Unknown").to_numpy()
    rows, fits = [], {}
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(T_train)
        fits[k] = km
        labels = km.predict(T_test)
        rows.append({"k": k,
                     "silhouette": silhouette_score(T_train, km.labels_, sample_size=5000, random_state=SEED),
                     "ari_collapsed_group": adjusted_rand_score(collapsed, labels),
                     "ari_usda_category": adjusted_rand_score(usda, labels),
                     "ari_kroger_department": adjusted_rand_score(kroger, labels)})
    kmeans = pd.DataFrame(rows)
    kmeans.to_csv(f"results/h3_kmeans{tag}.csv", index=False)
    best = kmeans.loc[kmeans.silhouette.idxmax()]
    k = int(best.k)
    all7 = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z_train).predict(Z_test)
    print(f"\n{len(set(collapsed))} collapsed groups, {test.category.nunique()} USDA categories and "
          f"{len(set(kroger))} Kroger departments in the test set")
    print(kmeans.round(3).head(12).to_string(index=False))
    print(f"\nsilhouette picks k = {k} (silhouette {best.silhouette:.3f})")
    print(f"ARI at k = {k}: {best.ari_collapsed_group:.3f} against the collapsed groups, "
          f"{best.ari_usda_category:.3f} against USDA category, {best.ari_kroger_department:.3f} against Kroger department")
    print(f"ARI at k = {k} when clustering on all seven nutrients: {adjusted_rand_score(collapsed, all7):.3f} collapsed groups, "
          f"{adjusted_rand_score(usda, all7):.3f} USDA, {adjusted_rand_score(kroger, all7):.3f} Kroger")
    for col in ("ari_collapsed_group", "ari_usda_category", "ari_kroger_department"):
        top = kmeans.loc[kmeans[col].idxmax()]
        print(f"best {col} over k = 2 to 30: {top[col]:.3f} at k = {int(top.k)}")
    ari = best.ari_collapsed_group
    print(f"H3 part 2: ARI {ari:.3f} against the collapsed groups, threshold {ARI_THRESHOLD}, "
          f"{'SUPPORTED' if ari >= ARI_THRESHOLD else 'NOT SUPPORTED'}")

    train["cluster"] = fits[k].labels_
    profile = train.groupby("cluster")[NUTRIENTS + ["price_100g"]].mean()
    profile.insert(0, "n", train.cluster.value_counts().sort_index())
    profile["top_categories"] = [
        "; ".join(f"{c} ({n / len(g):.0%})" for c, n in g.food_category.value_counts().head(3).items())
        for _, g in train.groupby("cluster")]
    profile["top_groups"] = [
        "; ".join(f"{c} ({n / len(g):.0%})" for c, n in g.group.value_counts().head(3).items())
        for _, g in train.groupby("cluster")]
    profile.to_csv(f"results/h3_clusters{tag}.csv")
    print("\ncluster averages per 100 g")
    print(profile.drop(columns=["top_categories", "top_groups"]).round(1).to_string())
    for c, row in profile.iterrows():
        print(f"  cluster {c}: {row.top_groups} | {row.top_categories}")

    for i, name in enumerate(PCS):
        train[name], test[name] = T_train[:, i], T_test[:, i]
    try:
        grid = pd.read_csv(f"results/h2_boosting_grid{tag}.csv")
        params = ast.literal_eval(grid.loc[grid.mean_test_score.idxmax(), "params"])
        params = {key.split("__")[1]: v for key, v in params.items()}
    except FileNotFoundError:
        params = {"learning_rate": 0.1, "max_leaf_nodes": 63}
    y_train, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()
    extra = ["log_package_g", "is_liquid"]
    rows = []
    for name, cols in (("no label", extra), ("three components", PCS + extra), ("seven nutrients", NUTRIENTS + extra)):
        lin = linear(Ridge(alpha=1.0), cols).fit(train, y_train).predict(test)
        gbt = boosting(cols, **params).fit(train, y_train).predict(test)
        rows.append({"label_features": name, "ridge_r2": r2(y_test, y_test - lin), "boosting_r2": r2(y_test, y_test - gbt)})
    models = pd.DataFrame(rows)
    models.to_csv(f"results/h3_models{tag}.csv", index=False)
    print("\ntest R2 on log(price per 100 g) with category and package size always included")
    print(models.round(4).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].bar(range(1, len(ratio) + 1), ratio, label="each component")
    ax[0].plot(range(1, len(ratio) + 1), np.cumsum(ratio), color="k", marker="o", label="cumulative")
    ax[0].axhline(VARIANCE_THRESHOLD, color="r", ls="--", lw=1, label="H3 threshold")
    ax[0].set(xlabel="principal component", ylabel="share of variance", title="PCA of the seven nutrients")
    ax[0].legend()
    ax[1].plot(kmeans.k, kmeans.silhouette, marker="o", label="silhouette")
    ax[1].plot(kmeans.k, kmeans.ari_collapsed_group, marker="D", label="ARI vs collapsed groups")
    ax[1].plot(kmeans.k, kmeans.ari_usda_category, marker="s", label="ARI vs USDA category")
    ax[1].plot(kmeans.k, kmeans.ari_kroger_department, marker="^", label="ARI vs Kroger department")
    ax[1].axhline(ARI_THRESHOLD, color="r", ls="--", lw=1, label="H3 threshold for ARI")
    ax[1].set(xlabel="k", title="k-means on the first three components")
    ax[1].legend(fontsize=8, loc="center right")
    shown = np.random.default_rng(SEED).choice(len(T_test), min(3000, len(T_test)), replace=False)
    ax[2].scatter(T_test[shown, 0], T_test[shown, 1], c=fits[k].predict(T_test)[shown], s=4, alpha=0.5, cmap="tab10")
    ax[2].set(xlabel="PC1", ylabel="PC2", title=f"Test products, coloured by cluster (k = {k})")
    fig.tight_layout()
    fig.savefig(f"figures/h3_pca_kmeans{tag}.png", dpi=150)


if __name__ == "__main__":
    main()
