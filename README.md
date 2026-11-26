# MAT 422 Final Project

Can you predict what a packaged food costs from its nutrition label?

This joins the ProteinPerDollar nutrition database (USDA Branded Foods) to Kroger prices for one Fry's store in Tempe, AZ. Prices were pulled on October 26, 2026.

## Files

- `src/fetch_prices.py` pulls prices from the Kroger Products API, 50 UPCs per call.
- `src/build_dataset.py` joins the prices to the nutrition data and cleans it.
- `src/validate_dataset.py` runs 30 pass/fail checks on the cleaned dataset.
- `src/h1_baseline_ols.py` and `src/h1_within_category.py` are the H1 models.
- `src/h2_boosting.py` is the H2 comparison of ridge against gradient boosting. It takes about 4 minutes.
- `src/h3_pca_kmeans.py` is the H3 test. PCA of the seven nutrients, then k-means on the first three components.
- `src/secondary_protein.py` runs the secondary analyses. Price per gram of protein, logistic regression and category premiums.
- `src/eda.py` is the exploratory analysis from the plan. It draws figures 15 to 18 and writes MAPE on raw price.
- `src/sensitivity_known_errors.py` scores the test set with and without the rows in `data/known_errors.csv`.
- `src/make_figures.py` draws the 14 paper figures (`figures/fig01` to `fig14`) from the saved results.
- `results/` and `figures/` hold the output of the model scripts. Files ending in `_verified` use only the verified rows.
- `data/dataset.parquet` is the cleaned dataset with 17,611 products.
- `data/filter_log.csv` has the row count after every filter.
- `data/dropped.csv` lists every product that was removed and why.
- `data/category_groups.csv` maps the 181 USDA categories to the 12 food groups used in H3.
- `data/known_errors.csv` lists 7 products that are known to be wrong and were left in.
- `data/validation_report.txt` is the output of the last validation run.
- `PROMPTS.md` is the log of prompts given to the AI agent.

## How a product gets into the dataset

A product is kept only if it passes three cross-checks.

- The USDA name and the Kroger name have to describe the same product.
- The package weight has to be consistent across Kroger's size field, Kroger's net weight and the USDA label.
- The USDA nutrition label must not contradict the label Kroger publishes for the same UPC.

Products with a serving under 5 g are also removed. At that size the label rounds most values to zero, so they cannot be converted to per 100 g.

## Rebuilding the dataset

The raw files are not in this repo. You need `ppd_items.csv` (the ProteinPerDollar export) and Kroger API credentials.

```
pip install -r requirements.txt
set KROGER_CLIENT_ID=...
set KROGER_CLIENT_SECRET=...
python src/fetch_prices.py
python src/build_dataset.py --ppd ppd_items.csv --kroger kroger/prices_66000124.jsonl
python src/validate_dataset.py
```

The build is deterministic. Running it twice gives a byte-identical file.

## Running the models

Run these from the repo root, in this order. Each one reads `data/dataset.parquet` and writes to `results/`. Add `--verified` to the H1 baseline, H2, H3 or secondary script to use only the verified rows.

```
python src/h1_baseline_ols.py
python src/h1_within_category.py
python src/h2_boosting.py
python src/h3_pca_kmeans.py
python src/secondary_protein.py
python src/eda.py
python src/sensitivity_known_errors.py
python src/make_figures.py
```

## Dataset columns

- Nutrients are per 100 g, or per 100 ml when `is_liquid` is 1. Sodium is in mg and calories in kcal.
- `package_g` is the package weight in g, or the volume in ml for liquids. `package_g_source` says which field it came from.
- `weight_checks` is how many other sources agree with the package weight (0, 1 or 2).
- `label_check` is `confirmed` when the USDA label matches Kroger's label, `confirmed_other_serving` when it matches after adjusting for a different serving size, and `unverified` when Kroger publishes no label.
- `verified` is true when the weight has at least one confirmation and the label is confirmed. This is 81% of the rows.
- `in_store` is Kroger's flag for whether the product was available in the store on the day of the pull.
- `log_price_100g` and `log_price_per_g_protein` are the two targets. The second one is empty for products with no protein.

## Known limits

- Prices are from one store on one day, and about half the products were not in stock that day according to Kroger.
- 19% of rows have a weight or a label that no second source could confirm. Results should be reported with and without them.
- Sugar, sodium and fiber are only checked for values that are missing. Where both labels give a value they still differ by more than 30% in roughly 4 to 8% of products.
- 7 multipack drinks are listed with the size of one can or bottle, so their price per 100 g is several times too high. They are in `data/known_errors.csv`. Removing them changes no test R² by more than 0.002.
- The 12 food groups for H3 were defined after the data had been seen.
- USDA categories mix different kinds of products. "Prepared Soups" has dry soup mix next to canned soup.
