# MAT 422 Final Project

Can you predict what a packaged food costs from its nutrition label?

This joins the ProteinPerDollar nutrition database (USDA Branded Foods) to Kroger prices for one Fry's store in Tempe, AZ. Prices were pulled on October 26, 2026.

## Files

- `src/fetch_prices.py` pulls prices from the Kroger Products API, 50 UPCs per call.
- `src/build_dataset.py` joins the prices to the nutrition data and cleans it.
- `data/dataset.parquet` is the cleaned dataset with 20,950 products.
- `data/filter_log.csv` has the row count after every filter.
- `PROMPTS.md` is the log of prompts given to the AI agent.

## Rebuilding the dataset

The raw files are not in this repo. You need `ppd_items.csv` (the ProteinPerDollar export) and Kroger API credentials.

```
pip install -r requirements.txt
set KROGER_CLIENT_ID=...
set KROGER_CLIENT_SECRET=...
python src/fetch_prices.py
python src/build_dataset.py --ppd ppd_items.csv --kroger kroger/prices_66000124.jsonl
```

## Dataset columns

- Nutrients are per 100 g (or per 100 ml for liquids). Sodium is in mg and calories in kcal.
- `package_g` comes from the Kroger size field, or the Kroger net weight when the size field is not a plain weight.
- `log_price_100g` and `log_price_per_g_protein` are the two targets. The second one is empty for products with no protein.
