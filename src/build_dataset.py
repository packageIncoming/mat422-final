"""Join PPD nutrition data to Kroger prices and write the modeling dataset.

    python src/build_dataset.py --ppd ../ppd_items.csv --kroger ../kroger/prices_66000124.jsonl
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

LB = 453.592
FLOZ = 29.5735
UNIT_GRAMS = {
    "oz": 28.3495, "ounce": 28.3495, "ounces": 28.3495, "onz": 28.3495, "oza": 28.3495,
    "lb": LB, "lbs": LB, "lbr": LB, "pound": LB,
    "g": 1.0, "kg": 1000.0,
    "fl oz": FLOZ, "ml": 1.0, "l": 1000.0, "liter": 1000.0,
    "pt": 473.176, "pint": 473.176, "qt": 946.353, "gal": 3785.41,
}
SIZE_RE = re.compile(r"^\s*(?:(\d+)\s*(?:ct|pk|pack|count)\s*/\s*)?(\d+(?:\.\d+)?)\s*(fl oz|[a-z]+)\.?\s*$")
NUTRIENTS = ["calories", "protein", "fat", "carbohydrates", "fiber", "sugars", "sodium"]


def kroger_id(upc):
    return upc[:-1].zfill(13)


def size_to_grams(size):
    m = SIZE_RE.match((size or "").lower())
    if not m or m.group(3) not in UNIT_GRAMS:
        return np.nan
    return int(m.group(1) or 1) * float(m.group(2)) * UNIT_GRAMS[m.group(3)]


def tokens(text):
    words = re.findall(r"[a-z]+", str(text).lower())
    return {w.rstrip("s") for w in words if len(w) >= 3}


def load_kroger(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            item = (p.get("items") or [{}])[0]
            price = item.get("price") or {}
            if not price.get("regular"):
                continue
            net = (p.get("itemInformation") or {}).get("netWeight")
            rows.append({
                "kroger_id": p["productId"],
                "kroger_description": p.get("description"),
                "kroger_category": (p.get("categories") or [None])[0],
                "price": price["regular"],
                "promo_price": price.get("promo") or np.nan,
                "sold_by": item.get("soldBy"),
                "size": item.get("size"),
                "net_weight_g": float(net.split()[0]) * LB if net else np.nan,
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppd", default="../ppd_items.csv")
    ap.add_argument("--kroger", default="../kroger/prices_66000124.jsonl")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    log = []

    def step(name, df):
        log.append({"step": name, "rows": len(df)})
        print(f"{len(df):>8}  {name}")
        return df

    ppd = pd.read_csv(a.ppd, dtype={"upc": str})
    step("PPD items", ppd)
    ppd = ppd[ppd.upc.str.fullmatch(r"\d{12}", na=False)].copy()
    ppd["kroger_id"] = ppd.upc.map(kroger_id)
    step("PPD items with a 12 digit UPC", ppd)

    kroger = load_kroger(a.kroger)
    step("Kroger products with a price", kroger)

    df = ppd.merge(kroger, on="kroger_id", how="inner")
    step("joined on UPC", df)

    df = step("one row per UPC", df.drop_duplicates("kroger_id"))
    df = step("sold by unit, not by weight", df[df.sold_by == "UNIT"])
    df = step("serving size in g or ml", df[df.serving_size_units.isin(["g", "ml"])])
    df = step("serving size above 0", df[df.serving_size > 0]).copy()

    overlap = [len(tokens(f"{r.description} {r.brand_name} {r.brand_owner}") & tokens(r.kroger_description))
               for r in df.itertuples()]
    df = step("PPD and Kroger names share a word", df[np.array(overlap) > 0]).copy()

    size_g = df["size"].map(size_to_grams)
    df["package_g"] = size_g.fillna(df.net_weight_g)
    df["package_g_source"] = np.where(size_g.notna(), "size", "net_weight")
    df = step("package weight known from Kroger", df[df.package_g > 0]).copy()

    for n in NUTRIENTS:
        df[f"{n}_100g"] = df[n] / df.serving_size * 100
    df["is_liquid"] = (df.serving_size_units == "ml").astype(int)

    ok = (df.protein_100g <= 100) & (df.fat_100g <= 100) & (df.carbohydrates_100g <= 100) \
        & (df.calories_100g <= 900)
    df = step("nutrients physically possible per 100 g", df[ok]).copy()

    df["price_100g"] = df.price / df.package_g * 100
    lo, hi = df.price_100g.quantile([0.005, 0.995])
    df = step("price per 100 g inside the 0.5 to 99.5 percentile", df[df.price_100g.between(lo, hi)]).copy()

    df["log_package_g"] = np.log(df.package_g)
    df["log_price_100g"] = np.log(df.price_100g)
    protein_g = df.protein_100g * df.package_g / 100
    df["price_per_g_protein"] = np.where(protein_g > 0, df.price / protein_g, np.nan)
    df["log_price_per_g_protein"] = np.log(df.price_per_g_protein)
    log.append({"step": "of those, rows with protein above 0", "rows": int(df.price_per_g_protein.notna().sum())})
    print(f"{log[-1]['rows']:>8}  {log[-1]['step']}")

    cols = ["upc", "fdc_id", "brand_owner", "brand_name", "description", "food_category",
            "kroger_description", "kroger_category", "price", "promo_price", "size",
            "package_g", "package_g_source", "is_liquid",
            "serving_size", "serving_size_units"] \
        + [f"{n}_100g" for n in NUTRIENTS] \
        + ["log_package_g", "price_100g", "log_price_100g",
           "price_per_g_protein", "log_price_per_g_protein"]
    os.makedirs(a.out, exist_ok=True)
    df[cols].to_parquet(os.path.join(a.out, "dataset.parquet"), index=False)
    pd.DataFrame(log).to_csv(os.path.join(a.out, "filter_log.csv"), index=False)


if __name__ == "__main__":
    main()
