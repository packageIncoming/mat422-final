"""Check data/dataset.parquet against the rules it is supposed to satisfy.

    python src/validate_dataset.py

Exits with an error if any check fails. The report is also written to data/validation_report.txt.
"""
import sys

import numpy as np
import pandas as pd

from build_dataset import NUTRIENTS, MIN_SERVING, upc_check_ok

REQUIRED = ["upc", "description", "kroger_description", "price", "size", "package_g", "package_g_source",
            "weight_checks", "label_check", "verified", "in_store", "is_liquid", "serving_size",
            "serving_size_units", "log_package_g", "price_100g", "log_price_100g"] + [f"{n}_100g" for n in NUTRIENTS]

lines, failed = [], []


def check(name, ok, detail=""):
    lines.append(f"{'PASS' if ok else 'FAIL'}  {name}{'  (' + detail + ')' if detail else ''}")
    if not ok:
        failed.append(name)


def main():
    d = pd.read_parquet("data/dataset.parquet")
    log = pd.read_csv("data/filter_log.csv")
    dropped = pd.read_csv("data/dropped.csv", dtype={"upc": str})
    n = len(d)

    check("all required columns present", set(REQUIRED) <= set(d.columns))
    check("no missing values in required columns", not d[REQUIRED].isna().any().any())
    check("no infinite values", np.isfinite(d.select_dtypes("number").fillna(0)).all().all())
    check("UPC is 12 digits with a valid check digit",
          d.upc.str.fullmatch(r"\d{12}").all() and d.upc.map(upc_check_ok).all())
    check("one row per UPC", d.upc.is_unique)
    check("rows are sorted by UPC", d.upc.is_monotonic_increasing)

    check("price is positive", (d.price > 0).all(), f"min {d.price.min():.2f}, max {d.price.max():.2f}")
    check("package weight between 3 g and 25 kg", d.package_g.between(3, 25000).all(),
          f"min {d.package_g.min():.1f}, max {d.package_g.max():.0f}")
    check(f"serving size at least {MIN_SERVING}", (d.serving_size >= MIN_SERVING).all())
    check("serving is not larger than the package", (d.serving_size <= 1.3 * d.package_g).all())
    check("serving unit is g or ml and matches is_liquid",
          d.serving_size_units.isin(["g", "ml"]).all() and ((d.serving_size_units == "ml") == (d.is_liquid == 1)).all())

    macros = d.protein_100g + d.fat_100g + d.carbohydrates_100g
    check("no negative nutrient values", (d[[f"{x}_100g" for x in NUTRIENTS]] >= 0).all().all())
    check("protein, fat and carbs each at most 100 g per 100 g",
          (d[["protein_100g", "fat_100g", "carbohydrates_100g"]] <= 100).all().all())
    check("protein + fat + carbs at most 105 g per 100 g", (macros <= 105).all(), f"max {macros.max():.1f}")
    check("sugars and fiber not above total carbs",
          ((d.sugars_100g <= d.carbohydrates_100g + 1) & (d.fiber_100g <= d.carbohydrates_100g + 1)).all())
    check("calories at most 900 per 100 g", (d.calories_100g <= 900).all(), f"max {d.calories_100g.max():.0f}")
    check("sodium at most 40,000 mg per 100 g", (d.sodium_100g <= 40000).all(), f"max {d.sodium_100g.max():.0f}")
    atwater = 4 * d.protein_100g + 9 * d.fat_100g + 4 * d.carbohydrates_100g
    check("no label with 0 calories but real macros", not ((d.calories_100g == 0) & (atwater > 50)).any())

    check("price_100g equals price / package_g * 100", np.allclose(d.price_100g, d.price / d.package_g * 100))
    check("log_price_100g equals log(price_100g)", np.allclose(d.log_price_100g, np.log(d.price_100g)))
    check("log_package_g equals log(package_g)", np.allclose(d.log_package_g, np.log(d.package_g)))
    has_protein = d.protein_100g > 0
    check("protein target present exactly when protein is above 0",
          (d.price_per_g_protein.notna() == has_protein).all())
    check("price_per_g_protein equals price / grams of protein in the package",
          np.allclose(d.price_per_g_protein[has_protein],
                      (d.price / (d.protein_100g * d.package_g / 100))[has_protein]))

    check("weight_checks is 0, 1 or 2", d.weight_checks.isin([0, 1, 2]).all())
    check("label_check has only kept statuses",
          d.label_check.isin(["confirmed", "confirmed_other_serving", "unverified"]).all())
    check("verified flag matches its definition",
          (d.verified == ((d.weight_checks >= 1) & d.label_check.str.startswith("confirmed"))).all())

    steps = log[~log.step.str.startswith("of those")]
    joined = int(log.loc[log.step == "joined on UPC", "rows"].iloc[0])
    after_join = steps.loc[steps.index >= steps.index[steps.step == "joined on UPC"][0], "rows"]
    check("row count never goes up after the join", after_join.is_monotonic_decreasing)
    check("filter log ends at the dataset's row count", int(steps.rows.iloc[-1]) == n, str(n))
    check("kept rows + dropped rows = joined rows", n + len(dropped) == joined, f"{n} + {len(dropped)} = {joined}")
    check("no UPC is both kept and dropped", not set(d.upc) & set(dropped.upc))

    center = d.log_price_100g.groupby(d.food_category).transform("median")
    spread = d.log_price_100g.groupby(d.food_category).transform(lambda s: (s - s.median()).abs().median()) * 1.4826
    z = (d.log_price_100g - center) / spread.replace(0, np.nan)
    lines.append("")
    lines.append(f"rows                                   {n}")
    lines.append(f"weight confirmed by 2 other sources    {(d.weight_checks == 2).sum()}")
    lines.append(f"weight confirmed by 1 other source     {(d.weight_checks == 1).sum()}")
    lines.append(f"weight from a single source            {(d.weight_checks == 0).sum()}")
    lines.append(f"label confirmed by Kroger's label      {d.label_check.str.startswith('confirmed').sum()}")
    lines.append(f"label with nothing to compare against  {(d.label_check == 'unverified').sum()}")
    lines.append(f"weight and label both confirmed        {d.verified.sum()}  ({d.verified.mean():.1%})")
    lines.append(f"in stock at the store on fetch day     {d.in_store.sum()}  ({d.in_store.mean():.1%})")
    lines.append(f"price more than 3 robust SDs from its category median: "
                 f"all {(z.abs() > 3).mean():.2%}, verified {(z[d.verified].abs() > 3).mean():.2%}, "
                 f"not verified {(z[~d.verified].abs() > 3).mean():.2%}")
    lines.append("")
    lines.append("dropped rows by reason")
    for reason, count in dropped.reason.value_counts().items():
        lines.append(f"  {count:>5}  {reason}")
    lines.append("")
    lines.append("ALL CHECKS PASSED" if not failed else f"{len(failed)} CHECKS FAILED")

    report = "\n".join(lines)
    print(report)
    with open("data/validation_report.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
