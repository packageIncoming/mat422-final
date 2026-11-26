"""Join PPD nutrition data to Kroger prices and write the modeling dataset.

    python src/build_dataset.py --ppd ../ppd_items.csv --kroger ../kroger/prices_66000124.jsonl

Every product has to pass three cross-checks before it is kept.
  1. The USDA name and the Kroger name describe the same product.
  2. The package weight is consistent across Kroger's size field, Kroger's net weight and the USDA label.
  3. The USDA nutrition label does not contradict the label Kroger publishes for the same UPC.
"""
import argparse
import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd

LB, OZ, FLOZ = 453.592, 28.3495, 29.5735
WEIGHT = {"oz": OZ, "ounce": OZ, "ounces": OZ, "onz": OZ, "oza": OZ, "lb": LB, "lbs": LB, "lbr": LB,
          "pound": LB, "pounds": LB, "g": 1.0, "grams": 1.0, "kg": 1000.0}
VOLUME = {"fl oz": FLOZ, "fl. oz": FLOZ, "floz": FLOZ, "fo": FLOZ, "fluid ounce": FLOZ, "fluid ounces": FLOZ,
          "ml": 1.0, "l": 1000.0, "liter": 1000.0, "liters": 1000.0, "pt": 473.176, "pint": 473.176,
          "qt": 946.353, "quart": 946.353, "gal": 3785.41, "gallon": 3785.41}
UNITS = "|".join(sorted(map(re.escape, list(WEIGHT) + list(VOLUME)), key=len, reverse=True))
COUNT = r"ct|pk|pack|count|bottles?|cans?|slices?|bags?|pc|pieces?|sticks?|bars?|box|boxes|packets?|pouches?|cups?"
SIZE_RE = re.compile(rf"^\s*(?:net wt\.?\s*)?(?:(\d+)\s*(?:{COUNT})\s*/\s*)?(\d+/\d+|\d*\.?\d+)\s*({UNITS})\.?"
                     r"\s*(?:each)?\s*(?:\(.*\))?\s*$")
KROGER_SERVING = {"Gram": 1.0, "Ounce": OZ, "OUNCES": OZ, "Millilitre": 1.0, "MILLILITER": 1.0,
                  "Fluid ounce (US)": FLOZ, "FLUID OUNCES": FLOZ}
KROGER_NUTRIENTS = {"ENER-": ("cal", ("E14", "D70")), "PRO-": ("pro", ("GRM",)), "FAT": ("fat", ("GRM",)),
                    "CHO-": ("cho", ("GRM",)), "SUGAR": ("sugar", ("GRM",)), "FIBTSW": ("fiber", ("GRM",)),
                    "NA": ("sodium", ("MGM",))}
MISSING_AS_ZERO = {"sugar": 3, "fiber": 3, "sodium": 50}
PRIVATE_LABELS = {"Kroger", "Private Selection", "Simple Truth", "Simple Truth Organic", "Roundy's", "Murray's",
                  "Bakery Fresh", "Bakery Fresh Goodness", "Smart Way", "Home Chef", "p$$t...", "Kroger Mercado",
                  "Comforts", "Heritage Farm", "Pet Pride", "Fry's", "Big K"}
STOP = {"the", "and", "with", "for", "inc", "llc", "company", "food", "brand", "corp", "corporation", "usa",
        "original", "classic", "organic", "natural", "flavor", "flavored", "style", "size", "pack", "free",
        "mini", "large", "small", "premium"}
FROZEN_DESSERTS = {"Ice Cream & Frozen Yogurt", "Other Frozen Desserts"}
NUTRIENTS = ["calories", "protein", "fat", "carbohydrates", "fiber", "sugars", "sodium"]
MIN_SERVING = 5
SAME_UNIT, CROSS_UNIT = 1.3, 2.1
CAL_LOW, CAL_HIGH = 0.85, 1.18


def upc_check_ok(upc):
    d = [int(c) for c in upc]
    return (10 - (3 * sum(d[0:11:2]) + sum(d[1:11:2])) % 10) % 10 == d[11]


def kroger_id(upc):
    return upc[:-1].zfill(13)


def words(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return {w.rstrip("s") for w in re.sub(r"[^a-z0-9]+", " ", text).split() if len(w) >= 3}


def same_product(description, brand_name, brand_owner, kroger_description, kroger_brand):
    """Return (product words shared, brands match)."""
    ppd_brand = (words(brand_name) | words(brand_owner)) - STOP
    k_brand = words(kroger_brand) - STOP
    a_all, b_all = words(description), words(kroger_description)
    brand_ok = bool(k_brand & (ppd_brand | a_all)) or bool(ppd_brand & b_all)
    a = a_all - ppd_brand - k_brand - STOP
    b = b_all - ppd_brand - k_brand - STOP
    shared = len(a & b)
    if not shared:
        a_text, b_text = "".join(sorted(a_all)), "".join(sorted(b_all))
        shared = sum(len(w) >= 4 and w in b_text for w in a) + sum(len(w) >= 4 and w in a_text for w in b)
    return shared, brand_ok


def parse_size(size):
    m = SIZE_RE.match((size or "").lower())
    if not m:
        return np.nan, np.nan, None
    q = m.group(2)
    if "/" in q:
        top, bottom = q.split("/")
        q = float(top) / float(bottom) if float(bottom) else np.nan
    else:
        q = float(q)
    unit = m.group(3)
    if unit in WEIGHT:
        return int(m.group(1) or 1), q * WEIGHT[unit], "g"
    return int(m.group(1) or 1), q * VOLUME[unit], "ml"


def agree(a, a_unit, b, b_unit):
    if not (a == a and b == b and a > 0 and b > 0):
        return False
    tol = SAME_UNIT if a_unit == b_unit else CROSS_UNIT
    return 1 / tol < a / b < tol


def package_quantity(size, net, serving, spp, unit, frozen_dessert):
    """Return (package quantity in the label's unit, source, number of other sources that confirm it)."""
    n, x, size_unit = parse_size(size)
    has_net = net == net and net > 0
    label = serving * spp if (spp != 1 and spp < 1000) else np.nan
    has_label = label == label and label > 0

    def checks(v, v_unit):
        return int(has_net and agree(v, v_unit, net, "g")) + int(has_label and agree(v, v_unit, label, unit))

    def in_label_unit(v, v_unit, n_checks):
        if v_unit == unit:
            return v, "size", n_checks
        if unit == "g" and has_net and agree(v, v_unit, net, "g"):
            return net, "net_weight", n_checks
        if has_label and agree(v, v_unit, label, unit):
            return label, "label", n_checks
        if n_checks == 0:
            return np.nan, "unit_mismatch", 0
        return v, "size", n_checks

    if x == x and x > 0:
        total = n * x
        total_checks = checks(total, size_unit)
        if total_checks:
            return in_label_unit(total, size_unit, total_checks)
        if n > 1 and size_unit == "g":
            item_checks = checks(x, size_unit)
            if item_checks:
                if spp == 1 and agree(total, size_unit, serving * n, unit):
                    return np.nan, "ambiguous_multipack", 0
                return in_label_unit(x, size_unit, item_checks)
        if has_net and has_label:
            if agree(net, "g", label, unit):
                return (net, "net_weight", 1) if unit == "g" else (label, "label", 1)
            return np.nan, "conflict", 0
        if has_net or has_label:
            if frozen_dessert and n == 1 and size_unit == "g" and unit == "g" and has_net and 0.45 < net / total < 0.77:
                return net, "net_weight", 1
            return np.nan, "conflict", 0
        if n > 1 and size_unit == "g":
            return np.nan, "ambiguous_multipack", 0
        return in_label_unit(total, size_unit, 0)

    if has_net and has_label:
        if agree(net, "g", label, unit):
            return (net, "net_weight", 1) if unit == "g" else (label, "label", 1)
        return np.nan, "conflict", 0
    if has_label:
        return label, "label", 0
    if has_net and unit == "g":
        return net, "net_weight", 0
    return np.nan, "unit_mismatch" if has_net else "no_weight", 0


def label_check(cal, pro, fat, cho, sugar, fiber, sodium, serving, entries):
    """Compare the USDA label with the label Kroger publishes for the same UPC."""
    entries = [e for e in entries if e.get("cal") is not None]
    if not entries:
        return "unverified"
    k = min(entries, key=lambda e: abs(cal - e["cal"]))
    k_cal = k["cal"]
    if cal == 0 or k_cal == 0:
        return "conflict" if abs(cal - k_cal) >= 20 else "unverified"
    r = cal / k_cal
    same = CAL_LOW < r < CAL_HIGH
    if not same and abs(serving / 100 - 1) > 0.18 and 0.9 < r / (serving / 100) < 1.1:
        return "double_scaled"
    f = 1.0 if same else r
    compared = 0
    for mine, key in ((pro, "pro"), (fat, "fat"), (cho, "cho")):
        theirs = k.get(key)
        if theirs is not None:
            compared += 1
            if abs(mine - f * theirs) > max(2.0, 0.25 * f * theirs):
                return "conflict"
    for mine, key in ((sugar, "sugar"), (fiber, "fiber"), (sodium, "sodium")):
        theirs = k.get(key)
        if theirs is not None and mine == 0 and f * theirs >= MISSING_AS_ZERO[key]:
            return "conflict"
    if same:
        return "confirmed"
    if compared < 2:
        return "conflict"
    grams = k.get("serving_g")
    if grams and not 0.67 < (cal / serving) / (k_cal / grams) < 1.5:
        return "conflict"
    return "confirmed_other_serving"


def load_kroger(path):
    rows, labels = [], {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            item = (p.get("items") or [{}])[0]
            price = item.get("price") or {}
            if not price.get("regular"):
                continue
            net = (p.get("itemInformation") or {}).get("netWeight")
            categories = p.get("categories") or [None]
            rows.append({
                "kroger_id": p["productId"],
                "kroger_description": p.get("description"),
                "kroger_brand": p.get("brand"),
                "kroger_category": categories[0],
                "price": price["regular"],
                "promo_price": price.get("promo") or np.nan,
                "sold_by": item.get("soldBy"),
                "in_store": bool((item.get("fulfillment") or {}).get("inStore")),
                "size": item.get("size"),
                "net_weight_g": float(net.split()[0]) * LB if net else np.nan,
            })
            entries = []
            for e in p.get("nutritionInformation") or []:
                entry = {}
                for nu in e.get("nutrients") or []:
                    key, units = KROGER_NUTRIENTS.get(nu.get("code"), (None, ()))
                    if key and nu.get("quantity") is not None and (nu.get("unitOfMeasure") or {}).get("code") in units:
                        entry[key] = float(nu["quantity"])
                serving = e.get("servingSize") or {}
                factor = KROGER_SERVING.get((serving.get("unitOfMeasure") or {}).get("name"))
                if factor and serving.get("quantity"):
                    entry["serving_g"] = float(serving["quantity"]) * factor
                entries.append(entry)
            labels[p["productId"]] = entries
    return pd.DataFrame(rows), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppd", default="../ppd_items.csv")
    ap.add_argument("--kroger", default="../kroger/prices_66000124.jsonl")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    log, dropped = [], []

    def step(name, df, keep=None, reason=None):
        if keep is not None:
            gone = df[~keep]
            dropped.append(gone[["upc", "description", "kroger_description"]].assign(
                reason=reason if reason is not None else name))
            df = df[keep].copy()
        log.append({"step": name, "rows": len(df)})
        print(f"{len(df):>8}  {name}")
        return df

    ppd = pd.read_csv(a.ppd, dtype={"upc": str})
    step("PPD items", ppd)
    ppd = ppd[ppd.upc.str.fullmatch(r"\d{12}", na=False)]
    ppd = ppd[ppd.upc.map(upc_check_ok)].copy()
    ppd["kroger_id"] = ppd.upc.map(kroger_id)
    assert ppd.kroger_id.is_unique
    step("PPD items with a valid 12 digit UPC", ppd)

    kroger, labels = load_kroger(a.kroger)
    assert kroger.kroger_id.is_unique
    step("Kroger products with a price", kroger)

    df = ppd.merge(kroger, on="kroger_id", how="inner")
    step("joined on UPC", df)
    df = step("sold by unit, not by weight", df, df.sold_by == "UNIT")
    df = step("serving size in g or ml", df, df.serving_size_units.isin(["g", "ml"]))
    df = step(f"serving size of at least {MIN_SERVING} g or ml", df, df.serving_size >= MIN_SERVING)

    match = [same_product(*t) for t in zip(df.description, df.brand_name, df.brand_owner,
                                           df.kroger_description, df.kroger_brand)]
    shared = np.array([m[0] for m in match])
    brand_ok = np.array([m[1] for m in match])
    pair = df.groupby(["food_category", "kroger_category"]).kroger_id.transform("size")
    pair_share = pair / df.groupby("food_category").kroger_id.transform("size")
    rare_pair = ((pair <= 3) & (pair_share < 0.03)).fillna(False).to_numpy()
    private = df.kroger_brand.isin(PRIVATE_LABELS).to_numpy()
    df = step("USDA name and Kroger name are the same product", df,
              ~((shared == 0) & (~brand_ok | private | rare_pair)))

    frozen = df.food_category.isin(FROZEN_DESSERTS)
    pkg = [package_quantity(*t) for t in zip(df["size"], df.net_weight_g, df.serving_size,
                                             df.servings_per_package, df.serving_size_units, frozen)]
    df["package_g"] = [p[0] for p in pkg]
    df["package_g_source"] = [p[1] for p in pkg]
    df["weight_checks"] = [p[2] for p in pkg]
    df = step("package weight known and consistent", df, df.package_g > 0,
              "package weight: " + df.package_g_source)
    df = step("serving is not larger than the package", df, df.serving_size <= 1.3 * df.package_g)

    for n in NUTRIENTS:
        df[f"{n}_100g"] = df[n] / df.serving_size * 100
    df["is_liquid"] = (df.serving_size_units == "ml").astype(int)
    atwater = 4 * df.protein_100g + 9 * df.fat_100g + 4 * df.carbohydrates_100g
    alcohol = df.food_category.isin(["Alcohol", "Beer"]) | df.description.str.contains(
        r"\bWINE\b|\bBEER\b|SELTZER|MARGARITA|\bALE\b", case=False, na=False)
    ok = (df.protein_100g <= 100) & (df.fat_100g <= 100) & (df.carbohydrates_100g <= 100) \
        & (df.fiber_100g <= 100) & (df.sugars_100g <= 100) & (df.calories_100g <= 900) \
        & (df.sodium_100g <= 40000) \
        & (df.sugars_100g <= df.carbohydrates_100g + 1) & (df.fiber_100g <= df.carbohydrates_100g + 1) \
        & (df.protein_100g + df.fat_100g + df.carbohydrates_100g <= 105) \
        & ~((df.calories_100g == 0) & (atwater > 50)) \
        & ~((df.calories_100g > 2 * atwater) & (df.calories - atwater * df.serving_size / 100 > 20) & ~alcohol)
    df = step("label values physically possible", df, ok)

    df["label_check"] = [label_check(*t[:-1], labels.get(t[-1], [])) for t in
                         zip(df.calories, df.protein, df.fat, df.carbohydrates, df.sugars, df.fiber, df.sodium,
                             df.serving_size, df.kroger_id)]
    bad = df.label_check.isin(["conflict", "double_scaled"])
    comparable = df.label_check != "unverified"
    by_cat = pd.DataFrame({"cat": df.food_category, "bad": bad, "comparable": comparable}).groupby("cat").sum()
    unreliable = set(by_cat[(by_cat.comparable >= 30) & (by_cat.bad / by_cat.comparable > 0.5)].index)
    print("          categories where most USDA labels contradict Kroger:", sorted(unreliable))
    keep = ~bad & ~(df.food_category.isin(unreliable) & (df.label_check != "confirmed"))
    reason = np.where(df.food_category.isin(unreliable) & ~bad, "label: unreliable category",
                      "label: " + df.label_check)
    df = step("USDA label does not contradict Kroger's label", df, keep, pd.Series(reason, index=df.index))

    df["price_100g"] = df.price / df.package_g * 100
    lo, hi = df.price_100g.quantile([0.005, 0.995])
    df = step("price per 100 g inside the 0.5 to 99.5 percentile", df, df.price_100g.between(lo, hi))

    df["log_package_g"] = np.log(df.package_g)
    df["log_price_100g"] = np.log(df.price_100g)
    protein_g = df.protein_100g * df.package_g / 100
    df["price_per_g_protein"] = np.where(protein_g > 0, df.price / protein_g.where(protein_g > 0), np.nan)
    df["log_price_per_g_protein"] = np.log(df.price_per_g_protein)
    df["verified"] = (df.weight_checks >= 1) & df.label_check.str.startswith("confirmed")
    for name, n in (("of those, rows with protein above 0", int(df.price_per_g_protein.notna().sum())),
                    ("of those, weight and label both confirmed by a second source", int(df.verified.sum()))):
        log.append({"step": name, "rows": n})
        print(f"{n:>8}  {name}")

    cols = ["upc", "fdc_id", "brand_owner", "brand_name", "description", "food_category",
            "kroger_description", "kroger_brand", "kroger_category", "in_store", "price", "promo_price", "size",
            "package_g", "package_g_source", "weight_checks", "label_check", "verified", "is_liquid",
            "serving_size", "serving_size_units"] \
        + [f"{n}_100g" for n in NUTRIENTS] \
        + ["log_package_g", "price_100g", "log_price_100g", "price_per_g_protein", "log_price_per_g_protein"]
    os.makedirs(a.out, exist_ok=True)
    df = df.sort_values("upc")
    df[cols].to_parquet(os.path.join(a.out, "dataset.parquet"), index=False)
    pd.DataFrame(log).to_csv(os.path.join(a.out, "filter_log.csv"), index=False)
    pd.concat(dropped).to_csv(os.path.join(a.out, "dropped.csv"), index=False)


if __name__ == "__main__":
    main()
