"""Test R² with and without the multipack rows listed in data/known_errors.csv.

The rows stay in the dataset. This only shows how much they move the test scores.
"""
import pandas as pd


def r2(y, resid):
    return 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    bad = pd.read_csv("data/known_errors.csv", dtype={"upc": str}).upc
    data = pd.read_parquet("data/dataset.parquet", columns=["upc"])
    assert bad.isin(data.upc).all()
    pred = pd.read_csv("results/h2_test_predictions.csv", dtype={"upc": str})
    keep = ~pred.upc.isin(bad)
    rows = []
    for model in ["ridge", "boosting"]:
        resid = pred.actual - pred[model]
        rows.append({"model": model, "r2_all_test_rows": r2(pred.actual, resid),
                     "r2_without_known_errors": r2(pred.actual[keep], resid[keep])})
    out = pd.DataFrame(rows)
    gap = out.set_index("model").loc["boosting"] - out.set_index("model").loc["ridge"]
    out.loc[len(out)] = ["boosting minus ridge", gap.iloc[0], gap.iloc[1]]
    out["known_errors_in_test"] = int((~keep).sum())
    out["known_errors_in_dataset"] = len(bad)
    out.to_csv("results/sensitivity_known_errors.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
