from pathlib import Path

import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder


ROOT = Path(__file__).resolve().parent
INPUT_PATH = ROOT / "clean_sales.csv"
OUTPUT_PATH = ROOT / "rules.csv"
OUTPUT_COLUMNS = [
    "antecedent_products",
    "antecedent_names",
    "consequent_products",
    "consequent_names",
    "support",
    "confidence",
    "lift",
]


def joined(values, names):
    ordered = sorted(str(value) for value in values)
    return " | ".join(ordered), " | ".join(names.get(code, code) for code in ordered)


def main():
    sales = pd.read_csv(
        INPUT_PATH,
        usecols=["Invoice", "StockCode", "Description"],
        dtype={"Invoice": "string", "StockCode": "string", "Description": "string"},
    ).dropna(subset=["Invoice", "StockCode"])

    if sales.empty:
        pd.DataFrame(columns=OUTPUT_COLUMNS).to_csv(OUTPUT_PATH, index=False)
        print("No association rules found: clean_sales.csv has no usable invoice/product rows.")
        return

    # Select products by number of distinct invoices, then retain every invoice
    # (even one with no selected product) in the support denominator.
    frequent_products = (
        sales.groupby("StockCode", sort=False)["Invoice"]
        .nunique()
        .sort_values(ascending=False, kind="stable")
        .head(500)
        .index
    )
    product_names = (
        sales.dropna(subset=["Description"])
        .groupby(["StockCode", "Description"], sort=False)
        .size()
        .rename("Count")
        .reset_index()
        .sort_values(["StockCode", "Count", "Description"], ascending=[True, False, True], kind="stable")
        .drop_duplicates("StockCode")
        .set_index("StockCode")["Description"]
        .astype(str)
        .to_dict()
    )
    selected = set(frequent_products)
    baskets = (
        sales.groupby("Invoice", sort=False)["StockCode"]
        .apply(lambda codes: sorted(set(codes).intersection(selected)))
        .tolist()
    )
    encoder = TransactionEncoder()
    sparse_matrix = encoder.fit(baskets).transform(baskets, sparse=True)
    encoded = pd.DataFrame.sparse.from_spmatrix(sparse_matrix, columns=encoder.columns_)
    itemsets = fpgrowth(encoded, min_support=0.01, use_colnames=True, max_len=3)

    if itemsets.empty or itemsets["itemsets"].map(len).max() < 2:
        rules = pd.DataFrame(columns=OUTPUT_COLUMNS)
    else:
        mined = association_rules(itemsets, metric="lift", min_threshold=1.0)
        mined = mined.loc[mined["lift"] > 1].copy()
        rows = []
        for rule in mined.itertuples(index=False):
            left_codes, left_names = joined(rule.antecedents, product_names)
            right_codes, right_names = joined(rule.consequents, product_names)
            rows.append({
                "antecedent_products": left_codes,
                "antecedent_names": left_names,
                "consequent_products": right_codes,
                "consequent_names": right_names,
                "support": float(rule.support),
                "confidence": float(rule.confidence),
                "lift": float(rule.lift),
            })
        rules = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
        if not rules.empty:
            rules = rules.sort_values("lift", ascending=False, kind="stable")

    rules.to_csv(OUTPUT_PATH, index=False, float_format="%.8g")
    invoice_count = len(baskets)
    if rules.empty:
        print(f"No association rules found at min_support=0.01 from {invoice_count:,} invoices.")
    else:
        print(f"Mined {len(rules):,} association rules from {invoice_count:,} invoices.")
        print(f"Saved rules to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
