from collections import defaultdict
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT / "online_retail_II.xlsx"
SHEETS = ["Year 2009-2010", "Year 2010-2011"]
TEXT_COLUMNS = ["Invoice", "StockCode", "Description", "Country"]
OUTPUT_COLUMNS = [
    "Invoice", "StockCode", "Description", "Quantity", "InvoiceDate",
    "Price", "Customer ID", "Country", "Revenue",
]


def report(step, frame):
    print(f"{step}: {len(frame):,} rows")


def clean_text(series):
    return series.astype("string").str.strip().replace("", pd.NA)


def remove_cancellations(frame):
    """Match each cancellation to one latest earlier, identical customer sale."""
    frame = frame.sort_values("InvoiceDate", kind="stable").copy()
    is_cancel = frame["Invoice"].str.startswith("C", na=False)
    sales_by_key = defaultdict(list)
    removed_sales = set()

    for idx, row in frame.iterrows():
        customer = row["Customer ID"]
        if pd.isna(customer):
            continue
        # Retail cancellations can carry the sale quantity as a negative value.
        # Compare magnitudes so the cancellation reverses its matching sale.
        key = (customer, row["StockCode"], abs(row["Quantity"]))
        if is_cancel.at[idx]:
            candidates = sales_by_key.get(key)
            if candidates:
                removed_sales.add(candidates.pop())
        else:
            sales_by_key[key].append(idx)

    return frame.loc[~is_cancel & ~frame.index.isin(removed_sales)].copy()


def main():
    frames = []
    for sheet in SHEETS:
        part = pd.read_excel(
            WORKBOOK,
            sheet_name=sheet,
            engine="openpyxl",
            dtype={"Invoice": "string", "StockCode": "string"},
        )
        frames.append(part)
        report(f"Loaded {sheet}", part)

    sales = pd.concat(frames, ignore_index=True)
    report("Combined sheets", sales)

    sales = sales.drop_duplicates().copy()
    report("Removed exact duplicate rows", sales)

    for column in TEXT_COLUMNS:
        sales[column] = clean_text(sales[column])
    sales["StockCode"] = sales["StockCode"].str.upper()
    sales["Customer ID"] = clean_text(sales["Customer ID"])
    sales["InvoiceDate"] = pd.to_datetime(sales["InvoiceDate"], errors="coerce")
    sales["Quantity"] = pd.to_numeric(sales["Quantity"], errors="coerce")
    sales["Price"] = pd.to_numeric(sales["Price"], errors="coerce")
    report("Trimmed text and normalized types", sales)

    sales = remove_cancellations(sales)
    report("Matched cancellations and removed cancellation rows", sales)

    valid = (
        sales["Description"].notna()
        & sales["Quantity"].gt(0)
        & sales["Price"].gt(0)
        & sales["InvoiceDate"].notna()
    )
    sales = sales.loc[valid].copy()
    report("Removed blank descriptions, nonpositive quantity/price, and invalid dates", sales)

    code_ok = sales["StockCode"].str.match(r"^\d{5}", na=False)
    removed = sales.loc[~code_ok, ["StockCode", "Description"]].drop_duplicates()
    print("Removed StockCodes and descriptions (code does not start with 5 digits):")
    if removed.empty:
        print("  (none)")
    else:
        print(removed.to_string(index=False))
    sales = sales.loc[code_ok].copy()
    report("Kept StockCodes starting with 5 digits", sales)

    # Resolve inconsistent labels using each product's most frequent description.
    most_common = (
        sales.groupby(["StockCode", "Description"], dropna=False)
        .size()
        .rename("frequency")
        .reset_index()
        .sort_values(["StockCode", "frequency", "Description"], ascending=[True, False, True], kind="stable")
        .drop_duplicates("StockCode")
        .set_index("StockCode")["Description"]
    )
    sales["Description"] = sales["StockCode"].map(most_common)
    report("Assigned most common description per StockCode", sales)

    # Blank customer IDs and all countries are intentionally retained.
    report("Retained blank Customer IDs and all countries", sales)

    sales["Revenue"] = sales["Quantity"] * sales["Price"]
    report("Added Revenue", sales)
    sales = sales.sort_values(["InvoiceDate", "Invoice", "StockCode"], kind="stable")
    sales[OUTPUT_COLUMNS].to_csv(ROOT / "clean_sales.csv", index=False)
    report("Saved clean_sales.csv", sales)

    dated = sales.copy()
    dated["WeekStart"] = dated["InvoiceDate"].dt.to_period("W-SUN").dt.start_time
    first_date, last_date = dated["InvoiceDate"].min(), dated["InvoiceDate"].max()
    first_week, last_week = dated["WeekStart"].min(), dated["WeekStart"].max()
    complete_start = first_week + (pd.Timedelta(days=7) if first_date > first_week else pd.Timedelta(days=0))
    complete_end = last_week - (
        pd.Timedelta(days=7)
        if last_date.normalize() < (last_week + pd.Timedelta(days=6)).normalize()
        else pd.Timedelta(days=0)
    )
    weekly = (
        dated.groupby(["StockCode", "WeekStart"], as_index=False)[["Quantity", "Revenue"]]
        .sum()
    )
    weekly = weekly.loc[weekly["WeekStart"].between(complete_start, complete_end)].copy()
    report("Aggregated sales and dropped incomplete boundary weeks", weekly)

    if not weekly.empty:
        all_weeks = pd.date_range(weekly["WeekStart"].min(), weekly["WeekStart"].max(), freq="W-MON")
        product_ranges = (
            weekly.groupby("StockCode")["WeekStart"]
            .min()
            .rename("FirstWeek")
        )
        grid = pd.concat(
            [
                pd.DataFrame({"StockCode": code, "WeekStart": all_weeks[all_weeks >= start]})
                for code, start in product_ranges.items()
            ],
            ignore_index=True,
        )
        weekly = grid.merge(weekly, on=["StockCode", "WeekStart"], how="left")
        weekly[["Quantity", "Revenue"]] = weekly[["Quantity", "Revenue"]].fillna(0)
        weekly = weekly.sort_values(["StockCode", "WeekStart"], kind="stable")
    weekly = weekly[["StockCode", "WeekStart", "Quantity", "Revenue"]]
    weekly.to_csv(ROOT / "weekly_sales.csv", index=False, date_format="%Y-%m-%d")
    report("Filled zero-sales weeks and saved weekly_sales.csv", weekly)

    sample_start = sales["InvoiceDate"].max() - pd.DateOffset(months=6)
    recent_sales = sales.loc[sales["InvoiceDate"] >= sample_start]
    top_codes = (
        recent_sales.groupby("StockCode")["Quantity"]
        .sum()
        .nlargest(20)
        .index
    )
    sample = recent_sales.loc[recent_sales["StockCode"].isin(top_codes), OUTPUT_COLUMNS]
    sample_path = ROOT / "sample.csv"
    sample.to_csv(sample_path, index=False, date_format="%Y-%m-%d %H:%M:%S", float_format="%.2f")
    sample_size = sample_path.stat().st_size
    print(f"sample.csv size: {sample_size:,} bytes ({sample_size / (1024 * 1024):.2f} MiB)")
    if sample_size >= 4 * 1024 * 1024:
        raise ValueError("sample.csv must be under 4 MiB; reduce the selected sample before uploading.")
    report("Saved all clean rows in the last 6 months for the 20 highest-quantity products", sample)


if __name__ == "__main__":
    main()
