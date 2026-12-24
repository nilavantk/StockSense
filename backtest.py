from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent


def main():
    weekly = pd.read_csv(ROOT / "weekly_sales.csv", parse_dates=["WeekStart"], dtype={"StockCode": "string"})
    sample = pd.read_csv(ROOT / "sample.csv", dtype={"StockCode": "string"})
    products = sorted(sample["StockCode"].dropna().unique())
    if weekly.empty:
        raise ValueError("weekly_sales.csv has no complete weeks to backtest.")

    weeks = pd.date_range(weekly["WeekStart"].min(), weekly["WeekStart"].max(), freq="W-MON")
    test_weeks = weeks[-8:]
    actual_values = []
    predicted_values = []
    for code in products:
        observed = weekly.loc[weekly["StockCode"] == code].set_index("WeekStart")["Quantity"]
        if observed.empty:
            continue
        first_sale = observed.index.min()
        product_weeks = weeks[weeks >= first_sale]
        quantities = observed.reindex(product_weeks, fill_value=0)
        for target in test_weeks:
            preceding = product_weeks[product_weeks < target]
            if target < first_sale or len(preceding) < 4:
                continue
            history = quantities.reindex(preceding[-4:]).to_numpy(dtype=float)
            prediction = float(history.mean())
            actual = float(quantities.get(target, 0.0))
            predicted_values.append(prediction)
            actual_values.append(actual)

    if not actual_values:
        raise ValueError("Not enough product history for an 8-week, 4-week rolling backtest.")

    errors = np.asarray(predicted_values) - np.asarray(actual_values)
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    print(f"Products evaluated: {len(products)}")
    print(f"Product-week predictions: {len(errors)}")
    print(f"Test weeks: {test_weeks[0].date()} through {test_weeks[-1].date()}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")


if __name__ == "__main__":
    main()
