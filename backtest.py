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
    naive_values = []
    results = []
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
            naive_prediction = float(history[-1])
            actual = float(quantities.get(target, 0.0))
            predicted_values.append(prediction)
            naive_values.append(naive_prediction)
            actual_values.append(actual)
            results.append({
                "StockCode": code,
                "WeekStart": target,
                "ActualQuantity": actual,
                "PredictedQuantity": prediction,
                "NaivePrediction": naive_prediction,
            })

    if not actual_values:
        raise ValueError("Not enough product history for an 8-week, 4-week rolling backtest.")

    errors = np.asarray(predicted_values) - np.asarray(actual_values)
    naive_errors = np.asarray(naive_values) - np.asarray(actual_values)
    actual_array = np.asarray(actual_values)
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    average_actual = float(np.mean(actual_array))
    total_actual = float(np.sum(actual_array))
    wape = float(np.sum(np.abs(errors)) / total_actual) if total_actual else float("nan")
    naive_mae = float(np.mean(np.abs(naive_errors)))
    naive_rmse = float(np.sqrt(np.mean(naive_errors**2)))
    results_path = ROOT / "backtest_results.csv"
    pd.DataFrame(results).to_csv(results_path, index=False, date_format="%Y-%m-%d")

    print(f"Products evaluated: {len(products)}")
    print(f"Product-week predictions: {len(errors)}")
    print(f"Test weeks: {test_weeks[0].date()} through {test_weeks[-1].date()}")
    print(f"Average actual weekly quantity: {average_actual:.2f}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"WAPE: {wape:.2%}" if np.isfinite(wape) else "WAPE: undefined (total actual quantity is zero)")
    print(f"Naive forecast MAE: {naive_mae:.2f}")
    print(f"Naive forecast RMSE: {naive_rmse:.2f}")
    print(f"Saved actual vs predicted results: {results_path}")


if __name__ == "__main__":
    main()
