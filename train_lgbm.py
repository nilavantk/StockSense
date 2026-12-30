from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
FEATURE_COLUMNS = [
    "Lag1", "Lag2", "Lag3", "Lag4", "Lag52",
    "Mean4", "Std4", "Mean12", "Std12", "LastWeekAveragePrice",
    "Month", "WeekOfYear", "StockCode",
]


def make_features(weekly: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """Build one row per product/week using information available before that week."""
    rows = []
    for code, product in weekly.groupby("StockCode", sort=False, observed=True):
        observed = product.set_index("WeekStart").sort_index()
        first_sale = observed.index.min()
        product_weeks = weeks[weeks >= first_sale]
        quantities = observed["Quantity"].reindex(product_weeks, fill_value=0).astype(float)
        revenue = observed["Revenue"].reindex(product_weeks, fill_value=0).astype(float)

        for position, target in enumerate(product_weeks):
            if position < 4:
                continue
            history = quantities.iloc[:position]
            prior_revenue = float(revenue.iloc[position - 1])
            prior_quantity = float(quantities.iloc[position - 1])
            last_4 = history.tail(4)
            last_12 = history.tail(12)
            rows.append({
                "StockCode": str(code),
                "WeekStart": target,
                "Quantity": float(quantities.iloc[position]),
                "Lag1": float(history.iloc[-1]),
                "Lag2": float(history.iloc[-2]),
                "Lag3": float(history.iloc[-3]),
                "Lag4": float(history.iloc[-4]),
                "Lag52": float(history.iloc[-52]) if len(history) >= 52 else 0.0,
                "Mean4": float(last_4.mean()),
                "Std4": float(last_4.std(ddof=1)),
                "Mean12": float(last_12.mean()),
                "Std12": float(last_12.std(ddof=1)),
                "LastWeekAveragePrice": prior_revenue / prior_quantity if prior_quantity else 0.0,
                "Month": int(target.month),
                "WeekOfYear": int(target.isocalendar().week),
            })
    return pd.DataFrame(rows)


def metrics(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float, float]:
    errors = predicted - actual
    wape = float(np.abs(errors).sum() / actual.sum()) if actual.sum() else float("nan")
    return float(np.abs(errors).mean()), float(np.sqrt(np.square(errors).mean())), wape


def main():
    weekly = pd.read_csv(
        ROOT / "weekly_sales.csv",
        parse_dates=["WeekStart"],
        dtype={"StockCode": "string"},
    )
    sample = pd.read_csv(ROOT / "sample.csv", dtype={"StockCode": "string"})
    products = sorted(sample["StockCode"].dropna().unique())
    if weekly.empty:
        raise ValueError("weekly_sales.csv has no complete weeks to backtest.")
    if "Revenue" not in weekly.columns:
        raise ValueError("weekly_sales.csv must contain Revenue to calculate prior-week average price.")

    weeks = pd.date_range(weekly["WeekStart"].min(), weekly["WeekStart"].max(), freq="W-MON")
    test_weeks = weeks[-8:]
    features = make_features(weekly, weeks)
    categories = sorted(features["StockCode"].unique())
    features["StockCode"] = pd.Categorical(features["StockCode"], categories=categories)

    # Match backtest.py's exact evaluation pairs: sample products, last 8 weeks,
    # and at least 4 preceding product weeks.
    weekly_by_code = {
        code: product.set_index("WeekStart")["Quantity"].sort_index()
        for code, product in weekly.groupby("StockCode", sort=False)
    }
    test_pairs = []
    for code in products:
        observed = weekly_by_code.get(code)
        if observed is None or observed.empty:
            continue
        first_sale = observed.index.min()
        product_weeks = weeks[weeks >= first_sale]
        quantities = observed.reindex(product_weeks, fill_value=0)
        for target in test_weeks:
            preceding = product_weeks[product_weeks < target]
            if target < first_sale or len(preceding) < 4:
                continue
            row = features.loc[(features["StockCode"] == code) & (features["WeekStart"] == target)]
            if row.empty:
                continue
            test_pairs.append((code, target, float(quantities.get(target, 0.0)), row.iloc[0]))

    if not test_pairs:
        raise ValueError("Not enough product history for an 8-week, 4-week rolling backtest.")

    result_rows = []
    for target in test_weeks:
        week_pairs = [pair for pair in test_pairs if pair[1] == target]
        if not week_pairs:
            continue
        training = features.loc[features["WeekStart"] < target]
        if training.empty:
            raise ValueError(f"No earlier training rows available for test week {target.date()}.")

        model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            random_state=42,
            verbosity=-1,
            n_jobs=-1,
        )
        model.fit(
            training[FEATURE_COLUMNS],
            training["Quantity"],
            categorical_feature=["StockCode"],
        )
        test_rows = pd.DataFrame([pair[3][FEATURE_COLUMNS].to_dict() for pair in week_pairs])
        test_rows["StockCode"] = pd.Categorical(test_rows["StockCode"], categories=categories)
        predicted_values = np.maximum(0.0, model.predict(test_rows[FEATURE_COLUMNS]))
        for (code, _, actual_value, test_row), predicted in zip(week_pairs, predicted_values):
            result_rows.append({
                "StockCode": code,
                "WeekStart": target,
                "ActualQuantity": actual_value,
                "LightGBMPrediction": float(predicted),
                "MovingAveragePrediction": float(test_row["Mean4"]),
                "NaivePrediction": float(test_row["Lag1"]),
            })

    results = pd.DataFrame(result_rows)
    if len(results) != 160:
        raise ValueError(
            f"Expected the same 160 product-week predictions as backtest.py; got {len(results)}."
        )

    actual = results["ActualQuantity"].to_numpy(dtype=float)
    predictions = {
        "LightGBM": results["LightGBMPrediction"].to_numpy(dtype=float),
        "Moving average": results["MovingAveragePrediction"].to_numpy(dtype=float),
        "Naive": results["NaivePrediction"].to_numpy(dtype=float),
    }
    print(f"Product-week predictions: {len(results)}")
    print(f"Test weeks: {test_weeks[0].date()} through {test_weeks[-1].date()}")
    for name, predicted in predictions.items():
        mae, rmse, wape = metrics(actual, predicted)
        wape_text = f"{wape:.2%}" if np.isfinite(wape) else "undefined (total actual quantity is zero)"
        print(f"{name} — MAE: {mae:.2f}, RMSE: {rmse:.2f}, WAPE: {wape_text}")

    results.to_csv(ROOT / "lgbm_results.csv", index=False, date_format="%Y-%m-%d")
    print(f"Saved predictions: {ROOT / 'lgbm_results.csv'}")


if __name__ == "__main__":
    main()
