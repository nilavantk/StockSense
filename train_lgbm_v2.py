from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
FEATURE_COLUMNS = [
    "ScaledLag1", "ScaledLag2", "ScaledLag3", "ScaledLag4", "ScaledLag52",
    "ScaledMean4", "ScaledStd4", "ScaledMean12", "ScaledStd12", "LogScale",
    "LastWeekAveragePrice", "Month", "WeekOfYear", "StockCode",
]
PARAMETER_GRID = [
    {"objective": "regression_l1", "n_estimators": 100, "learning_rate": 0.05},
    {"objective": "regression_l1", "n_estimators": 200, "learning_rate": 0.03},
    {"objective": "regression_l2", "n_estimators": 100, "learning_rate": 0.05},
    {"objective": "regression_l2", "n_estimators": 200, "learning_rate": 0.03},
]


def make_features(weekly: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """Build normalized rows using only quantities and revenue before each target week."""
    rows = []
    for code, product in weekly.groupby("StockCode", sort=False, observed=True):
        observed = product.set_index("WeekStart").sort_index()
        first_sale = observed.index.min()
        product_weeks = weeks[weeks >= first_sale]
        quantities = observed["Quantity"].reindex(product_weeks, fill_value=0).astype(float)
        revenue = observed["Revenue"].reindex(product_weeks, fill_value=0).astype(float)

        for position, target in enumerate(product_weeks):
            # Four past weeks are needed for scale and for the same eligibility
            # rule used by backtest.py.
            if position < 4:
                continue
            history = quantities.iloc[:position]
            scale = float(history.tail(4).mean()) + 1.0
            last_4 = history.tail(4)
            last_12 = history.tail(12)
            prior_quantity = float(quantities.iloc[position - 1])
            prior_revenue = float(revenue.iloc[position - 1])

            def lag(k: int) -> float:
                return float(history.iloc[-k]) if len(history) >= k else np.nan

            rows.append({
                "StockCode": str(code),
                "WeekStart": target,
                "Quantity": float(quantities.iloc[position]),
                "ScaledTarget": float(quantities.iloc[position]) / scale,
                "Scale": scale,
                "ScaledLag1": lag(1) / scale,
                "ScaledLag2": lag(2) / scale,
                "ScaledLag3": lag(3) / scale,
                "ScaledLag4": lag(4) / scale,
                "ScaledLag52": lag(52) / scale,
                "ScaledMean4": float(last_4.mean()) / scale,
                "ScaledStd4": float(last_4.std(ddof=1)) / scale,
                "ScaledMean12": float(last_12.mean()) / scale,
                "ScaledStd12": float(last_12.std(ddof=1)) / scale,
                "LogScale": float(np.log(scale)),
                "LastWeekAveragePrice": prior_revenue / prior_quantity if prior_quantity else 0.0,
                "Month": int(target.month),
                "WeekOfYear": int(target.isocalendar().week),
            })
    return pd.DataFrame(rows)


def fit_predict(training: pd.DataFrame, prediction_rows: pd.DataFrame, params: dict) -> np.ndarray:
    """Fit on the supplied earlier rows and rescale quantity predictions."""
    train = training.copy()
    test = prediction_rows.copy()
    categories = sorted(train["StockCode"].astype(str).unique())
    train["StockCode"] = pd.Categorical(train["StockCode"].astype(str), categories=categories)
    test["StockCode"] = pd.Categorical(test["StockCode"].astype(str), categories=categories)

    model = lgb.LGBMRegressor(
        **params,
        num_leaves=15,
        random_state=42,
        verbosity=-1,
        n_jobs=-1,
    )
    model.fit(
        train[FEATURE_COLUMNS],
        train["ScaledTarget"],
        categorical_feature=["StockCode"],
    )
    normalized = model.predict(test[FEATURE_COLUMNS])
    return np.maximum(0.0, normalized * test["Scale"].to_numpy(dtype=float))


def metrics(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float, float, float]:
    errors = predicted - actual
    total_actual = float(actual.sum())
    wape = float(np.abs(errors).sum() / total_actual) if total_actual else float("nan")
    under_share = float(np.mean(predicted < actual))
    return (
        float(np.abs(errors).mean()),
        float(np.sqrt(np.square(errors).mean())),
        wape,
        under_share,
    )


def print_metrics(name: str, actual: np.ndarray, predicted: np.ndarray) -> None:
    mae, rmse, wape, under_share = metrics(actual, predicted)
    wape_text = f"{wape:.2%}" if np.isfinite(wape) else "undefined"
    print(
        f"{name}: MAE {mae:.2f} | RMSE {rmse:.2f} | WAPE {wape_text} | "
        f"under-predictions {under_share:.2%}"
    )


def main():
    weekly = pd.read_csv(
        ROOT / "weekly_sales.csv",
        parse_dates=["WeekStart"],
        dtype={"StockCode": "string"},
    )
    sample = pd.read_csv(ROOT / "sample.csv", dtype={"StockCode": "string"})
    if weekly.empty:
        raise ValueError("weekly_sales.csv has no complete weeks to backtest.")
    if "Revenue" not in weekly.columns:
        raise ValueError("weekly_sales.csv must contain Revenue for prior-week average price.")

    products = sorted(sample["StockCode"].dropna().unique())
    weeks = pd.date_range(weekly["WeekStart"].min(), weekly["WeekStart"].max(), freq="W-MON")
    if len(weeks) < 16:
        raise ValueError("At least 16 complete weeks are needed for 8 validation and 8 test weeks.")
    validation_weeks = weeks[-16:-8]
    test_weeks = weeks[-8:]
    features = make_features(weekly, weeks)

    # Hold out the eight weeks immediately before the final test horizon.
    # Each candidate is fitted before validation starts; subsequent validation
    # feature rows may use quantities that were already observed by that week.
    validation_start = validation_weeks[0]
    validation_rows = features.loc[features["WeekStart"].isin(validation_weeks)].copy()
    validation_train = features.loc[features["WeekStart"] < validation_start]
    if validation_train.empty or validation_rows.empty:
        raise ValueError("Could not form the eight-week validation split.")

    print(f"Validation weeks: {validation_weeks[0].date()} through {validation_weeks[-1].date()}")
    scored_params = []
    validation_actual = validation_rows["Quantity"].to_numpy(dtype=float)
    for params in PARAMETER_GRID:
        validation_predictions = fit_predict(validation_train, validation_rows, params)
        mae = float(np.mean(np.abs(validation_predictions - validation_actual)))
        scored_params.append((mae, params))
        print(
            f"Validation {params['objective']} trees={params['n_estimators']} "
            f"lr={params['learning_rate']:.2f}: MAE {mae:.2f}"
        )
    selected_params = min(scored_params, key=lambda item: item[0])[1]
    print(f"Selected using validation MAE only: {selected_params}")

    # Build exactly the eligible product-week set used by backtest.py.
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
            feature_row = features.loc[
                (features["StockCode"] == code) & (features["WeekStart"] == target)
            ]
            if feature_row.empty:
                continue
            test_pairs.append((code, target, float(quantities.get(target, 0.0)), feature_row.iloc[0]))
    if len(test_pairs) != 160:
        raise ValueError(f"Expected the same 160 product-week predictions as backtest.py; got {len(test_pairs)}.")

    # Predict each test product/week exactly once, with a model trained only on
    # target weeks before that week. Parameters were already selected on validation.
    result_rows = []
    for target in test_weeks:
        week_pairs = [pair for pair in test_pairs if pair[1] == target]
        training = features.loc[features["WeekStart"] < target]
        test_rows = pd.DataFrame([pair[3].to_dict() for pair in week_pairs])
        v2_predictions = fit_predict(training, test_rows, selected_params)
        for (code, _, actual, row), predicted in zip(week_pairs, v2_predictions):
            result_rows.append({
                "StockCode": code,
                "WeekStart": target,
                "ActualQuantity": actual,
                "LightGBMV2Prediction": float(predicted),
                "MovingAveragePrediction": float(row["Scale"] - 1.0),
                "NaivePrediction": float(row["ScaledLag1"] * row["Scale"]),
            })

    results = pd.DataFrame(result_rows)
    v1_path = ROOT / "lgbm_results.csv"
    if not v1_path.exists():
        raise FileNotFoundError("Run train_lgbm.py first to create lgbm_results.csv for the v1 comparison.")
    v1 = pd.read_csv(v1_path, dtype={"StockCode": "string"}, parse_dates=["WeekStart"])
    comparison = results.merge(
        v1[["StockCode", "WeekStart", "ActualQuantity", "LightGBMPrediction"]],
        on=["StockCode", "WeekStart"],
        how="left",
        validate="one_to_one",
        suffixes=("", "V1"),
    )
    if comparison["LightGBMPrediction"].isna().any() or len(comparison) != 160:
        raise ValueError("lgbm_results.csv does not contain the matching 160 v1 test predictions.")
    if not np.allclose(comparison["ActualQuantity"], comparison["ActualQuantityV1"]):
        raise ValueError("Actual quantities in v1 results do not match the current test rows.")
    comparison = comparison.drop(columns=["ActualQuantityV1"]).rename(
        columns={"LightGBMPrediction": "LightGBMV1Prediction"}
    )

    actual = comparison["ActualQuantity"].to_numpy(dtype=float)
    print(f"Test weeks: {test_weeks[0].date()} through {test_weeks[-1].date()}")
    print_metrics("LightGBM v2", actual, comparison["LightGBMV2Prediction"].to_numpy(dtype=float))
    print_metrics("LightGBM v1", actual, comparison["LightGBMV1Prediction"].to_numpy(dtype=float))
    print_metrics("Moving average", actual, comparison["MovingAveragePrediction"].to_numpy(dtype=float))
    print_metrics("Naive", actual, comparison["NaivePrediction"].to_numpy(dtype=float))

    output_path = ROOT / "lgbm_v2_results.csv"
    comparison.to_csv(output_path, index=False, date_format="%Y-%m-%d")
    print(f"Saved predictions: {output_path}")


if __name__ == "__main__":
    main()
