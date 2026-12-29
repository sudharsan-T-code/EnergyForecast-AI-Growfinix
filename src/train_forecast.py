from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
)

from statsmodels.tsa.statespace.sarimax import SARIMAX


DATA_PATH = Path("data/processed/india_daily_power_demand_5y.csv")
RESULT_DIR = Path("results")
FIGURE_DIR = RESULT_DIR / "figures"

TARGET = "max_demand_met_total_mw"

TEST_DAYS = 35

SARIMAX_ORDER = (1, 1, 1)
SEASONAL_ORDER = (1, 0, 1, 7)


def create_annual_features(dates, origin):
    """Create annual Fourier terms and a linear trend feature."""

    dates = pd.DatetimeIndex(dates)

    day_of_year = dates.day_of_year.to_numpy()
    annual_position = (day_of_year - 1) / 365.25

    features = {}

    for harmonic in range(1, 4):
        features[f"year_sin_{harmonic}"] = np.sin(
            2 * np.pi * harmonic * annual_position
        )

        features[f"year_cos_{harmonic}"] = np.cos(
            2 * np.pi * harmonic * annual_position
        )

    features["trend_years"] = (
        (dates - origin).days / 365.25
    )

    return pd.DataFrame(features, index=dates)


def calculate_metrics(actual, predicted):
    """Calculate standard forecasting error metrics."""

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAPE_percent": (
            mean_absolute_percentage_error(actual, predicted) * 100
        ),
    }


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("POWERCAST AI - MODEL TRAINING AND EVALUATION")
    print("=" * 65)

    # Load the cleaned dataset.
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")

    series = df[TARGET].astype(float).asfreq("D")

    if series.isna().any():
        raise ValueError("Missing values found in forecasting dataset.")

    print("\nDATASET")
    print("Observations:", len(series))
    print("Start:", series.index.min().date())
    print("End:", series.index.max().date())

    # Chronological holdout.
    train = series.iloc[:-TEST_DAYS]
    test = series.iloc[-TEST_DAYS:]

    print("\nCHRONOLOGICAL VALIDATION")
    print("Training observations:", len(train))
    print("Testing observations:", len(test))
    print("Training ends:", train.index[-1].date())
    print("Testing starts:", test.index[0].date())
    print("Testing ends:", test.index[-1].date())

    # Model 1: Weekly seasonal-naive baseline.
    last_week = train.iloc[-7:].to_numpy()

    baseline_predictions = pd.Series(
        np.resize(last_week, TEST_DAYS),
        index=test.index,
        name="Seasonal_Naive"
    )

    # Model 2: SARIMAX with annual Fourier features.
    print("\nFITTING SARIMAX MODEL...")
    print("Order:", SARIMAX_ORDER)
    print("Seasonal order:", SEASONAL_ORDER)

    origin = series.index.min()

    train_exog = create_annual_features(train.index, origin)
    test_exog = create_annual_features(test.index, origin)

    model = SARIMAX(
        train,
        exog=train_exog,
        order=SARIMAX_ORDER,
        seasonal_order=SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted_model = model.fit(
        disp=False,
        maxiter=150
    )

    print("SARIMAX fitting completed.")
    print(
        "Converged:",
        fitted_model.mle_retvals.get("converged", "Unknown")
    )

    sarimax_forecast = fitted_model.get_forecast(
        steps=TEST_DAYS,
        exog=test_exog
    )

    sarimax_predictions = pd.Series(
        sarimax_forecast.predicted_mean.to_numpy(),
        index=test.index,
        name="SARIMAX"
    )

    # Compare evaluation metrics.
    baseline_metrics = calculate_metrics(
        test,
        baseline_predictions
    )

    sarimax_metrics = calculate_metrics(
        test,
        sarimax_predictions
    )

    metrics = pd.DataFrame(
        [
            {"Model": "Weekly Seasonal Naive", **baseline_metrics},
            {"Model": "SARIMAX", **sarimax_metrics},
        ]
    )

    metrics.to_csv(RESULT_DIR / "model_metrics.csv", index=False)

    # Store actual values and predictions.
    comparison = pd.DataFrame({
        "actual_mw": test,
        "seasonal_naive_mw": baseline_predictions,
        "sarimax_mw": sarimax_predictions
    })

    comparison.to_csv(
        RESULT_DIR / "model_evaluation_predictions.csv"
    )

    print("\nMODEL PERFORMANCE COMPARISON")
    print("-" * 65)
    print(metrics.round(2).to_string(index=False))

    # Select the model with the lower MAE.
    if sarimax_metrics["MAE"] < baseline_metrics["MAE"]:
        selected_model = "SARIMAX"
    else:
        selected_model = "Weekly Seasonal Naive"

    print("\nSELECTED MODEL:", selected_model)

    # Plot validation results.
    plt.figure(figsize=(14, 6))

    history = train.iloc[-120:]

    plt.plot(
        history.index,
        history,
        label="Training demand",
        linewidth=1
    )

    plt.plot(
        test.index,
        test,
        label="Actual demand",
        linewidth=2
    )

    plt.plot(
        test.index,
        baseline_predictions,
        label="Seasonal Naive",
        linestyle="--"
    )

    plt.plot(
        test.index,
        sarimax_predictions,
        label="SARIMAX",
        linestyle="--"
    )

    plt.title("Power Demand Forecast - Model Validation")
    plt.xlabel("Date")
    plt.ylabel("Maximum Demand (MW)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "model_evaluation.png",
        dpi=150
    )

    plt.close()

    print("\nSAVED FILES")
    print("results/model_metrics.csv")
    print("results/model_evaluation_predictions.csv")
    print("results/figures/model_evaluation.png")

    print("\nMODEL EVALUATION COMPLETED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
