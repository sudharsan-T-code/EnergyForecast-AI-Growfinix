from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX


DATA_PATH = Path("data/processed/india_daily_power_demand_5y.csv")

MODEL_DIR = Path("models")
RESULT_DIR = Path("results")
FIGURE_DIR = RESULT_DIR / "figures"

TARGET = "max_demand_met_total_mw"

SARIMAX_ORDER = (1, 1, 1)
SEASONAL_ORDER = (1, 0, 1, 7)


def create_annual_features(dates, origin):
    dates = pd.DatetimeIndex(dates)

    annual_position = (dates.day_of_year.to_numpy() - 1) / 365.25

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


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("POWERCAST AI - JANUARY 2027 POWER DEMAND FORECAST")
    print("=" * 65)

    # Load all available historical observations.
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")

    series = df[TARGET].astype(float).asfreq("D")

    if series.isna().any():
        raise ValueError("Missing values found in training data.")

    print("\nHISTORICAL DATA")
    print("Observations:", len(series))
    print("Training start:", series.index.min().date())
    print("Training end:", series.index.max().date())

    # Generate 35 days to cover December 28 through January 31.
    future_dates = pd.date_range(
        start=series.index[-1] + pd.Timedelta(days=1),
        periods=35,
        freq="D"
    )

    future_exog = create_annual_features(
        future_dates,
        series.index.min()
    )

    train_exog = create_annual_features(
        series.index,
        series.index.min()
    )

    # Fit SARIMAX on the complete five-year dataset.
    print("\nTRAINING FINAL SARIMAX MODEL...")

    model = SARIMAX(
        series,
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

    converged = fitted_model.mle_retvals.get("converged", "Unknown")

    print("Model training completed.")
    print("Converged:", converged)

    # Save the trained model.
    model_path = MODEL_DIR / "sarimax_power_demand.pkl"
    fitted_model.save(str(model_path))

    # Generate the full 35-day forecast with 95% intervals.
    forecast_result = fitted_model.get_forecast(
        steps=len(future_dates),
        exog=future_exog
    )

    forecast_frame = forecast_result.summary_frame(alpha=0.05)

    full_forecast = pd.DataFrame({
        "forecast_mw": forecast_frame["mean"].to_numpy(),
        "lower_95_mw": forecast_frame["mean_ci_lower"].to_numpy(),
        "upper_95_mw": forecast_frame["mean_ci_upper"].to_numpy()
    }, index=future_dates)

    full_forecast.index.name = "date"

    full_path = RESULT_DIR / "forecast_path_dec28_2026_to_jan31_2027.csv"
    full_forecast.to_csv(full_path)

    # Extract January 1-31, 2027.
    january = full_forecast.loc["2027-01-01":"2027-01-31"].copy()

    if len(january) != 31:
        raise ValueError(
            f"Expected 31 January forecasts, found {len(january)}."
        )

    january_path = RESULT_DIR / "january_2027_power_demand_forecast.csv"
    january.to_csv(january_path)

    # Prepare forecast summary.
    summary = {
        "model": "SARIMAX",
        "sarimax_order": list(SARIMAX_ORDER),
        "seasonal_order": list(SEASONAL_ORDER),
        "historical_data_start": str(series.index.min().date()),
        "historical_data_end": str(series.index.max().date()),
        "forecast_period": "2027-01-01 to 2027-01-31",
        "forecast_days": int(len(january)),
        "average_daily_demand_forecast_mw": round(
            float(january["forecast_mw"].mean()), 2
        ),
        "highest_daily_demand_forecast_mw": round(
            float(january["forecast_mw"].max()), 2
        ),
        "highest_demand_forecast_date": str(
            january["forecast_mw"].idxmax().date()
        ),
        "lowest_daily_demand_forecast_mw": round(
            float(january["forecast_mw"].min()), 2
        ),
        "average_lower_95_mw": round(
            float(january["lower_95_mw"].mean()), 2
        ),
        "average_upper_95_mw": round(
            float(january["upper_95_mw"].mean()), 2
        )
    }

    summary_path = RESULT_DIR / "forecast_summary.json"

    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=4)

    # Plot historical demand and the complete forecast path.
    plt.figure(figsize=(14, 6))

    history = series.tail(120)

    plt.plot(
        history.index,
        history.values,
        label="Historical demand",
        linewidth=1.5
    )

    plt.plot(
        full_forecast.index,
        full_forecast["forecast_mw"],
        label="SARIMAX forecast",
        linewidth=2
    )

    plt.fill_between(
        full_forecast.index,
        full_forecast["lower_95_mw"],
        full_forecast["upper_95_mw"],
        alpha=0.2,
        label="95% confidence interval"
    )

    plt.axvline(
        pd.Timestamp("2027-01-01"),
        linestyle="--",
        label="January 2027 starts"
    )

    plt.title("India - January 2027 Power Demand Forecast")
    plt.xlabel("Date")
    plt.ylabel("Maximum Demand (MW)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    figure_path = FIGURE_DIR / "january_2027_power_demand_forecast.png"
    plt.savefig(figure_path, dpi=150)
    plt.close()

    # Print final results.
    print("\nJANUARY 2027 FORECAST SUMMARY")
    print("-" * 65)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nFIRST 5 JANUARY FORECASTS")
    print(january.head().round(2).to_string())

    print("\nLAST 5 JANUARY FORECASTS")
    print(january.tail().round(2).to_string())

    print("\nSAVED OUTPUTS")
    print("Model:", model_path)
    print("January forecast:", january_path)
    print("Full forecast path:", full_path)
    print("Summary:", summary_path)
    print("Visualization:", figure_path)

    print("\nJANUARY 2027 FORECAST COMPLETED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    main()
