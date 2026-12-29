from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DATA_PATH = Path("data/processed/india_daily_energy_5y.csv")
FIGURE_DIR = Path("results/figures")
TARGET = "energy_met_total_mu"


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")

    energy = df[TARGET]

    print("=" * 60)
    print("ENERGY FORECASTING - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print("\nDATASET OVERVIEW")
    print("Observations:", len(df))
    print("Date range:", df.index.min().date(), "to", df.index.max().date())
    print("Imputed observations:", int(df["was_imputed"].sum()))

    print("\nDESCRIPTIVE STATISTICS")
    print(energy.describe().round(2).to_string())

    # 1. Daily consumption trend and 30-day rolling average.
    plt.figure(figsize=(14, 6))
    plt.plot(energy.index, energy, linewidth=0.7, alpha=0.45,
             label="Daily energy met")
    plt.plot(energy.index, energy.rolling(30).mean(),
             linewidth=2, label="30-day rolling average")

    plt.title("India - Daily Electricity Consumption (Five Years)")
    plt.xlabel("Date")
    plt.ylabel("Energy Met (MU)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.gca().xaxis.set_major_locator(mdates.YearLocator())
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "daily_energy_trend.png", dpi=150)
    plt.close()

    # 2. Monthly average daily energy consumption.
    monthly = energy.resample("ME").agg(["mean", "sum", "count"])
    monthly.columns = [
        "average_daily_energy_mu",
        "monthly_energy_total_mu",
        "days_observed"
    ]
    monthly.to_csv("data/processed/monthly_energy_summary.csv")

    plt.figure(figsize=(14, 6))
    plt.plot(monthly.index, monthly["average_daily_energy_mu"],
             marker="o", markersize=2, linewidth=1.3)

    plt.title("India - Monthly Average Daily Electricity Consumption")
    plt.xlabel("Month")
    plt.ylabel("Average Daily Energy Met (MU)")
    plt.grid(alpha=0.25)
    plt.gca().xaxis.set_major_locator(mdates.YearLocator())
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "monthly_average_energy.png", dpi=150)
    plt.close()

    # 3. Monthly seasonality.
    month_names = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    ]

    seasonal = energy.groupby(energy.index.month).mean()
    seasonal.index = month_names

    plt.figure(figsize=(11, 5))
    plt.bar(seasonal.index, seasonal.values)

    plt.title("Average Electricity Consumption by Month")
    plt.xlabel("Month")
    plt.ylabel("Average Daily Energy Met (MU)")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "monthly_seasonality.png", dpi=150)
    plt.close()

    # 4. Weekly seasonality.
    weekday_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"
    ]

    weekday = energy.groupby(energy.index.day_name()).mean()
    weekday = weekday.reindex(weekday_order)

    plt.figure(figsize=(10, 5))
    plt.bar(weekday.index, weekday.values)

    plt.title("Average Electricity Consumption by Day of Week")
    plt.xlabel("Day")
    plt.ylabel("Average Daily Energy Met (MU)")
    plt.xticks(rotation=25)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "weekday_pattern.png", dpi=150)
    plt.close()

    print("\nMONTHLY SEASONALITY")
    print(seasonal.round(2).to_string())

    print("\nWEEKLY PATTERN")
    print(weekday.round(2).to_string())

    print("\nMONTHLY SUMMARY SAVED:")
    print("data/processed/monthly_energy_summary.csv")

    print("\nGENERATED CHARTS:")
    for path in sorted(FIGURE_DIR.glob("*.png")):
        print(path)

    print("\nEDA COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
