from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DATA_PATH = Path("data/processed/india_daily_power_demand_5y.csv")
FIGURE_DIR = Path("results/figures")
TARGET = "max_demand_met_total_mw"


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")

    demand = df[TARGET]

    print("=" * 60)
    print("INDIA POWER DEMAND - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print("\nDATASET OVERVIEW")
    print("Observations:", len(df))
    print("Date range:", df.index.min().date(), "to", df.index.max().date())
    print("Imputed observations:", int(df["was_imputed"].sum()))

    print("\nDEMAND STATISTICS (MW)")
    print(demand.describe().round(2).to_string())

    # 1. Daily power demand and 30-day rolling average.
    plt.figure(figsize=(14, 6))

    plt.plot(
        demand.index,
        demand,
        linewidth=0.7,
        alpha=0.45,
        label="Daily maximum demand"
    )

    plt.plot(
        demand.index,
        demand.rolling(30).mean(),
        linewidth=2,
        label="30-day rolling average"
    )

    plt.title("India - Daily Maximum Power Demand (Five Years)")
    plt.xlabel("Date")
    plt.ylabel("Maximum Demand (MW)")
    plt.legend()
    plt.grid(alpha=0.25)

    plt.gca().xaxis.set_major_locator(mdates.YearLocator())
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "daily_power_demand_trend.png", dpi=150)
    plt.close()

    # 2. Monthly average maximum demand.
    monthly = demand.resample("ME").agg(["mean", "min", "max", "count"])

    monthly.columns = [
        "average_demand_mw",
        "minimum_demand_mw",
        "maximum_demand_mw",
        "days_observed"
    ]

    monthly.to_csv("data/processed/monthly_power_demand_summary.csv")

    plt.figure(figsize=(14, 6))

    plt.plot(
        monthly.index,
        monthly["average_demand_mw"],
        marker="o",
        markersize=2,
        linewidth=1.3
    )

    plt.title("India - Monthly Average Maximum Power Demand")
    plt.xlabel("Month")
    plt.ylabel("Average Maximum Demand (MW)")
    plt.grid(alpha=0.25)

    plt.gca().xaxis.set_major_locator(mdates.YearLocator())
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "monthly_power_demand.png", dpi=150)
    plt.close()

    # 3. Seasonal power demand by calendar month.
    month_names = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    ]

    seasonal = demand.groupby(demand.index.month).mean()
    seasonal.index = month_names

    plt.figure(figsize=(11, 5))
    plt.bar(seasonal.index, seasonal.values)

    plt.title("Average Maximum Power Demand by Month")
    plt.xlabel("Month")
    plt.ylabel("Average Maximum Demand (MW)")
    plt.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "power_demand_seasonality.png", dpi=150)
    plt.close()

    # 4. Weekly power demand patterns.
    weekday_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"
    ]

    weekday = demand.groupby(demand.index.day_name()).mean()
    weekday = weekday.reindex(weekday_order)

    plt.figure(figsize=(10, 5))
    plt.bar(weekday.index, weekday.values)

    plt.title("Average Maximum Power Demand by Day of Week")
    plt.xlabel("Day")
    plt.ylabel("Average Maximum Demand (MW)")
    plt.xticks(rotation=25)
    plt.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "power_demand_weekday.png", dpi=150)
    plt.close()

    print("\nMONTHLY SEASONALITY (MW)")
    print(seasonal.round(2).to_string())

    print("\nWEEKLY PATTERN (MW)")
    print(weekday.round(2).to_string())

    print("\nGENERATED DEMAND CHARTS:")
    for name in [
        "daily_power_demand_trend.png",
        "monthly_power_demand.png",
        "power_demand_seasonality.png",
        "power_demand_weekday.png"
    ]:
        print(FIGURE_DIR / name)

    print("\nEDA COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
