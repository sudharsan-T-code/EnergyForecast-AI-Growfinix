from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/india_power_demand.csv")
OUTPUT_PATH = Path("data/processed/india_daily_power_demand_5y.csv")

TARGET = "max_demand_met_total_mw"


def main():
    print("=" * 65)
    print("INDIA POWER DEMAND - DATA PREPROCESSING")
    print("=" * 65)

    df = pd.read_csv(RAW_PATH)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    if df["date"].isna().any():
        raise ValueError("Invalid dates found.")

    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates found.")

    df = df.sort_values("date")

    # Select the latest five years.
    latest_date = df["date"].max()
    start_boundary = latest_date - pd.DateOffset(years=5)

    recent = df.loc[
        (df["date"] > start_boundary) &
        (df["date"] <= latest_date),
        ["date", TARGET]
    ].copy()

    # Build a complete daily time series.
    series = recent.set_index("date")[TARGET].asfreq("D")

    imputed_dates = series.index[series.isna()].tolist()

    print("\nDATA BEFORE IMPUTATION")
    print("Available observations:", int(series.notna().sum()))
    print("Expected calendar days:", len(series))
    print("Values/dates requiring imputation:", len(imputed_dates))

    # Fill missing values using the same weekday
    # from the preceding and following weeks.
    for missing_date in imputed_dates:
        previous_week = missing_date - pd.Timedelta(days=7)
        following_week = missing_date + pd.Timedelta(days=7)

        previous_value = series.get(previous_week)
        following_value = series.get(following_week)

        if pd.notna(previous_value) and pd.notna(following_value):
            estimated_value = (
                previous_value + following_value
            ) / 2
        else:
            raise ValueError(
                f"Unable to impute {missing_date.date()} safely."
            )

        series.loc[missing_date] = estimated_value

    if series.isna().any():
        raise ValueError("Missing values remain.")

    if (series <= 0).any():
        raise ValueError("Non-positive demand values found.")

    # Create final dataset.
    processed = pd.DataFrame({
        "date": series.index,
        TARGET: series.values,
        "was_imputed": series.index.isin(imputed_dates)
    })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(OUTPUT_PATH, index=False)

    print("\nPREPROCESSING RESULTS")
    print("-" * 65)
    print("Date range:",
          processed["date"].min().date(),
          "to",
          processed["date"].max().date())
    print("Final observations:", len(processed))
    print("Imputed observations:", int(processed["was_imputed"].sum()))
    print("Remaining missing values:", processed[TARGET].isna().sum())
    print("Average demand:", round(processed[TARGET].mean(), 2), "MW")
    print("Minimum demand:", round(processed[TARGET].min(), 2), "MW")
    print("Maximum demand:", round(processed[TARGET].max(), 2), "MW")

    print("\nFirst 5 observations:")
    print(processed.head().to_string(index=False))

    print("\nLast 5 observations:")
    print(processed.tail().to_string(index=False))

    print("\nSaved:", OUTPUT_PATH)
    print("\nPOWER DEMAND PREPROCESSING COMPLETED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
