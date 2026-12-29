from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/india_power_demand.csv")
OUTPUT_PATH = Path("data/processed/india_daily_energy_5y.csv")

TARGET = "energy_met_total_mu"


def main():
    print("=" * 60)
    print("ENERGY FORECASTING - DATA PREPROCESSING")
    print("=" * 60)

    df = pd.read_csv(RAW_PATH)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    if df["date"].isna().any():
        raise ValueError("Invalid dates found in the original dataset.")

    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates found. Resolve them before proceeding.")

    df = df.sort_values("date")

    # Select the latest five years of available observations.
    latest_date = df["date"].max()
    start_boundary = latest_date - pd.DateOffset(years=5)

    recent = df.loc[
        (df["date"] > start_boundary) &
        (df["date"] <= latest_date),
        ["date", TARGET]
    ].copy()

    recent[TARGET] = pd.to_numeric(
        recent[TARGET],
        errors="coerce"
    )

    # Create a complete daily calendar.
    series = recent.set_index("date")[TARGET].asfreq("D")

    # Record which dates need imputation.
    imputed_dates = series.index[series.isna()].tolist()

    print("\nOriginal observations:", len(recent))
    print("Expected calendar days:", len(series))
    print("Missing values/dates:", len(imputed_dates))

    # Impute using the same weekday from adjacent weeks.
    for missing_date in imputed_dates:
        previous_week = missing_date - pd.Timedelta(days=7)
        following_week = missing_date + pd.Timedelta(days=7)

        previous_value = series.get(previous_week)
        following_value = series.get(following_week)

        if pd.notna(previous_value) and pd.notna(following_value):
            series.loc[missing_date] = (
                previous_value + following_value
            ) / 2
        else:
            raise ValueError(
                f"Cannot safely impute {missing_date.date()}."
            )

    if series.isna().any():
        raise ValueError("Missing values remain after preprocessing.")

    if (series <= 0).any():
        raise ValueError("Non-positive electricity consumption found.")

    # Build the final clean dataset.
    processed = pd.DataFrame({
        "date": series.index,
        TARGET: series.values,
        "was_imputed": series.index.isin(imputed_dates)
    })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(OUTPUT_PATH, index=False)

    print("\nPREPROCESSING RESULTS")
    print("-" * 60)
    print("Date range:", processed["date"].min().date(),
          "to", processed["date"].max().date())
    print("Final observations:", len(processed))
    print("Imputed observations:", processed["was_imputed"].sum())
    print("Remaining missing values:", processed[TARGET].isna().sum())
    print("Average energy met:", round(processed[TARGET].mean(), 2), "MU")
    print("Minimum energy met:", round(processed[TARGET].min(), 2), "MU")
    print("Maximum energy met:", round(processed[TARGET].max(), 2), "MU")

    print("\nSaved cleaned dataset:", OUTPUT_PATH)
    print("\nFirst 5 rows:")
    print(processed.head().to_string(index=False))

    print("\nLast 5 rows:")
    print(processed.tail().to_string(index=False))

    print("\nDATA PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
