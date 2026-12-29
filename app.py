"""EnergyForecast AI | India Power Demand Forecasting.

Lightweight, read-only Streamlit dashboard built on pre-generated CSV and JSON
artifacts from the Growfinix Task 5 forecasting pipeline.

Design guarantees:
- Never modifies training scripts and never retrains models inside the app.
- Never invents metrics, forecasts, or placeholder chart series when files are missing.
- Keeps MW (power demand) strictly separated from MU (energy consumption / met).
- Formats MW values with thousand separators and handles missing/malformed files cleanly.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Project paths & static configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
TARGET_START = pd.Timestamp("2027-01-01")
TARGET_END = pd.Timestamp("2027-01-31")
BRIDGE_START = pd.Timestamp("2026-12-28")
BRIDGE_END = pd.Timestamp("2026-12-31")
EXPECTED_HOLDOUT_DAYS = 35

PAGE_TITLE = "EnergyForecast AI | India Power Demand Forecasting"
ATTRIBUTION_TEXT = (
    "NLDC / GRID-INDIA daily power system position data, "
    "compiled in the Grid-Sentinel dataset."
)

SECTIONS: tuple[str, ...] = (
    "Overview",
    "Power Demand Forecast",
    "Model Performance",
    "Historical Analysis",
)

SECTION_ICONS: dict[str, str] = {
    "Overview": ":material/dashboard:",
    "Power Demand Forecast": ":material/trending_up:",
    "Model Performance": ":material/analytics:",
    "Historical Analysis": ":material/history:",
}

# Electric blue & dark navy visualization palette
PALETTE = {
    "electric": "#38BDF8",       # Primary forecast / main series
    "blue": "#2563EB",           # Deep electric accent / rolling average
    "royal": "#60A5FA",          # Secondary blue highlight
    "ci_fill": "rgba(56, 189, 248, 0.16)",
    "ci_edge": "rgba(125, 211, 252, 0.55)",
    "bridge_fill": "rgba(251, 191, 36, 0.08)",
    "bridge_line": "#FBBF24",    # Bridge window / baseline dashed
    "actual": "#F1F5F9",         # Crisp light slate for observed actuals
    "emerald": "#34D399",        # Selected model / Energy MU (separate unit)
    "amber": "#FBBF24",          # Seasonal Naive / Imputed flag / warning
    "coral": "#F87171",          # Peak demand marker / errors
    "violet": "#A78BFA",         # Secondary comparison trace
    "muted": "#94A3B8",          # Axis labels & secondary text
    "grid": "#1E3350",           # Subtle horizontal gridlines
    "hover_bg": "#0B1626",       # Hover tooltip surface
    "hover_border": "#38BDF8",
    "surface": "#0E1C30",
    "selected_row": "rgba(52, 211, 153, 0.14)",
}

# Custom electric-blue sequential scale for month × year heatmap
BLUE_COLORSCALE: list[list[float | str]] = [
    [0.0, "#0B2545"],
    [0.25, "#0C3D7A"],
    [0.5, "#0284C7"],
    [0.75, "#38BDF8"],
    [1.0, "#BAE6FD"],
]

MONTH_ORDER = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]
DAY_ORDER = [
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
]

PLOTLY_CONFIG: dict[str, Any] = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}


@dataclass(frozen=True)
class FileSpec:
    """Metadata describing an expected data artifact."""

    key: st
    relative_path: st
    role: st
    unit: st


FILE_SPECS: dict[str, FileSpec] = {
    "power_demand": FileSpec(
        key="power_demand",
        relative_path="data/processed/india_daily_power_demand_5y.csv",
        role="5-year historical daily power demand",
        unit="MW",
    ),
    "monthly_demand": FileSpec(
        key="monthly_demand",
        relative_path="data/processed/monthly_power_demand_summary.csv",
        role="Monthly avg/min/max power demand summary",
        unit="MW",
    ),
    "energy_mu": FileSpec(
        key="energy_mu",
        relative_path="data/processed/india_daily_energy_5y.csv",
        role="5-year historical daily energy met (separate unit)",
        unit="MU",
    ),
    "monthly_energy": FileSpec(
        key="monthly_energy",
        relative_path="data/processed/monthly_energy_summary.csv",
        role="Monthly average & total energy met summary (separate unit)",
        unit="MU",
    ),
    "model_metrics": FileSpec(
        key="model_metrics",
        relative_path="results/model_metrics.csv",
        role="Validation metrics comparing Weekly Seasonal Naive & SARIMAX",
        unit="MW / %",
    ),
    "eval_predictions": FileSpec(
        key="eval_predictions",
        relative_path="results/model_evaluation_predictions.csv",
        role="35-day chronological holdout actual vs. predicted",
        unit="MW",
    ),
    "jan_forecast": FileSpec(
        key="jan_forecast",
        relative_path="results/january_2027_power_demand_forecast.csv",
        role="January 1–31, 2027 daily forecast with 95% CI",
        unit="MW",
    ),
    "forecast_summary": FileSpec(
        key="forecast_summary",
        relative_path="results/forecast_summary.json",
        role="Pipeline summary metrics & SARIMAX specification",
        unit="JSON",
    ),
    "forecast_path": FileSpec(
        key="forecast_path",
        relative_path="results/forecast_path_dec28_2026_to_jan31_2027.csv",
        role="Full forecast bridge path (Dec 28, 2026 – Jan 31, 2027)",
        unit="MW",
    ),
    "model_artifact": FileSpec(
        key="model_artifact",
        relative_path="models/sarimax_power_demand.pkl",
        role="Pre-trained SARIMAX model artifact (metadata only, not loaded)",
        unit="PKL",
    ),
}

# Pre-generated static figures from the pipeline (grouped strictly by unit).
MW_FIGURES: tuple[tuple[str, str, str], ...] = (
    (
        "january_2027_power_demand_forecast.png",
        "January 2027 power demand forecast (MW)",
        "Pipeline reference plot showing late-2026 historical demand, December 28 bridge, and January 2027 SARIMAX forecast with 95% confidence band",
    ),
    (
        "model_evaluation.png",
        "35-day holdout model evaluation (MW)",
        "Pipeline reference plot comparing actual demand against Weekly Seasonal Naive and SARIMAX across the 35-day holdout",
    ),
    (
        "daily_power_demand_trend.png",
        "5-year daily power demand trend (MW)",
        "Pipeline reference plot of five-year daily peak power demand in MW",
    ),
    (
        "monthly_power_demand.png",
        "Monthly average power demand (MW)",
        "Pipeline reference plot of monthly average India power demand in MW",
    ),
    (
        "power_demand_seasonality.png",
        "Monthly power demand seasonality (MW)",
        "Pipeline reference plot showing seasonal monthly variation in MW power demand",
    ),
    (
        "power_demand_weekday.png",
        "Weekday power demand pattern (MW)",
        "Pipeline reference plot comparing average MW power demand across days of the week",
    ),
)

MU_FIGURES: tuple[tuple[str, str, str], ...] = (
    (
        "daily_energy_trend.png",
        "5-year daily energy met trend (MU)",
        "Pipeline reference plot of daily energy met in Million Units (MU), separate from MW demand",
    ),
    (
        "monthly_average_energy.png",
        "Monthly average daily energy met (MU)",
        "Pipeline reference plot of monthly average daily energy met in Million Units (MU)",
    ),
    (
        "monthly_seasonality.png",
        "Monthly energy seasonality (MU)",
        "Pipeline reference plot showing monthly seasonality of energy met in Million Units (MU)",
    ),
    (
        "weekday_pattern.png",
        "Weekday energy pattern (MU)",
        "Pipeline reference plot comparing daily energy met in Million Units (MU) by weekday",
    ),
)

# ---------------------------------------------------------------------------
# Typed load containers
# ---------------------------------------------------------------------------


@dataclass
class LoadResult:
    """Unified wrapper for file reads with explicit status and error messages."""

    spec: FileSpec
    path: Path
    status: Literal["ok", "missing", "error"]
    data: Any = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class DataQualityStats:
    """Verified coverage and imputation statistics computed from a daily CSV."""

    row_count: int
    start_date: pd.Timestamp | None
    end_date: pd.Timestamp | None
    expected_calendar_days: int | None
    missing_calendar_days: int | None
    duplicate_dates: int
    null_value_rows: int
    invalid_date_rows: int
    imputed_count: int | None
    imputed_pct: float | None
    imputed_source: str | None
    column_name: st
    value_unit: st


@dataclass
class DemandDataset:
    """Parsed daily power demand dataset (strictly MW)."""

    df: pd.DataFrame
    date_col: st
    demand_col: st
    imputed_col: str | None
    raw_col: str | None
    quality: DataQualityStats


@dataclass
class EnergyDataset:
    """Parsed daily energy dataset (strictly MU — never treated as MW)."""

    df: pd.DataFrame
    date_col: st
    energy_col: st
    imputed_col: str | None
    quality: DataQualityStats


@dataclass
class MetricsDataset:
    """Parsed validation metrics table for model comparison."""

    df: pd.DataFrame
    selected_model: str | None
    selection_basis: st
    mape_note: str | None = None


@dataclass
class EvalDataset:
    """Parsed chronological holdout actual vs. predicted series (MW)."""

    df: pd.DataFrame
    model_cols: list[str]
    lower_col: str | None
    upper_col: str | None
    start_date: pd.Timestamp | None
    end_date: pd.Timestamp | None
    holdout_days: int


@dataclass
class ForecastDataset:
    """Parsed forecast dataframe (MW) with optional 95% confidence bounds."""

    df: pd.DataFrame
    date_col: st
    forecast_col: st
    lower_col: str | None
    upper_col: str | None
    source_label: st


@dataclass
class ModelArtifactInfo:
    """Read-only filesystem metadata for the saved model pickle (never loaded)."""

    path: Path
    size_mb: float
    modified_str: st


@dataclass
class MonthlyDemandDataset:
    """Parsed monthly power demand summary CSV (strictly MW)."""

    df: pd.DataFrame


@dataclass
class MonthlyEnergyDataset:
    """Parsed monthly energy summary CSV (strictly MU — never treated as MW)."""

    df: pd.DataFrame


# ---------------------------------------------------------------------------
# Formatting & parsing helpers
# ---------------------------------------------------------------------------


def _norm_key(name: str) -> str:
    """Normalize a column or JSON key to lowercase alphanumeric tokens."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _is_energy_mu_col(col_name: str) -> bool:
    """Return True when a column name clearly represents energy (MU/MWh/GWh), not MW."""
    tokens = set(_norm_key(col_name).split("_"))
    return bool(tokens & {"mu", "mwh", "gwh", "kwh", "energy", "generation"})


def _is_mw_token(col_name: str) -> bool:
    """Return True when a column name carries an explicit MW unit token."""
    tokens = set(_norm_key(col_name).split("_"))
    return "mw" in tokens


def _to_numeric(series: pd.Series) -> pd.Series:
    """Coerce a series to float safely, stripping thousand-separator commas."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype("string")
        .str.replace(",", "", regex=False)
        .str.replace("MW", "", case=False, regex=False)
        .str.replace("MU", "", case=False, regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _to_datetime(series: pd.Series) -> pd.Series:
    """Parse dates reliably, trying standard/ISO format first with day-first fallback."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    non_null = series.notna().sum()
    if non_null > 0 and parsed.notna().sum() < non_null * 0.5:
        alt = pd.to_datetime(series, errors="coerce", dayfirst=True)
        if alt.notna().sum() > parsed.notna().sum():
            return alt
    return parsed


def _parse_bool_flag(series: pd.Series) -> pd.Series:
    """Convert common boolean/int/string imputation flags to nullable boolean Series."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0).ne(0)
    truthy = {"true", "1", "yes", "y", "imputed", "filled", "interpolated", "missing"}
    return series.astype("string").str.strip().str.lower().isin(truthy).fillna(False)


def _find_col(
    columns: list[str],
    candidates: tuple[str, ...],
    *,
    contains_groups: tuple[tuple[str, ...], ...] = (),
    exclude_energy_mu: bool = False,
    exclude_cols: set[str] | None = None,
) -> str | None:
    """Pick the best matching column using exact normalized names, then token rules."""
    excluded = exclude_cols or set()
    usable = [
        c for c in columns
        if c not in excluded and (not exclude_energy_mu or not _is_energy_mu_col(c))
    ]
    norm_map = {_norm_key(c): c for c in usable}

    for cand in candidates:
        nc = _norm_key(cand)
        if nc in norm_map:
            return norm_map[nc]

    for required_tokens in contains_groups:
        req = set(required_tokens)
        for col in usable:
            tokens = set(_norm_key(col).split("_"))
            if req.issubset(tokens):
                return col

    return None


def _is_real_number(value: Any) -> bool:
    """Return True for finite int/float values while excluding booleans."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _lookup_json(
    obj: Any,
    candidate_keys: tuple[str, ...],
    *,
    numeric_only: bool = False,
    str_only: bool = False,
    allow_paths_containing: tuple[str, ...] = (),
    exclude_paths_containing: tuple[str, ...] = (),
) -> tuple[Any, str | None]:
    """Recursively locate a key in a flat or nested JSON summary object."""
    if not isinstance(obj, dict):
        return None, None

    flattened: list[tuple[str, str, Any]] = []

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                path = f"{prefix}.{k}" if prefix else str(k)
                flattened.append((_norm_key(path), _norm_key(k), v))
                if isinstance(v, dict):
                    _walk(v, path)

    _walk(obj, "")

    def _matches_type(val: Any) -> bool:
        if val is None or isinstance(val, (dict, list)):
            return False
        if numeric_only:
            return _is_real_number(val)
        if str_only:
            return isinstance(val, str) and bool(val.strip())
        return True

    for cand in candidate_keys:
        nc = _norm_key(cand)
        for full_path, leaf_key, val in flattened:
            if not _matches_type(val):
                continue
            if exclude_paths_containing and any(
                ex in full_path for ex in exclude_paths_containing
            ):
                continue
            if allow_paths_containing and not any(
                al in full_path for al in allow_paths_containing
            ):
                continue
            if full_path == nc or leaf_key == nc:
                return val, full_path

    return None, None


def fmt_mw(value: float | int | None, decimals: int = 0) -> str:
    """Format a power demand value in MW with thousand-separator commas."""
    if value is None or pd.isna(value) or not math.isfinite(float(value)):
        return "—"
    if decimals == 0:
        return f"{float(value):,.0f} MW"
    return f"{float(value):,.{decimals}f} MW"


def fmt_mu(value: float | int | None, decimals: int = 1) -> str:
    """Format an energy value strictly in MU (Million Units), never MW."""
    if value is None or pd.isna(value) or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):,.{decimals}f} MU"


def fmt_pct(value: float | int | None, decimals: int = 2) -> str:
    """Format a percentage value."""
    if value is None or pd.isna(value) or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):.{decimals}f}%"


def fmt_date(ts: pd.Timestamp | str | None) -> str:
    """Format a date cleanly for KPIs, captions, and charts."""
    if ts is None or pd.isna(ts):
        return "—"
    try:
        parsed = pd.Timestamp(ts)
    except (TypeError, ValueError):
        return str(ts)
    if pd.isna(parsed):
        return "—"
    return parsed.strftime("%b %d, %Y")


def _file_signature(path: Path) -> int:
    """Return mtime_ns so cached loaders auto-refresh when a file is replaced."""
    return path.stat().st_mtime_ns


def _compute_daily_quality(
    raw_df: pd.DataFrame,
    dates: pd.Series,
    values: pd.Series,
    *,
    col_name: str,
    unit: str,
    imputed_mask: pd.Series | None,
    imputed_source: str | None,
) -> DataQualityStats:
    """Compute verifiable calendar coverage, missingness, and imputation stats."""
    valid_dates = dates.dropna()
    invalid_date_rows = int(dates.isna().sum())
    duplicate_dates = int(valid_dates.duplicated().sum()) if len(valid_dates) else 0
    null_value_rows = int(values.isna().sum())

    if len(valid_dates):
        start_date = valid_dates.min().normalize()
        end_date = valid_dates.max().normalize()
        expected = int((end_date - start_date).days + 1)
        unique_days = int(valid_dates.dt.normalize().nunique())
        missing_cal = max(expected - unique_days, 0)
    else:
        start_date = None
        end_date = None
        expected = None
        missing_cal = None

    imputed_count: int | None = None
    imputed_pct: float | None = None
    if imputed_mask is not None and len(raw_df) > 0:
        imputed_count = int(imputed_mask.sum())
        imputed_pct = (imputed_count / len(raw_df)) * 100.0

    return DataQualityStats(
        row_count=int(len(raw_df)),
        start_date=start_date,
        end_date=end_date,
        expected_calendar_days=expected,
        missing_calendar_days=missing_cal,
        duplicate_dates=duplicate_dates,
        null_value_rows=null_value_rows,
        invalid_date_rows=invalid_date_rows,
        imputed_count=imputed_count,
        imputed_pct=imputed_pct,
        imputed_source=imputed_source,
        column_name=col_name,
        value_unit=unit,
    )


def _detect_imputation_flag(
    df: pd.DataFrame,
    raw_value_col: str | None,
    filled_values: pd.Series,
) -> tuple[pd.Series | None, str | None, str | None]:
    """Identify an explicit imputation column or infer from a raw-value column."""
    cols = list(df.columns)
    imputed_col = _find_col(
        cols,
        (
            "is_imputed",
            "imputed",
            "was_imputed",
            "imputation_flag",
            "imputed_flag",
            "is_interpolated",
            "interpolated",
            "is_filled",
            "is_missing_filled",
            "filled_flag",
        ),
        contains_groups=(("imputed",), ("interpolated",), ("imputation",)),
    )
    if imputed_col is not None:
        return (
            _parse_bool_flag(df[imputed_col]),
            imputed_col,
            f"Flag column `{imputed_col}`",
        )

    status_col = _find_col(
        cols,
        ("data_quality", "quality_flag", "quality_status", "fill_method", "source_type"),
    )
    if status_col is not None:
        mask = (
            df[status_col]
            .astype("string")
            .str.lower()
            .str.contains(r"imput|interpolat|fill|estimat|missing", regex=True, na=False)
        )
        if mask.any():
            return mask.fillna(False), status_col, f"Derived from `{status_col}`"

    if raw_value_col is not None:
        raw_vals = _to_numeric(df[raw_value_col])
        mask = raw_vals.isna() & filled_values.notna()
        return mask, None, f"Raw column `{raw_value_col}` null where final value present"

    return None, None, None


# ---------------------------------------------------------------------------
# Cached data loaders (read-only; auto-refresh on file mtime change)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _load_power_demand_cached(path_str: str, mtime_ns: int) -> DemandDataset:
    del mtime_ns  # Used strictly as a cache-busting signature.
    raw = pd.read_csv(path_str, encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]
    cols = list(raw.columns)

    date_col = _find_col(
        cols,
        ("date", "ds", "timestamp", "datetime", "day", "report_date"),
        contains_groups=(("date",),),
    )
    if date_col is None:
        raise ValueError(
            f"Could not detect a date column. Found columns: {', '.join(cols)}"
        )

    # Strictly exclude energy/MU columns so MU is never shown as MW.
    demand_col = _find_col(
        cols,
        (
            "power_demand_mw",
            "max_demand_mw",
            "peak_demand_mw",
            "demand_mw",
            "all_india_max_demand_mw",
            "maximum_demand_mw",
            "demand_met_mw",
            "all_india_demand_met_mw",
            "peak_demand",
            "max_demand",
            "power_demand",
            "demand",
            "y",
            "value",
        ),
        contains_groups=(("demand", "mw"), ("peak", "mw"), ("demand",), ("mw",)),
        exclude_energy_mu=True,
        exclude_cols={date_col},
    )
    if demand_col is None:
        raise ValueError(
            "Could not detect a power demand (MW) column (energy/MU columns are "
            f"excluded by design). Found columns: {', '.join(cols)}"
        )

    raw_col = _find_col(
        cols,
        (
            "raw_demand_mw",
            "original_demand_mw",
            "raw_power_demand_mw",
            "demand_mw_raw",
            "raw_max_demand_mw",
            "raw_value",
        ),
        exclude_energy_mu=True,
        exclude_cols={date_col, demand_col},
    )

    dates = _to_datetime(raw[date_col])
    values = _to_numeric(raw[demand_col])
    imputed_mask, imputed_col, imputed_source = _detect_imputation_flag(
        raw, raw_col, values
    )

    quality = _compute_daily_quality(
        raw,
        dates,
        values,
        col_name=demand_col,
        unit="MW",
        imputed_mask=imputed_mask,
        imputed_source=imputed_source,
    )

    clean = pd.DataFrame(
        {
            "date": dates,
            "demand_mw": values,
            "is_imputed": (
                imputed_mask.values if imputed_mask is not None else False
            ),
        }
    )
    if imputed_mask is None:
        clean["has_imputation_flag"] = False
    else:
        clean["has_imputation_flag"] = True
    clean = clean.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    if clean["demand_mw"].notna().sum() == 0:
        raise ValueError(
            f"Detected demand column `{demand_col}` contains no valid numeric values."
        )

    return DemandDataset(
        df=clean,
        date_col=date_col,
        demand_col=demand_col,
        imputed_col=imputed_col,
        raw_col=raw_col,
        quality=quality,
    )


@st.cache_data(show_spinner=False)
def _load_energy_mu_cached(path_str: str, mtime_ns: int) -> EnergyDataset:
    del mtime_ns
    raw = pd.read_csv(path_str, encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]
    cols = list(raw.columns)

    date_col = _find_col(
        cols,
        ("date", "ds", "timestamp", "datetime", "day", "report_date"),
        contains_groups=(("date",),),
    )
    if date_col is None:
        raise ValueError(
            f"Could not detect a date column in energy CSV. Columns: {', '.join(cols)}"
        )

    energy_col = _find_col(
        cols,
        (
            "energy_met_mu",
            "energy_mu",
            "daily_energy_mu",
            "energy_consumption_mu",
            "all_india_energy_met_mu",
            "total_energy_mu",
            "energy_met",
            "energy_consumption",
            "energy",
            "mu",
            "y",
            "value",
        ),
        contains_groups=(("energy", "mu"), ("energy",), ("mu",)),
        exclude_cols={date_col},
    )
    if energy_col is None:
        raise ValueError(
            "Could not detect an energy (MU) column in energy CSV. "
            f"Columns: {', '.join(cols)}"
        )

    raw_col = _find_col(
        cols,
        ("raw_energy_mu", "original_energy_mu", "energy_mu_raw", "raw_value"),
        exclude_cols={date_col, energy_col},
    )

    dates = _to_datetime(raw[date_col])
    values = _to_numeric(raw[energy_col])
    imputed_mask, imputed_col, imputed_source = _detect_imputation_flag(
        raw, raw_col, values
    )

    quality = _compute_daily_quality(
        raw,
        dates,
        values,
        col_name=energy_col,
        unit="MU",
        imputed_mask=imputed_mask,
        imputed_source=imputed_source,
    )

    clean = pd.DataFrame(
        {
            "date": dates,
            "energy_mu": values,
            "is_imputed": (
                imputed_mask.values if imputed_mask is not None else False
            ),
        }
    )
    clean = clean.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    return EnergyDataset(
        df=clean,
        date_col=date_col,
        energy_col=energy_col,
        imputed_col=imputed_col,
        quality=quality,
    )


@st.cache_data(show_spinner=False)
def _load_forecast_summary_cached(path_str: str, mtime_ns: int) -> dict[str, Any]:
    del mtime_ns
    with open(path_str, encoding="utf-8-sig") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object at the top level of forecast_summary.json.")
    return payload


@st.cache_data(show_spinner=False)
def _load_model_metrics_cached(
    path_str: str,
    mtime_ns: int,
    summary_selected_model: str | None,
    summary_mape_val: float | None,
) -> MetricsDataset:
    del mtime_ns
    raw = pd.read_csv(path_str, encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]
    cols = list(raw.columns)

    model_col = _find_col(
        cols,
        ("model", "model_name", "name", "algorithm", "estimator", "method"),
        contains_groups=(("model",),),
    )
    mae_col = _find_col(
        cols,
        ("mae", "mae_mw", "test_mae", "val_mae", "validation_mae", "holdout_mae"),
        contains_groups=(("mae",),),
    )
    rmse_col = _find_col(
        cols,
        ("rmse", "rmse_mw", "test_rmse", "val_rmse", "validation_rmse", "holdout_rmse"),
        contains_groups=(("rmse",),),
    )
    mape_col = _find_col(
        cols,
        (
            "mape",
            "mape_pct",
            "mape_percent",
            "test_mape",
            "val_mape",
            "validation_mape",
            "holdout_mape",
        ),
        contains_groups=(("mape",),),
    )
    selected_col = _find_col(
        cols,
        ("selected", "is_selected", "best", "is_best", "winner", "status"),
    )

    if model_col is None:
        raise ValueError(
            f"Could not detect a model name column in model_metrics.csv. Columns: {', '.join(cols)}"
        )
    if mae_col is None and rmse_col is None and mape_col is None:
        raise ValueError(
            f"Could not detect MAE, RMSE, or MAPE columns in model_metrics.csv. Columns: {', '.join(cols)}"
        )

    out = pd.DataFrame({"model": raw[model_col].astype(str).str.strip()})
    out["mae_mw"] = _to_numeric(raw[mae_col]) if mae_col else float("nan")
    out["rmse_mw"] = _to_numeric(raw[rmse_col]) if rmse_col else float("nan")

    mape_note: str | None = None
    if mape_col:
        mape_vals = _to_numeric(raw[mape_col])
        norm_mape_col = _norm_key(mape_col)
        # Convert to percentage points only when the header explicitly signals a fraction
        # OR when forecast_summary.json confirms a 100x scale match.
        if any(tok in norm_mape_col for tok in ("fraction", "decimal", "ratio")):
            mape_vals = mape_vals * 100.0
            mape_note = f"Converted `{mape_col}` from decimal fraction to percentage."
        elif summary_mape_val is not None and mape_vals.notna().any():
            valid_vals = mape_vals.dropna()
            direct_match = any(abs(v - summary_mape_val) <= 0.05 for v in valid_vals)
            scaled_match = any(abs(v * 100.0 - summary_mape_val) <= 0.05 for v in valid_vals)
            if not direct_match and scaled_match:
                mape_vals = mape_vals * 100.0
                mape_note = (
                    f"Scaled `{mape_col}` to percentage points to match `forecast_summary.json`."
                )
        out["mape_pct"] = mape_vals
    else:
        out["mape_pct"] = float("nan")

    # Determine selected model transparently without inventing rankings.
    selected_model: str | None = None
    selection_basis = "Not specified in file"

    if selected_col is not None:
        col_str = raw[selected_col].astype("string").str.strip().str.lower()
        explicit = col_str.isin({"true", "1", "yes", "y", "selected", "best", "winner", "champion"})
        if explicit.any():
            selected_model = str(out.loc[explicit.idxmax(), "model"])
            selection_basis = f"Marked in `{selected_col}` column"

    if selected_model is None and summary_selected_model:
        target_norm = _norm_key(summary_selected_model)
        matches = out[out["model"].map(_norm_key) == target_norm]
        if not matches.empty:
            selected_model = str(matches.iloc[0]["model"])
            selection_basis = "Reported by `forecast_summary.json`"
        else:
            partial = out[out["model"].map(lambda m: target_norm in _norm_key(m))]
            if not partial.empty:
                selected_model = str(partial.iloc[0]["model"])
                selection_basis = "Matched via `forecast_summary.json`"

    if selected_model is None and out["mape_pct"].notna().any():
        ranked = out.dropna(subset=["mape_pct"]).sort_values(
            by=[c for c in ("mape_pct", "mae_mw", "rmse_mw") if out[c].notna().any()],
            ascending=True,
        )
        selected_model = str(ranked.iloc[0]["model"])
        selection_basis = "Lowest validation MAPE in `model_metrics.csv`"

    out["selected"] = (
        out["model"].eq(selected_model) if selected_model is not None else False
    )

    return MetricsDataset(
        df=out.reset_index(drop=True),
        selected_model=selected_model,
        selection_basis=selection_basis,
        mape_note=mape_note,
    )


@st.cache_data(show_spinner=False)
def _load_eval_predictions_cached(path_str: str, mtime_ns: int) -> EvalDataset:
    del mtime_ns
    raw = pd.read_csv(path_str, encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]
    cols = list(raw.columns)

    date_col = _find_col(
        cols,
        ("date", "ds", "timestamp", "datetime", "day"),
        contains_groups=(("date",),),
    )
    if date_col is None:
        raise ValueError(
            "Could not detect a date column in model_evaluation_predictions.csv. "
            f"Columns: {', '.join(cols)}"
        )

    long_model_col = _find_col(cols, ("model", "model_name", "estimator", "algorithm"))
    long_pred_col = _find_col(
        cols,
        ("predicted", "predicted_mw", "prediction", "pred", "yhat", "forecast", "forecast_mw"),
        exclude_energy_mu=True,
        exclude_cols={date_col},
    )
    actual_col = _find_col(
        cols,
        (
            "actual",
            "actual_mw",
            "actual_demand_mw",
            "y_true",
            "y_test",
            "observed",
            "observed_mw",
            "demand_mw",
            "power_demand_mw",
            "true",
        ),
        contains_groups=(("actual",), ("observed",), ("true",)),
        exclude_energy_mu=True,
        exclude_cols={date_col},
    )
    lower_col = _find_col(
        cols,
        ("lower_95", "lower_95_mw", "ci_lower", "ci_95_lower", "lower_ci", "yhat_lower", "lower", "sarimax_lower"),
        contains_groups=(("lower",),),
        exclude_energy_mu=True,
        exclude_cols={date_col},
    )
    upper_col = _find_col(
        cols,
        ("upper_95", "upper_95_mw", "ci_upper", "ci_95_upper", "upper_ci", "yhat_upper", "upper", "sarimax_upper"),
        contains_groups=(("upper",),),
        exclude_energy_mu=True,
        exclude_cols={date_col},
    )

    dates = _to_datetime(raw[date_col])

    # Long format: one row per (date, model)
    if long_model_col is not None and long_pred_col is not None:
        tmp = pd.DataFrame(
            {
                "date": dates,
                "model": raw[long_model_col].astype(str).str.strip(),
                "predicted": _to_numeric(raw[long_pred_col]),
            }
        )
        if actual_col is not None:
            tmp["actual_mw"] = _to_numeric(raw[actual_col])
        pivoted = (
            tmp.dropna(subset=["date"])
            .pivot_table(index="date", columns="model", values="predicted", aggfunc="mean")
            .sort_index()
        )
        model_cols = list(pivoted.columns)
        wide = pivoted.reset_index()
        if actual_col is not None:
            actual_series = (
                tmp.dropna(subset=["date"])
                .groupby("date", as_index=False)["actual_mw"]
                .mean()
            )
            wide = wide.merge(actual_series, on="date", how="left")
        out_lower, out_upper = None, None
        if lower_col is not None and upper_col is not None:
            bounds = (
                pd.DataFrame(
                    {
                        "date": dates,
                        "lower_95": _to_numeric(raw[lower_col]),
                        "upper_95": _to_numeric(raw[upper_col]),
                    }
                )
                .dropna(subset=["date"])
                .groupby("date", as_index=False)
                .mean()
            )
            wide = wide.merge(bounds, on="date", how="left")
            out_lower, out_upper = "lower_95", "upper_95"
    else:
        # Wide format: one row per date with model predictions in separate columns
        skip = {date_col}
        if actual_col:
            skip.add(actual_col)
        if lower_col:
            skip.add(lower_col)
        if upper_col:
            skip.add(upper_col)

        candidate_model_cols = []
        for col in cols:
            if col in skip or _is_energy_mu_col(col):
                continue
            nk = _norm_key(col)
            # Exclude residual/error/percentage helper columns from prediction traces
            if any(bad in nk.split("_") for bad in ("error", "err", "residual", "residuals", "ape", "pct", "percent", "abs", "diff", "flag", "imputed", "step", "horizon", "day", "weekday")):
                continue
            if _to_numeric(raw[col]).notna().sum() > 0:
                candidate_model_cols.append(col)

        if not candidate_model_cols:
            raise ValueError(
                "Could not detect model prediction columns in "
                f"model_evaluation_predictions.csv. Columns: {', '.join(cols)}"
            )

        wide = pd.DataFrame({"date": dates})
        if actual_col is not None:
            wide["actual_mw"] = _to_numeric(raw[actual_col])
        model_cols = []
        for col in candidate_model_cols:
            nice_name = _prettify_model_col(col)
            wide[nice_name] = _to_numeric(raw[col])
            model_cols.append(nice_name)
        out_lower, out_upper = None, None
        if lower_col is not None:
            wide["lower_95"] = _to_numeric(raw[lower_col])
            out_lower = "lower_95"
        if upper_col is not None:
            wide["upper_95"] = _to_numeric(raw[upper_col])
            out_upper = "upper_95"
        wide = wide.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    valid_dates = wide["date"].dropna()
    start_date = valid_dates.min().normalize() if len(valid_dates) else None
    end_date = valid_dates.max().normalize() if len(valid_dates) else None
    holdout_days = int(valid_dates.dt.normalize().nunique()) if len(valid_dates) else 0

    return EvalDataset(
        df=wide,
        model_cols=model_cols,
        lower_col=out_lower,
        upper_col=out_upper,
        start_date=start_date,
        end_date=end_date,
        holdout_days=holdout_days,
    )


def _prettify_model_col(col: str) -> str:
    """Turn common prediction column names into clean human-readable model labels."""
    nk = _norm_key(col)
    if "sarimax" in nk:
        return "SARIMAX"
    if "sarima" in nk:
        return "SARIMA"
    if "seasonal" in nk and "naive" in nk:
        return "Seasonal Naive"
    if "naive" in nk:
        return "Seasonal Naive"
    if "arima" in nk:
        return "ARIMA"
    cleaned = re.sub(r"[_\-]+", " ", col).strip()
    cleaned = re.sub(r"\b(pred|predicted|prediction|forecast|yhat|mw)\b", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned.title() if cleaned else col


@st.cache_data(show_spinner=False)
def _load_forecast_csv_cached(
    path_str: str,
    mtime_ns: int,
    source_label: str,
) -> ForecastDataset:
    del mtime_ns
    raw = pd.read_csv(path_str, encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]
    cols = list(raw.columns)

    date_col = _find_col(
        cols,
        ("date", "ds", "forecast_date", "timestamp", "datetime", "day"),
        contains_groups=(("date",),),
    )
    if date_col is None:
        raise ValueError(
            f"Could not detect a date column in {source_label}. Columns: {', '.join(cols)}"
        )

    forecast_col = _find_col(
        cols,
        (
            "forecast_mw",
            "predicted_mw",
            "point_forecast_mw",
            "demand_forecast_mw",
            "power_demand_forecast_mw",
            "forecast_demand_mw",
            "sarimax_forecast_mw",
            "sarimax_forecast",
            "forecast",
            "predicted",
            "prediction",
            "point_forecast",
            "yhat",
            "mean",
            "value",
        ),
        contains_groups=(("forecast", "mw"), ("pred", "mw"), ("forecast",), ("yhat",), ("mean",)),
        exclude_energy_mu=True,
        exclude_cols={date_col},
    )
    if forecast_col is None:
        raise ValueError(
            f"Could not detect a forecast (MW) column in {source_label}. "
            f"Columns: {', '.join(cols)}"
        )

    lower_col = _find_col(
        cols,
        (
            "lower_95",
            "lower_95_mw",
            "ci_95_lower",
            "ci_95_lower_mw",
            "ci_lower",
            "ci_lower_mw",
            "lower_ci",
            "lower_ci_95",
            "lower_bound",
            "lower_bound_mw",
            "mean_ci_lower",
            "yhat_lower",
            "p025",
            "q025",
            "lower",
        ),
        contains_groups=(("lower", "95"), ("lower", "ci"), ("lower",)),
        exclude_energy_mu=True,
        exclude_cols={date_col, forecast_col},
    )
    upper_col = _find_col(
        cols,
        (
            "upper_95",
            "upper_95_mw",
            "ci_95_upper",
            "ci_95_upper_mw",
            "ci_upper",
            "ci_upper_mw",
            "upper_ci",
            "upper_ci_95",
            "upper_bound",
            "upper_bound_mw",
            "mean_ci_upper",
            "yhat_upper",
            "p975",
            "q975",
            "upper",
        ),
        contains_groups=(("upper", "95"), ("upper", "ci"), ("upper",)),
        exclude_energy_mu=True,
        exclude_cols={date_col, forecast_col},
    )

    clean = pd.DataFrame(
        {
            "date": _to_datetime(raw[date_col]),
            "forecast_mw": _to_numeric(raw[forecast_col]),
        }
    )
    if lower_col is not None:
        clean["lower_95_mw"] = _to_numeric(raw[lower_col])
    if upper_col is not None:
        clean["upper_95_mw"] = _to_numeric(raw[upper_col])

    # Keep any explicit segment/period tag if provided by the pipeline.
    seg_col = _find_col(cols, ("segment", "period", "window", "stage", "phase", "type"))
    if seg_col is not None:
        clean["segment"] = raw[seg_col].astype(str).str.strip()

    clean = clean.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if clean["forecast_mw"].notna().sum() == 0:
        raise ValueError(
            f"Detected forecast column `{forecast_col}` in {source_label} contains no numeric values."
        )

    if "lower_95_mw" in clean.columns and "upper_95_mw" in clean.columns:
        clean["ci_width_mw"] = clean["upper_95_mw"] - clean["lower_95_mw"]

    return ForecastDataset(
        df=clean,
        date_col=date_col,
        forecast_col=forecast_col,
        lower_col=lower_col,
        upper_col=upper_col,
        source_label=source_label,
    )


@st.cache_data(show_spinner=False)
def _load_monthly_demand_cached(path_str: str, mtime_ns: int) -> MonthlyDemandDataset:
    del mtime_ns
    raw = pd.read_csv(path_str, encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]
    cols = list(raw.columns)

    date_col = _find_col(cols, ("date", "month", "month_end"), contains_groups=(("date",),))
    avg_col = _find_col(
        cols,
        ("average_demand_mw", "avg_demand_mw", "mean_demand_mw"),
        contains_groups=(("average", "demand"), ("avg", "mw")),
        exclude_energy_mu=True,
    )
    if date_col is None or avg_col is None:
        raise ValueError(
            f"Unexpected columns in monthly_power_demand_summary.csv: {', '.join(cols)}"
        )

    min_col = _find_col(cols, ("minimum_demand_mw", "min_demand_mw"), exclude_energy_mu=True)
    max_col = _find_col(cols, ("maximum_demand_mw", "max_demand_mw"), exclude_energy_mu=True)
    days_col = _find_col(cols, ("days_observed", "n_days", "count", "days"))

    out = pd.DataFrame(
        {
            "date": _to_datetime(raw[date_col]),
            "average_demand_mw": _to_numeric(raw[avg_col]),
            "minimum_demand_mw": _to_numeric(raw[min_col]) if min_col else float("nan"),
            "maximum_demand_mw": _to_numeric(raw[max_col]) if max_col else float("nan"),
            "days_observed": _to_numeric(raw[days_col]) if days_col else float("nan"),
        }
    )
    out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return MonthlyDemandDataset(df=out)


@st.cache_data(show_spinner=False)
def _load_monthly_energy_cached(path_str: str, mtime_ns: int) -> MonthlyEnergyDataset:
    del mtime_ns
    raw = pd.read_csv(path_str, encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]
    cols = list(raw.columns)

    date_col = _find_col(cols, ("date", "month", "month_end"), contains_groups=(("date",),))
    avg_col = _find_col(
        cols,
        ("average_daily_energy_mu", "avg_daily_energy_mu", "average_energy_mu"),
        contains_groups=(("energy", "mu"), ("avg", "mu")),
    )
    tot_col = _find_col(
        cols,
        ("monthly_energy_total_mu", "total_energy_mu", "energy_total_mu"),
        contains_groups=(("total", "mu"),),
    )
    days_col = _find_col(cols, ("days_observed", "n_days", "count", "days"))
    if date_col is None or (avg_col is None and tot_col is None):
        raise ValueError(
            f"Unexpected columns in monthly_energy_summary.csv: {', '.join(cols)}"
        )

    out = pd.DataFrame(
        {
            "date": _to_datetime(raw[date_col]),
            "average_daily_energy_mu": _to_numeric(raw[avg_col]) if avg_col else float("nan"),
            "monthly_energy_total_mu": _to_numeric(raw[tot_col]) if tot_col else float("nan"),
            "days_observed": _to_numeric(raw[days_col]) if days_col else float("nan"),
        }
    )
    out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return MonthlyEnergyDataset(df=out)


def load_all_artifacts() -> dict[str, LoadResult]:
    """Load every declared artifact gracefully without crashing on missing files."""
    results: dict[str, LoadResult] = {}

    # 1. Load summary JSON first so model selection & MAPE scaling can cross-check it.
    summary_spec = FILE_SPECS["forecast_summary"]
    summary_path = PROJECT_ROOT / summary_spec.relative_path
    if not summary_path.is_file():
        results["forecast_summary"] = LoadResult(summary_spec, summary_path, "missing")
    else:
        try:
            payload = _load_forecast_summary_cached(
                str(summary_path), _file_signature(summary_path)
            )
            results["forecast_summary"] = LoadResult(
                summary_spec, summary_path, "ok", data=payload
            )
        except Exception as exc:
            results["forecast_summary"] = LoadResult(
                summary_spec, summary_path, "error", error=f"{type(exc).__name__}: {exc}"
            )

    summary_json = (
        results["forecast_summary"].data
        if results["forecast_summary"].status == "ok"
        else None
    )
    summary_selected, _ = _lookup_json(
        summary_json,
        ("selected_model", "best_model", "champion_model", "winning_model", "model_name", "model"),
        str_only=True,
    )
    summary_mape, _ = _lookup_json(
        summary_json,
        ("validation_mape", "selected_model_mape", "best_model_mape", "mape_pct", "mape"),
        numeric_only=True,
    )

    loader_map: dict[str, Any] = {
        "power_demand": lambda p, m: _load_power_demand_cached(p, m),
        "monthly_demand": lambda p, m: _load_monthly_demand_cached(p, m),
        "energy_mu": lambda p, m: _load_energy_mu_cached(p, m),
        "monthly_energy": lambda p, m: _load_monthly_energy_cached(p, m),
        "model_metrics": lambda p, m: _load_model_metrics_cached(
            p, m, summary_selected, float(summary_mape) if summary_mape is not None else None
        ),
        "eval_predictions": lambda p, m: _load_eval_predictions_cached(p, m),
        "jan_forecast": lambda p, m: _load_forecast_csv_cached(
            p, m, FILE_SPECS["jan_forecast"].relative_path
        ),
        "forecast_path": lambda p, m: _load_forecast_csv_cached(
            p, m, FILE_SPECS["forecast_path"].relative_path
        ),
    }

    for key, fn in loader_map.items():
        spec = FILE_SPECS[key]
        path = PROJECT_ROOT / spec.relative_path
        if not path.is_file():
            results[key] = LoadResult(spec, path, "missing")
            continue
        try:
            loaded = fn(str(path), _file_signature(path))
            results[key] = LoadResult(spec, path, "ok", data=loaded)
        except Exception as exc:
            results[key] = LoadResult(
                spec, path, "error", error=f"{type(exc).__name__}: {exc}"
            )

    # Read-only metadata check for trained model pickle (NEVER unpickled or retrained).
    model_spec = FILE_SPECS["model_artifact"]
    model_path = PROJECT_ROOT / model_spec.relative_path
    if model_path.is_file():
        stat = model_path.stat()
        modified_ts = pd.Timestamp(stat.st_mtime, unit="s").strftime("%b %d, %Y %H:%M")
        results["model_artifact"] = LoadResult(
            model_spec,
            model_path,
            "ok",
            data=ModelArtifactInfo(
                path=model_path,
                size_mb=stat.st_size / (1024 * 1024),
                modified_str=modified_ts,
            ),
        )
    else:
        results["model_artifact"] = LoadResult(model_spec, model_path, "missing")

    return results


# ---------------------------------------------------------------------------
# Derived summary helpers (strictly from real loaded artifacts)
# ---------------------------------------------------------------------------


def get_jan_2027_dataframe(
    artifacts: dict[str, LoadResult],
) -> tuple[pd.DataFrame | None, ForecastDataset | None, str | None]:
    """Return January 1–31, 2027 forecast rows, preferring the dedicated Jan CSV."""
    jan_res = artifacts["jan_forecast"]
    if jan_res.status == "ok":
        ds: ForecastDataset = jan_res.data
        df = ds.df
        jan_df = df[(df["date"] >= TARGET_START) & (df["date"] <= TARGET_END)].copy()
        note = None
        if len(jan_df) < len(df):
            note = (
                f"Filtered to {len(jan_df)} rows inside Jan 1–31, 2027 "
                f"(source file contains {len(df)} total rows)."
            )
        if jan_df.empty:
            return None, ds, "No rows fall within January 1–31, 2027 in the forecast CSV."
        return jan_df.reset_index(drop=True), ds, note

    # Transparent fallback only if bridge path file contains Jan 2027 rows.
    path_res = artifacts["forecast_path"]
    if path_res.status == "ok":
        ds = path_res.data
        jan_df = ds.df[
            (ds.df["date"] >= TARGET_START) & (ds.df["date"] <= TARGET_END)
        ].copy()
        if not jan_df.empty:
            return (
                jan_df.reset_index(drop=True),
                ds,
                (
                    "`results/january_2027_power_demand_forecast.csv` is missing. "
                    "Showing January 1–31, 2027 rows directly from "
                    "`results/forecast_path_dec28_2026_to_jan31_2027.csv`."
                ),
            )

    return None, None, None


def get_coverage_text(artifacts: dict[str, LoadResult]) -> str:
    """Return verified historical coverage dates, never invented dates."""
    if artifacts["power_demand"].status == "ok":
        q: DataQualityStats = artifacts["power_demand"].data.quality
        if q.start_date is not None and q.end_date is not None:
            return f"{fmt_date(q.start_date)} – {fmt_date(q.end_date)}"

    summary = (
        artifacts["forecast_summary"].data
        if artifacts["forecast_summary"].status == "ok"
        else None
    )
    if summary:
        s_start, _ = _lookup_json(
            summary,
            (
                "historical_data_start",
                "historical_start",
                "history_start",
                "start_date",
                "data_start",
                "train_start",
            ),
            str_only=True,
        )
        s_end, _ = _lookup_json(
            summary,
            (
                "historical_data_end",
                "historical_end",
                "history_end",
                "end_date",
                "data_end",
                "train_end",
            ),
            str_only=True,
        )
        if s_start and s_end:
            return f"{fmt_date(s_start)} – {fmt_date(s_end)}"

    return "Unavailable (historical demand CSV not found)"


def get_sarimax_spec_label(artifacts: dict[str, LoadResult]) -> str | None:
    """Format the exact SARIMAX(p,d,q)(P,D,Q,s) label from forecast_summary.json."""
    res = artifacts["forecast_summary"]
    if res.status != "ok" or not isinstance(res.data, dict):
        return None
    summary = res.data
    model_name = str(summary.get("model") or "SARIMAX").strip()
    order = summary.get("sarimax_order")
    seasonal = summary.get("seasonal_order")
    if isinstance(order, list) and len(order) == 3 and isinstance(seasonal, list) and len(seasonal) == 4:
        return (
            f"{model_name}({order[0]},{order[1]},{order[2]})"
            f"({seasonal[0]},{seasonal[1]},{seasonal[2]},{seasonal[3]})"
        )
    return model_name


def compute_overview_metrics(artifacts: dict[str, LoadResult]) -> dict[str, Any]:
    """Compute Overview KPI values strictly from loaded CSVs and summary JSON."""
    summary = (
        artifacts["forecast_summary"].data
        if artifacts["forecast_summary"].status == "ok"
        else None
    )

    out: dict[str, Any] = {
        "hist_max_mw": None,
        "hist_max_date": None,
        "jan_avg_mw": None,
        "hist_jan_avg_mw": None,
        "jan_high_mw": None,
        "jan_high_date": None,
        "jan_low_mw": None,
        "jan_low_date": None,
        "val_mape": None,
        "selected_model": None,
        "source_note": {},
    }

    # Historical maximum demand (MW)
    if artifacts["power_demand"].status == "ok":
        df_hist: pd.DataFrame = artifacts["power_demand"].data.df
        valid = df_hist.dropna(subset=["demand_mw"])
        if not valid.empty:
            peak_row = valid.loc[valid["demand_mw"].idxmax()]
            out["hist_max_mw"] = float(peak_row["demand_mw"])
            out["hist_max_date"] = peak_row["date"]
            jan_hist = valid[valid["date"].dt.month == 1]
            if not jan_hist.empty:
                out["hist_jan_avg_mw"] = float(jan_hist["demand_mw"].mean())
    elif summary:
        val, _ = _lookup_json(
            summary,
            ("historical_max_demand_mw", "historical_max_mw", "max_demand_mw", "peak_demand_mw"),
            numeric_only=True,
            exclude_paths_containing=("forecast", "january", "jan_2027"),
        )
        dt, _ = _lookup_json(
            summary,
            ("historical_max_date", "max_demand_date", "peak_demand_date"),
            str_only=True,
            exclude_paths_containing=("forecast", "january", "jan_2027"),
        )
        if val is not None:
            out["hist_max_mw"] = float(val)
            out["hist_max_date"] = dt

    # January 2027 forecast stats (MW)
    jan_df, _, _ = get_jan_2027_dataframe(artifacts)
    if jan_df is not None and jan_df["forecast_mw"].notna().any():
        valid_jan = jan_df.dropna(subset=["forecast_mw"])
        out["jan_avg_mw"] = float(valid_jan["forecast_mw"].mean())
        high_row = valid_jan.loc[valid_jan["forecast_mw"].idxmax()]
        low_row = valid_jan.loc[valid_jan["forecast_mw"].idxmin()]
        out["jan_high_mw"] = float(high_row["forecast_mw"])
        out["jan_high_date"] = high_row["date"]
        out["jan_low_mw"] = float(low_row["forecast_mw"])
        out["jan_low_date"] = low_row["date"]
    elif summary:
        avg_v, _ = _lookup_json(
            summary,
            (
                "average_daily_demand_forecast_mw",
                "january_2027_avg_mw",
                "jan_2027_avg_mw",
                "average_forecast_mw",
                "mean_forecast_mw",
                "avg_forecast_mw",
            ),
            numeric_only=True,
        )
        max_v, _ = _lookup_json(
            summary,
            (
                "highest_daily_demand_forecast_mw",
                "january_2027_max_mw",
                "jan_2027_max_mw",
                "highest_forecast_mw",
                "max_forecast_mw",
                "peak_forecast_mw",
            ),
            numeric_only=True,
        )
        max_d, _ = _lookup_json(
            summary,
            (
                "highest_demand_forecast_date",
                "january_2027_max_date",
                "jan_2027_max_date",
                "highest_forecast_date",
                "max_forecast_date",
                "peak_forecast_date",
            ),
            str_only=True,
        )
        min_v, _ = _lookup_json(
            summary,
            (
                "lowest_daily_demand_forecast_mw",
                "january_2027_min_mw",
                "jan_2027_min_mw",
                "lowest_forecast_mw",
                "min_forecast_mw",
            ),
            numeric_only=True,
        )
        min_d, _ = _lookup_json(
            summary,
            (
                "lowest_demand_forecast_date",
                "january_2027_min_date",
                "jan_2027_min_date",
                "lowest_forecast_date",
                "min_forecast_date",
            ),
            str_only=True,
        )
        out["jan_avg_mw"] = float(avg_v) if avg_v is not None else None
        out["jan_high_mw"] = float(max_v) if max_v is not None else None
        out["jan_high_date"] = max_d
        out["jan_low_mw"] = float(min_v) if min_v is not None else None
        out["jan_low_date"] = min_d

    # Validation MAPE for selected model
    if artifacts["model_metrics"].status == "ok":
        mdf: pd.DataFrame = artifacts["model_metrics"].data.df
        sel_name = artifacts["model_metrics"].data.selected_model
        out["selected_model"] = sel_name
        sel_rows = mdf[mdf["selected"]] if sel_name else pd.DataFrame()
        if not sel_rows.empty and pd.notna(sel_rows.iloc[0]["mape_pct"]):
            out["val_mape"] = float(sel_rows.iloc[0]["mape_pct"])
    elif summary:
        sel_name, _ = _lookup_json(
            summary,
            ("selected_model", "best_model", "champion_model", "winning_model", "model_name"),
            str_only=True,
        )
        mape_v, _ = _lookup_json(
            summary,
            ("validation_mape", "selected_model_mape", "best_model_mape", "mape_pct", "mape"),
            numeric_only=True,
        )
        out["selected_model"] = sel_name
        out["val_mape"] = float(mape_v) if mape_v is not None else None

    return out


# ---------------------------------------------------------------------------
# Plotly styling & chart builders
# ---------------------------------------------------------------------------


def apply_energy_layout(
    fig: go.Figure,
    *,
    y_title: str,
    x_title: str | None = None,
    height: int = 380,
    y_tickformat: str = ",.0f",
    show_legend: bool = True,
    hovermode: str = "x unified",
) -> go.Figure:
    """Apply consistent dark-navy and electric-blue Plotly styling."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        hovermode=hovermode,
        hoverlabel=dict(
            bgcolor=PALETTE["hover_bg"],
            bordercolor=PALETTE["hover_border"],
            font=dict(family="Inter, sans-serif", color="#F1F5F9", size=12),
        ),
        margin=dict(l=16, r=16, t=34, b=18),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#CBD5E1", size=12),
        ),
        xaxis=dict(
            title=dict(text=x_title or "", font=dict(color=PALETTE["muted"], size=12)),
            showgrid=False,
            linecolor=PALETTE["grid"],
            tickcolor=PALETTE["grid"],
            tickfont=dict(color=PALETTE["muted"]),
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(color=PALETTE["muted"], size=12)),
            gridcolor=PALETTE["grid"],
            gridwidth=1,
            tickformat=y_tickformat,
            tickfont=dict(color=PALETTE["muted"]),
            zeroline=False,
        ),
    )
    return fig


def build_historical_trend_fig(
    df_hist: pd.DataFrame,
    *,
    show_ma7: bool = False,
    show_ma30: bool = True,
    show_imputed: bool = False,
    overlay_forecast: pd.DataFrame | None = None,
    height: int = 400,
) -> go.Figure:
    """Build interactive historical daily power demand (MW) chart."""
    fig = go.Figure()
    df = df_hist.sort_values("date").copy()

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["demand_mw"],
            mode="lines",
            name="Daily power demand (MW)",
            line=dict(color="rgba(56, 189, 248, 0.52)", width=1.2),
            hovertemplate="%{x|%b %d, %Y}<br>Demand: %{y:,.0f} MW<extra></extra>",
        )
    )

    if show_ma7:
        ma7 = df["demand_mw"].rolling(7, min_periods=1).mean()
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=ma7,
                mode="lines",
                name="7-day rolling mean",
                line=dict(color=PALETTE["royal"], width=1.7, dash="dot"),
                hovertemplate="%{x|%b %d, %Y}<br>7-day avg: %{y:,.0f} MW<extra></extra>",
            )
        )

    if show_ma30:
        ma30 = df["demand_mw"].rolling(30, min_periods=1).mean()
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=ma30,
                mode="lines",
                name="30-day rolling mean",
                line=dict(color=PALETTE["electric"], width=2.4),
                hovertemplate="%{x|%b %d, %Y}<br>30-day avg: %{y:,.0f} MW<extra></extra>",
            )
        )

    # Highlight observed historical peak with shape + label (not color alone)
    valid = df.dropna(subset=["demand_mw"])
    if not valid.empty:
        peak = valid.loc[valid["demand_mw"].idxmax()]
        fig.add_trace(
            go.Scatter(
                x=[peak["date"]],
                y=[peak["demand_mw"]],
                mode="markers+text",
                name="Historical peak",
                text=[f"Peak: {peak['demand_mw']:,.0f} MW"],
                textposition="top center",
                textfont=dict(color=PALETTE["coral"], size=11),
                marker=dict(color=PALETTE["coral"], size=10, symbol="diamond", line=dict(color="#07111F", width=1.5)),
                hovertemplate="%{x|%b %d, %Y}<br>Peak demand: %{y:,.0f} MW<extra></extra>",
            )
        )

    if show_imputed and "is_imputed" in df.columns:
        imp = df[df["is_imputed"].astype(bool)]
        if not imp.empty:
            fig.add_trace(
                go.Scatter(
                    x=imp["date"],
                    y=imp["demand_mw"],
                    mode="markers",
                    name="Imputed observation",
                    marker=dict(color=PALETTE["amber"], size=6, symbol="triangle-up"),
                    hovertemplate="%{x|%b %d, %Y}<br>Imputed: %{y:,.0f} MW<extra></extra>",
                )
            )

    if overlay_forecast is not None and not overlay_forecast.empty:
        fc = overlay_forecast.sort_values("date")
        fig.add_trace(
            go.Scatter(
                x=fc["date"],
                y=fc["forecast_mw"],
                mode="lines",
                name="Forecast path (MW)",
                line=dict(color=PALETTE["emerald"], width=2.2, dash="dash"),
                hovertemplate="%{x|%b %d, %Y}<br>Forecast: %{y:,.0f} MW<extra></extra>",
            )
        )

    apply_energy_layout(fig, y_title="Power demand (MW)", height=height)
    fig.update_xaxes(rangeslider_visible=False)
    return fig


def build_forecast_fig(
    jan_df: pd.DataFrame,
    *,
    bridge_df: pd.DataFrame | None = None,
    recent_history_df: pd.DataFrame | None = None,
    show_ci: bool = True,
    height: int = 440,
) -> go.Figure:
    """Build January 1–31, 2027 forecast chart with optional history, bridge & 95% CI ribbon."""
    fig = go.Figure()

    if recent_history_df is not None and not recent_history_df.empty:
        rdf = recent_history_df.sort_values("date").copy()
        fig.add_trace(
            go.Scatter(
                x=rdf["date"],
                y=rdf["demand_mw"],
                mode="lines",
                name="Recent actual demand (MW)",
                line=dict(color=PALETTE["actual"], width=1.8),
                hovertemplate="%{x|%a, %b %d, %Y}<br>Actual: %{y:,.0f} MW<extra></extra>",
            )
        )

    if bridge_df is not None and not bridge_df.empty:
        bdf = bridge_df.sort_values("date").copy()
        only_bridge = bdf[bdf["date"] < TARGET_START]
        if not only_bridge.empty:
            # Shade bridge period distinctly so Dec 28–31 is never confused with Jan 1–31.
            b_start = only_bridge["date"].min()
            b_end = TARGET_START - pd.Timedelta(hours=12)
            fig.add_vrect(
                x0=b_start,
                x1=b_end,
                fillcolor=PALETTE["bridge_fill"],
                line_width=0,
                annotation_text="Bridge window (Dec 28–31, 2026)",
                annotation_position="top left",
                annotation_font=dict(color=PALETTE["amber"], size=11),
            )
            # Connect last bridge point to first January point seamlessly.
            connector = pd.concat([only_bridge, jan_df.sort_values("date").iloc[[0]]], ignore_index=True)
            if show_ci and {"lower_95_mw", "upper_95_mw"}.issubset(connector.columns):
                fig.add_trace(
                    go.Scatter(
                        x=connector["date"],
                        y=connector["upper_95_mw"],
                        mode="lines",
                        line=dict(width=0),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=connector["date"],
                        y=connector["lower_95_mw"],
                        mode="lines",
                        line=dict(width=0),
                        fill="tonexty",
                        fillcolor="rgba(251, 191, 36, 0.10)",
                        name="Bridge 95% CI",
                        hoverinfo="skip",
                    )
                )
            fig.add_trace(
                go.Scatter(
                    x=connector["date"],
                    y=connector["forecast_mw"],
                    mode="lines+markers",
                    name="Bridge forecast (Dec 28–31)",
                    line=dict(color=PALETTE["amber"], width=2.0, dash="dash"),
                    marker=dict(size=5, symbol="square"),
                    hovertemplate="%{x|%a, %b %d, %Y}<br>Bridge forecast: %{y:,.0f} MW<extra></extra>",
                )
            )
            fig.add_vline(
                x=TARGET_START - pd.Timedelta(hours=12),
                line_dash="dot",
                line_color=PALETTE["amber"],
                line_width=1.2,
            )

    jdf = jan_df.sort_values("date").copy()
    has_ci = {"lower_95_mw", "upper_95_mw"}.issubset(jdf.columns) and (
        jdf["lower_95_mw"].notna().any() and jdf["upper_95_mw"].notna().any()
    )

    if show_ci and has_ci:
        fig.add_trace(
            go.Scatter(
                x=jdf["date"],
                y=jdf["upper_95_mw"],
                mode="lines",
                name="Upper 95% CI",
                line=dict(color=PALETTE["ci_edge"], width=1.0, dash="dot"),
                hovertemplate="%{x|%a, %b %d, %Y}<br>Upper 95% CI: %{y:,.0f} MW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=jdf["date"],
                y=jdf["lower_95_mw"],
                mode="lines",
                name="Lower 95% CI",
                line=dict(color=PALETTE["ci_edge"], width=1.0, dash="dot"),
                fill="tonexty",
                fillcolor=PALETTE["ci_fill"],
                hovertemplate="%{x|%a, %b %d, %Y}<br>Lower 95% CI: %{y:,.0f} MW<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=jdf["date"],
            y=jdf["forecast_mw"],
            mode="lines+markers",
            name="Jan 2027 forecast (MW)",
            line=dict(color=PALETTE["electric"], width=2.8),
            marker=dict(size=6, color=PALETTE["electric"], line=dict(color="#07111F", width=1)),
            hovertemplate="%{x|%a, %b %d, %Y}<br>Forecast: %{y:,.0f} MW<extra></extra>",
        )
    )

    # Mark high and low forecast points explicitly with distinct shapes.
    valid = jdf.dropna(subset=["forecast_mw"])
    if not valid.empty:
        high = valid.loc[valid["forecast_mw"].idxmax()]
        low = valid.loc[valid["forecast_mw"].idxmin()]
        fig.add_trace(
            go.Scatter(
                x=[high["date"]],
                y=[high["forecast_mw"]],
                mode="markers+text",
                name="Highest forecast",
                text=[f"High: {high['forecast_mw']:,.0f}"],
                textposition="top center",
                textfont=dict(color=PALETTE["emerald"], size=11),
                marker=dict(color=PALETTE["emerald"], size=10, symbol="diamond"),
                hovertemplate="%{x|%b %d, %Y}<br>Highest: %{y:,.0f} MW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[low["date"]],
                y=[low["forecast_mw"]],
                mode="markers+text",
                name="Lowest forecast",
                text=[f"Low: {low['forecast_mw']:,.0f}"],
                textposition="bottom center",
                textfont=dict(color=PALETTE["coral"], size=11),
                marker=dict(color=PALETTE["coral"], size=10, symbol="triangle-down"),
                hovertemplate="%{x|%b %d, %Y}<br>Lowest: %{y:,.0f} MW<extra></extra>",
            )
        )

        # Horizontal mean reference line
        mean_val = float(valid["forecast_mw"].mean())
        fig.add_hline(
            y=mean_val,
            line_dash="dash",
            line_color="rgba(148, 163, 184, 0.45)",
            line_width=1.2,
            annotation_text=f"Jan avg: {mean_val:,.0f} MW",
            annotation_position="top right",
            annotation_font=dict(color="#CBD5E1", size=11),
        )

    apply_energy_layout(fig, y_title="Forecast power demand (MW)", height=height)
    if recent_history_df is not None and not recent_history_df.empty:
        fig.update_xaxes(tickformat="%b %d")
    else:
        fig.update_xaxes(dtick="D3", tickformat="%b %d")
    return fig


def build_ci_width_fig(df_fc: pd.DataFrame, *, height: int = 260) -> go.Figure:
    """Visualize how the 95% confidence interval width grows across the horizon."""
    fig = go.Figure()
    df = df_fc.sort_values("date").copy()
    fig.add_trace(
        go.Bar(
            x=df["date"],
            y=df["ci_width_mw"],
            name="95% CI width (MW)",
            marker=dict(color=PALETTE["blue"], line=dict(color=PALETTE["electric"], width=0.8)),
            hovertemplate="%{x|%b %d, %Y}<br>Interval width: %{y:,.0f} MW<extra></extra>",
        )
    )
    apply_energy_layout(fig, y_title="95% CI width (MW)", height=height, show_legend=False)
    fig.update_xaxes(tickformat="%b %d")
    return fig


def build_metrics_mw_fig(metrics_df: pd.DataFrame, *, height: int = 330) -> go.Figure:
    """Compare MAE and RMSE in MW across models (strictly MW axis)."""
    fig = go.Figure()
    colors = [
        PALETTE["emerald"] if sel else PALETTE["amber"]
        for sel in metrics_df["selected"]
    ]
    labels = [
        f"{m} (Selected)" if sel else m
        for m, sel in zip(metrics_df["model"], metrics_df["selected"])
    ]

    if metrics_df["mae_mw"].notna().any():
        fig.add_trace(
            go.Bar(
                name="MAE (MW)",
                x=labels,
                y=metrics_df["mae_mw"],
                marker=dict(color=colors, line=dict(color="#07111F", width=1)),
                text=[f"{v:,.1f}" if pd.notna(v) else "—" for v in metrics_df["mae_mw"]],
                textposition="outside",
                hovertemplate="%{x}<br>MAE: %{y:,.2f} MW<extra></extra>",
            )
        )
    if metrics_df["rmse_mw"].notna().any():
        rmse_colors = [
            "rgba(56, 189, 248, 0.90)" if sel else "rgba(148, 163, 184, 0.72)"
            for sel in metrics_df["selected"]
        ]
        fig.add_trace(
            go.Bar(
                name="RMSE (MW)",
                x=labels,
                y=metrics_df["rmse_mw"],
                marker=dict(
                    color=rmse_colors,
                    pattern=dict(shape="/", solidity=0.25),
                    line=dict(color="#07111F", width=1),
                ),
                text=[f"{v:,.1f}" if pd.notna(v) else "—" for v in metrics_df["rmse_mw"]],
                textposition="outside",
                hovertemplate="%{x}<br>RMSE: %{y:,.2f} MW<extra></extra>",
            )
        )

    fig.update_layout(barmode="group")
    apply_energy_layout(fig, y_title="Error (MW)", height=height, hovermode="x")
    return fig


def build_metrics_mape_fig(metrics_df: pd.DataFrame, *, height: int = 330) -> go.Figure:
    """Compare MAPE (%) across models on a dedicated percentage axis."""
    fig = go.Figure()
    labels = [
        f"{m} (Selected)" if sel else m
        for m, sel in zip(metrics_df["model"], metrics_df["selected"])
    ]
    colors = [
        PALETTE["emerald"] if sel else PALETTE["amber"]
        for sel in metrics_df["selected"]
    ]
    fig.add_trace(
        go.Bar(
            x=labels,
            y=metrics_df["mape_pct"],
            name="MAPE (%)",
            marker=dict(
                color=colors,
                pattern=dict(
                    shape=["" if sel else "\\" for sel in metrics_df["selected"]],
                    solidity=0.25,
                ),
                line=dict(color="#07111F", width=1),
            ),
            text=[f"{v:.2f}%" if pd.notna(v) else "—" for v in metrics_df["mape_pct"]],
            textposition="outside",
            hovertemplate="%{x}<br>MAPE: %{y:.2f}%<extra></extra>",
        )
    )
    apply_energy_layout(
        fig, y_title="MAPE (%)", height=height, y_tickformat=".2f", show_legend=False, hovermode="x"
    )
    return fig


def build_eval_comparison_fig(
    eval_ds: EvalDataset,
    *,
    selected_model: str | None,
    show_ci: bool = True,
    height: int = 410,
) -> go.Figure:
    """Plot actual vs. predicted demand (MW) on the chronological holdout."""
    fig = go.Figure()
    df = eval_ds.df.sort_values("date")

    if show_ci and eval_ds.lower_col and eval_ds.upper_col:
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df[eval_ds.upper_col],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df[eval_ds.lower_col],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor=PALETTE["ci_fill"],
                name="95% prediction interval",
                hoverinfo="skip",
            )
        )

    if "actual_mw" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["actual_mw"],
                mode="lines+markers",
                name="Actual demand (MW)",
                line=dict(color=PALETTE["actual"], width=2.4),
                marker=dict(size=5, color=PALETTE["actual"]),
                hovertemplate="%{x|%b %d, %Y}<br>Actual: %{y:,.0f} MW<extra></extra>",
            )
        )

    fallback_colors = [PALETTE["electric"], PALETTE["amber"], PALETTE["violet"], PALETTE["emerald"]]
    for idx, col in enumerate(eval_ds.model_cols):
        is_sel = selected_model is not None and _norm_key(col) == _norm_key(selected_model)
        is_naive = "naive" in _norm_key(col)
        color = (
            PALETTE["electric"]
            if is_sel or "sarimax" in _norm_key(col)
            else PALETTE["amber"]
            if is_naive
            else fallback_colors[idx % len(fallback_colors)]
        )
        dash = "dash" if is_naive and not is_sel else "solid"
        symbol = "square" if is_naive else "diamond"
        label = f"{col} (Selected)" if is_sel else col
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df[col],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.4 if is_sel else 1.9, dash=dash),
                marker=dict(size=5, symbol=symbol),
                hovertemplate=f"%{{x|%b %d, %Y}}<br>{label}: %{{y:,.0f}} MW<extra></extra>",
            )
        )

    apply_energy_layout(fig, y_title="Power demand (MW)", height=height)
    fig.update_xaxes(tickformat="%b %d")
    return fig


def build_residuals_fig(
    eval_ds: EvalDataset,
    *,
    selected_model: str | None,
    height: int = 290,
) -> go.Figure:
    """Plot holdout forecast residuals (Actual − Predicted, MW) for each model."""
    fig = go.Figure()
    df = eval_ds.df.sort_values("date")

    fig.add_hline(y=0, line_color="#64748B", line_width=1.2)
    for col in eval_ds.model_cols:
        is_sel = selected_model is not None and _norm_key(col) == _norm_key(selected_model)
        is_naive = "naive" in _norm_key(col)
        residual = df["actual_mw"] - df[col]
        fig.add_trace(
            go.Bar(
                x=df["date"],
                y=residual,
                name=f"{col} error",
                marker=dict(
                    color=PALETTE["electric"] if is_sel or "sarimax" in _norm_key(col) else "rgba(251, 191, 36, 0.72)",
                    pattern=dict(shape="/") if is_naive and not is_sel else dict(shape=""),
                ),
                hovertemplate=f"%{{x|%b %d, %Y}}<br>{col} residual: %{{y:+,.0f}} MW<extra></extra>",
            )
        )

    fig.update_layout(barmode="group")
    apply_energy_layout(fig, y_title="Actual − Predicted (MW)", height=height)
    fig.update_xaxes(tickformat="%b %d")
    return fig


def build_monthly_summary_fig(
    monthly_df: pd.DataFrame,
    *,
    height: int = 370,
) -> go.Figure:
    """Plot monthly average MW demand bars with observed min–max range markers."""
    df = monthly_df.sort_values("date").copy()
    month_starts = df["date"].dt.to_period("M").dt.to_timestamp()
    has_minmax = (
        {"minimum_demand_mw", "maximum_demand_mw"}.issubset(df.columns)
        and df["minimum_demand_mw"].notna().any()
        and df["maximum_demand_mw"].notna().any()
    )
    days_text = [
        f"{int(d)} days" + (" (partial)" if d < 28 else "")
        if pd.notna(d)
        else "—"
        for d in df["days_observed"]
    ]
    fig = go.Figure()
    if has_minmax:
        fig.add_trace(
            go.Scatter(
                x=month_starts,
                y=df["maximum_demand_mw"],
                mode="lines",
                name="Monthly max (MW)",
                line=dict(color="rgba(125, 211, 252, 0.50)", width=1.1, dash="dot"),
                hovertemplate="%{x|%b %Y}<br>Max: %{y:,.0f} MW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=month_starts,
                y=df["minimum_demand_mw"],
                mode="lines",
                name="Monthly min (MW)",
                line=dict(color="rgba(148, 163, 184, 0.45)", width=1.1, dash="dot"),
                fill="tonexty",
                fillcolor="rgba(37, 99, 235, 0.12)",
                hovertemplate="%{x|%b %Y}<br>Min: %{y:,.0f} MW<extra></extra>",
            )
        )
    fig.add_trace(
        go.Bar(
            x=month_starts,
            y=df["average_demand_mw"],
            name="Monthly avg demand (MW)",
            customdata=days_text,
            marker=dict(
                color=df["average_demand_mw"],
                colorscale=BLUE_COLORSCALE,
                line=dict(width=0),
            ),
            hovertemplate="%{x|%b %Y} (%{customdata})<br>Avg: %{y:,.0f} MW<extra></extra>",
        )
    )
    apply_energy_layout(fig, y_title="Power demand (MW)", height=height)
    fig.update_xaxes(tickformat="%b %Y")
    return fig


def build_monthly_energy_fig(
    monthly_energy_df: pd.DataFrame,
    *,
    height: int = 300,
) -> go.Figure:
    """Plot monthly average daily energy met strictly in MU (never MW)."""
    df = monthly_energy_df.sort_values("date").copy()
    month_starts = df["date"].dt.to_period("M").dt.to_timestamp()
    days_text = [
        f"{int(d)} days" + (" (partial)" if d < 28 else "")
        if pd.notna(d)
        else "—"
        for d in df["days_observed"]
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=month_starts,
            y=df["average_daily_energy_mu"],
            name="Avg daily energy (MU)",
            customdata=list(zip(days_text, df["monthly_energy_total_mu"].fillna(0))),
            marker=dict(color="rgba(52, 211, 153, 0.72)", line=dict(width=0)),
            hovertemplate=(
                "%{x|%b %Y} (%{customdata[0]})<br>"
                "Avg daily: %{y:,.1f} MU<br>"
                "Monthly total: %{customdata[1]:,.1f} MU<extra></extra>"
            ),
        )
    )
    apply_energy_layout(fig, y_title="Energy met (MU — not MW)", height=height, show_legend=False)
    fig.update_xaxes(tickformat="%b %Y")
    return fig


def build_monthly_avg_fig(df_hist: pd.DataFrame, *, height: int = 350) -> go.Figure:
    """Plot chronological monthly average power demand (MW)."""
    monthly = (
        df_hist.dropna(subset=["demand_mw"])
        .assign(month_start=df_hist["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month_start", as_index=False)["demand_mw"]
        .mean()
        .sort_values("month_start")
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=monthly["month_start"],
            y=monthly["demand_mw"],
            name="Monthly avg demand (MW)",
            marker=dict(
                color=monthly["demand_mw"],
                colorscale=BLUE_COLORSCALE,
                line=dict(width=0),
            ),
            hovertemplate="%{x|%b %Y}<br>Avg demand: %{y:,.0f} MW<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["month_start"],
            y=monthly["demand_mw"],
            mode="lines",
            name="Trend line",
            line=dict(color="#E0F2FE", width=1.6),
            hoverinfo="skip",
        )
    )
    apply_energy_layout(fig, y_title="Avg power demand (MW)", height=height)
    fig.update_xaxes(tickformat="%b %Y")
    return fig


def build_seasonal_profile_fig(df_hist: pd.DataFrame, *, height: int = 360) -> go.Figure:
    """Plot Jan–Dec seasonal demand distribution (mean + min–max band + median)."""
    valid = df_hist.dropna(subset=["demand_mw"]).copy()
    valid["month_num"] = valid["date"].dt.month
    valid["month_name"] = valid["date"].dt.strftime("%b")

    stats = (
        valid.groupby(["month_num", "month_name"], as_index=False)["demand_mw"]
        .agg(mean="mean", min="min", max="max", p25=lambda s: s.quantile(0.25), p75=lambda s: s.quantile(0.75))
        .sort_values("month_num")
    )
    fig = go.Figure()
    # Min–Max envelope
    fig.add_trace(
        go.Scatter(
            x=stats["month_name"],
            y=stats["max"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=stats["month_name"],
            y=stats["min"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.16)",
            name="Historical min–max range",
            hoverinfo="skip",
        )
    )
    # IQR envelope
    fig.add_trace(
        go.Scatter(
            x=stats["month_name"],
            y=stats["p75"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=stats["month_name"],
            y=stats["p25"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.25)",
            name="Interquartile range (25th–75th)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=stats["month_name"],
            y=stats["mean"],
            mode="lines+markers",
            name="Monthly mean (MW)",
            line=dict(color=PALETTE["electric"], width=2.8),
            marker=dict(size=7, color=PALETTE["electric"], line=dict(color="#07111F", width=1)),
            hovertemplate="%{x}<br>Mean: %{y:,.0f} MW<extra></extra>",
        )
    )
    apply_energy_layout(fig, y_title="Power demand (MW)", height=height)
    fig.update_xaxes(categoryorder="array", categoryarray=MONTH_ORDER)
    return fig


def build_monthly_heatmap_fig(df_hist: pd.DataFrame, *, height: int = 360) -> go.Figure:
    """Plot a Month × Year average demand heatmap (MW) to highlight seasonality & growth."""
    valid = df_hist.dropna(subset=["demand_mw"]).copy()
    valid["year"] = valid["date"].dt.year.astype(str)
    valid["month_num"] = valid["date"].dt.month
    pivot = (
        valid.pivot_table(index="year", columns="month_num", values="demand_mw", aggfunc="mean")
        .reindex(columns=range(1, 13))
    )
    pivot.columns = MONTH_ORDER

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=list(pivot.columns),
            y=list(pivot.index),
            colorscale=BLUE_COLORSCALE,
            colorbar=dict(
                title=dict(text="MW", font=dict(color=PALETTE["muted"])),
                tickformat=",.0f",
                tickfont=dict(color=PALETTE["muted"]),
            ),
            hovertemplate="%{x} %{y}<br>Avg demand: %{z:,.0f} MW<extra></extra>",
        )
    )
    apply_energy_layout(fig, y_title="Year", height=height, show_legend=False, hovermode="closest")
    fig.update_yaxes(tickformat="", type="category", autorange="reversed")
    return fig


def build_weekly_pattern_fig(df_hist: pd.DataFrame, *, height: int = 340) -> go.Figure:
    """Plot day-of-week power demand averages (MW), distinguishing weekdays vs. weekends."""
    valid = df_hist.dropna(subset=["demand_mw"]).copy()
    valid["dow"] = valid["date"].dt.day_name()
    summary = (
        valid.groupby("dow", as_index=False)["demand_mw"]
        .agg(mean="mean", median="median", max="max")
    )
    summary["dow"] = pd.Categorical(summary["dow"], categories=DAY_ORDER, ordered=True)
    summary = summary.sort_values("dow")

    colors = [
        PALETTE["amber"] if d in ("Saturday", "Sunday") else PALETTE["electric"]
        for d in summary["dow"]
    ]
    pattern_shapes = [
        "/" if d in ("Saturday", "Sunday") else ""
        for d in summary["dow"]
    ]
    day_types = [
        "Weekend" if d in ("Saturday", "Sunday") else "Weekday"
        for d in summary["dow"]
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=summary["dow"].astype(str),
            y=summary["mean"],
            name="Average demand (MW)",
            customdata=day_types,
            marker=dict(
                color=colors,
                pattern=dict(shape=pattern_shapes, solidity=0.25),
                line=dict(color="#07111F", width=1),
            ),
            text=[f"{v:,.0f}" for v in summary["mean"]],
            textposition="outside",
            hovertemplate="%{x} (%{customdata})<br>Avg: %{y:,.0f} MW<extra></extra>",
        )
    )
    # Tighten y-axis lower bound gently for readability only while staying honest.
    min_mean = float(summary["mean"].min()) if not summary.empty else 0.0
    max_mean = float(summary["mean"].max()) if not summary.empty else 1.0
    span = max(max_mean - min_mean, max_mean * 0.05)
    apply_energy_layout(fig, y_title="Avg power demand (MW)", height=height, show_legend=False, hovermode="x")
    fig.update_yaxes(range=[max(0.0, min_mean - span * 0.65), max_mean + span * 0.35])
    return fig


def build_energy_mu_fig(df_energy: pd.DataFrame, *, height: int = 320) -> go.Figure:
    """Plot daily energy met strictly in MU (Million Units — separate from MW)."""
    df = df_energy.sort_values("date").copy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["energy_mu"],
            mode="lines",
            name="Daily energy met (MU)",
            line=dict(color="rgba(52, 211, 153, 0.48)", width=1.2),
            hovertemplate="%{x|%b %d, %Y}<br>Energy met: %{y:,.1f} MU<extra></extra>",
        )
    )
    ma30 = df["energy_mu"].rolling(30, min_periods=1).mean()
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=ma30,
            mode="lines",
            name="30-day rolling mean (MU)",
            line=dict(color=PALETTE["emerald"], width=2.2),
            hovertemplate="%{x|%b %d, %Y}<br>30-day avg: %{y:,.1f} MU<extra></extra>",
        )
    )
    apply_energy_layout(fig, y_title="Energy met (MU — not MW)", height=height, y_tickformat=",.0f")
    return fig


# ---------------------------------------------------------------------------
# UI helper components
# ---------------------------------------------------------------------------


def build_file_status_df(artifacts: dict[str, LoadResult]) -> pd.DataFrame:
    """Build a human-readable inventory table of all 7 expected files."""
    rows = []
    for key, res in artifacts.items():
        if res.status == "ok":
            status_label = "Loaded"
            detail = "Ready"
        elif res.status == "missing":
            status_label = "Missing"
            detail = "File not found in workspace"
        else:
            status_label = "Error"
            detail = res.error or "Failed to parse file"
        rows.append(
            {
                "File": res.spec.relative_path,
                "Status": status_label,
                "Unit": res.spec.unit,
                "Role": res.spec.role,
                "Detail": detail,
            }
        )
    return pd.DataFrame(rows)


def render_missing_alert(artifacts: dict[str, LoadResult], keys: tuple[str, ...], title: str) -> None:
    """Display an accessible on-page alert listing missing or unreadable files."""
    lines: list[str] = []
    for k in keys:
        res = artifacts[k]
        if res.status == "missing":
            lines.append(f"- **Missing:** `{res.spec.relative_path}` ({res.spec.role})")
        elif res.status == "error":
            lines.append(
                f"- **Unreadable:** `{res.spec.relative_path}` — `{res.error}`"
            )
    if not lines:
        return
    body = "\n".join(lines) + "\n\nNo metrics or forecast values have been fabricated."
    st.error(body, title=title, icon=":material/error:")


def render_data_quality_table(quality_items: list[DataQualityStats]) -> None:
    """Render verified coverage and imputation statistics cleanly."""
    rows = []
    for q in quality_items:
        rows.append(
            {
                "Series": f"{q.column_name} ({q.value_unit})",
                "Coverage": (
                    f"{fmt_date(q.start_date)} – {fmt_date(q.end_date)}"
                    if q.start_date and q.end_date
                    else "—"
                ),
                "Rows": f"{q.row_count:,}",
                "Expected days": f"{q.expected_calendar_days:,}" if q.expected_calendar_days is not None else "—",
                "Missing calendar days": f"{q.missing_calendar_days:,}" if q.missing_calendar_days is not None else "—",
                "Duplicate dates": f"{q.duplicate_dates:,}",
                "Null values": f"{q.null_value_rows:,}",
                "Imputed records": (
                    f"{q.imputed_count:,} ({q.imputed_pct:.2f}%)"
                    if q.imputed_count is not None and q.imputed_pct is not None
                    else "No flag column"
                ),
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        alt="Data quality, calendar coverage, and imputation statistics",
    )


def render_figure_gallery(
    figures: tuple[tuple[str, str, str], ...],
    *,
    expander_title: str,
    columns: int = 2,
) -> None:
    """Lazily display pre-generated PNG figures from results/figures/ only when opened."""
    fig_dir = PROJECT_ROOT / "results" / "figures"
    available = [
        (fig_dir / fname, caption, alt_text)
        for fname, caption, alt_text in figures
        if (fig_dir / fname).is_file()
    ]
    if not available:
        return
    exp = st.expander(expander_title, icon=":material/image:", on_change="rerun")
    if not exp.open:
        return
    with exp:
        st.caption("Static reference plots generated by the offline Python pipeline in `results/figures/`.")
        if columns == 1:
            for path, caption, alt_text in available:
                st.image(str(path), caption=caption, width="stretch", alt=alt_text)
        else:
            for i in range(0, len(available), columns):
                cols = st.columns(columns)
                for col, (path, caption, alt_text) in zip(cols, available[i : i + columns]):
                    with col.card(caption, border=True):
                        st.image(str(path), width="stretch", alt=alt_text)


def render_sidebar(artifacts: dict[str, LoadResult], coverage_text: str) -> None:
    """Render compact global context and data status in the sidebar."""
    loaded_count = sum(1 for r in artifacts.values() if r.status == "ok")
    total_count = len(artifacts)
    spec_label = get_sarimax_spec_label(artifacts) or "SARIMAX"

    with st.sidebar:
        st.markdown("### :material/bolt: EnergyForecast AI")
        st.caption("India daily power demand analytics and January 2027 forecast monitor.")

        st.space("small")
        if loaded_count == total_count:
            st.badge(f"{loaded_count} / {total_count} files loaded", icon=":material/check_circle:", color="green")
        elif loaded_count > 0:
            st.badge(f"{loaded_count} / {total_count} files loaded", icon=":material/warning:", color="orange")
        else:
            st.badge(f"0 / {total_count} files found", icon=":material/error:", color="red")

        model_info_text = "Not found"
        if artifacts["model_artifact"].status == "ok":
            mi: ModelArtifactInfo = artifacts["model_artifact"].data
            model_info_text = f"{mi.size_mb:.1f} MB (read-only)"

        st.space("small")
        st.table(
            {
                "Model": spec_label,
                "Saved artifact": model_info_text,
                "Target horizon": "Jan 1–31, 2027 (31 days)",
                "Forecast bridge": "Dec 28–31, 2026",
                "Validation": f"{EXPECTED_HOLDOUT_DAYS}-day chronological holdout",
                "Historical span": coverage_text,
                "Demand unit": "MW (comma-formatted)",
                "Energy unit": "MU (separate panel only)",
            },
            border="horizontal",
            alt="Dashboard run context, SARIMAX specification, and units",
        )

        st.space("small")
        if st.button("Refresh data files", icon=":material/refresh:", width="stretch"):
            st.cache_data.clear()
            st.rerun()

        with st.expander("Data file checklist", icon=":material/folder_open:"):
            for res in artifacts.values():
                if res.status == "ok":
                    st.markdown(f":green[:material/check_circle:] `{res.spec.relative_path}`")
                elif res.status == "missing":
                    st.markdown(f":orange[:material/cancel:] `{res.spec.relative_path}`")
                else:
                    st.markdown(f":red[:material/error:] `{res.spec.relative_path}`")

        st.space("small")
        st.caption(f"**Source:** {ATTRIBUTION_TEXT}")


def render_footer(coverage_text: str) -> None:
    """Render persistent dataset attribution and unit safeguard footer."""
    st.divider(gap="small")
    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.caption(
            f"**Dataset attribution:** {ATTRIBUTION_TEXT}"
        )
    with col_right:
        st.caption(
            f"Historical coverage: {coverage_text} · Read-only dashboard "
            "(no live retraining; MW and MU units strictly separated).",
            text_alignment="right",
        )


# ---------------------------------------------------------------------------
# Section 1: Overview
# ---------------------------------------------------------------------------


def render_overview(artifacts: dict[str, LoadResult], coverage_text: str) -> None:
    st.subheader("Overview", icon=":material/dashboard:", anchor=False)
    st.caption(
        f"Executive summary of historical power demand (MW), January 2027 forecast range, "
        f"and validation accuracy · Historical coverage: {coverage_text}"
    )

    loaded_count = sum(1 for r in artifacts.values() if r.status == "ok")
    if loaded_count == 0:
        render_missing_alert(
            artifacts,
            tuple(FILE_SPECS.keys()),
            title="Required project data files are missing",
        )

    kpis = compute_overview_metrics(artifacts)
    spec_label = get_sarimax_spec_label(artifacts)

    # Compute optional historical January delta only when both real values exist.
    jan_delta: str | None = None
    jan_delta_desc: str | None = None
    if kpis["jan_avg_mw"] is not None and kpis["hist_jan_avg_mw"] is not None:
        diff_mw = kpis["jan_avg_mw"] - kpis["hist_jan_avg_mw"]
        pct = (diff_mw / kpis["hist_jan_avg_mw"] * 100.0) if kpis["hist_jan_avg_mw"] else 0.0
        jan_delta = f"{pct:+.1f}%"
        jan_delta_desc = "vs. historical Jan avg"

    # Responsive KPI grid: 5 equal-width cards on desktop, reflows on smaller screens.
    with st.grid(5, min_column_width=190, gap="medium"):
        st.metric(
            "Historical max demand",
            fmt_mw(kpis["hist_max_mw"]),
            help="Peak daily power demand observed across the historical 5-year MW series.",
            delta=None,
            delta_description=f"Peak on {fmt_date(kpis['hist_max_date'])}" if kpis["hist_max_date"] is not None else "Historical CSV missing",
            icon=":material/electric_bolt:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Jan 2027 avg forecast",
            fmt_mw(kpis["jan_avg_mw"]),
            delta=jan_delta,
            delta_description=jan_delta_desc or ("Target: Jan 1–31, 2027" if kpis["jan_avg_mw"] is not None else "Forecast CSV missing"),
            delta_color="off" if jan_delta is None else "normal",
            help="Mean daily forecasted power demand (MW) across January 1–31, 2027.",
            icon=":material/avg_pace:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Highest Jan forecast",
            fmt_mw(kpis["jan_high_mw"]),
            delta_description=f"On {fmt_date(kpis['jan_high_date'])}" if kpis["jan_high_date"] is not None else "Forecast CSV missing",
            help="Highest projected daily demand during January 1–31, 2027 and its date.",
            icon=":material/arrow_upward:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Lowest Jan forecast",
            fmt_mw(kpis["jan_low_mw"]),
            delta_description=f"On {fmt_date(kpis['jan_low_date'])}" if kpis["jan_low_date"] is not None else "Forecast CSV missing",
            help="Lowest projected daily demand during January 1–31, 2027 and its date.",
            icon=":material/arrow_downward:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Model validation MAPE",
            fmt_pct(kpis["val_mape"]),
            delta_description=(
                f"{spec_label or kpis['selected_model']} · {EXPECTED_HOLDOUT_DAYS}d holdout"
                if (spec_label or kpis["selected_model"])
                else f"{EXPECTED_HOLDOUT_DAYS}-day chronological holdout"
            ),
            help="Mean Absolute Percentage Error on the chronological 35-day holdout window.",
            icon=":material/verified:",
            border=True,
            height="stretch",
        )

    st.space("small")

    # Historical demand trend card
    if artifacts["power_demand"].status == "ok":
        hist_ds: DemandDataset = artifacts["power_demand"].data
        with st.card(
            "Historical demand trend (MW)",
            icon=":material/show_chart:",
            caption=f"Daily peak power demand across {coverage_text}",
        ) as card:
            overlay_opt = card.header_extras.toggle(
                "Overlay forecast",
                value=artifacts["forecast_path"].status == "ok" or artifacts["jan_forecast"].status == "ok",
                key="overview_overlay_fc",
                disabled=(
                    artifacts["forecast_path"].status != "ok"
                    and artifacts["jan_forecast"].status != "ok"
                ),
            )
            overlay_df: pd.DataFrame | None = None
            if overlay_opt:
                if artifacts["forecast_path"].status == "ok":
                    overlay_df = artifacts["forecast_path"].data.df
                elif artifacts["jan_forecast"].status == "ok":
                    overlay_df = artifacts["jan_forecast"].data.df

            fig = build_historical_trend_fig(
                hist_ds.df,
                show_ma30=True,
                overlay_forecast=overlay_df,
                height=390,
            )
            st.plotly_chart(
                fig,
                config=PLOTLY_CONFIG,
                alt=f"Historical daily power demand trend in MW from {coverage_text} with 30-day rolling average and observed peak marker",
            )
    elif loaded_count > 0:
        render_missing_alert(
            artifacts,
            ("power_demand",),
            title="Historical demand trend unavailable",
        )

    # Bottom executive snapshot row (model summary + data readiness)
    col_left, col_right = st.columns(2)
    with col_left.card(
        "Selected forecasting model",
        icon=":material/verified:",
        caption=f"Evaluated on {EXPECTED_HOLDOUT_DAYS}-day chronological holdout",
    ):
        if artifacts["model_metrics"].status == "ok":
            mds: MetricsDataset = artifacts["model_metrics"].data
            sel_row = mds.df[mds.df["selected"]]
            if not sel_row.empty:
                r = sel_row.iloc[0]
                badge_text = f"Selected: {spec_label or r['model']}"
                st.badge(
                    badge_text,
                    icon=":material/verified:",
                    color="green",
                )
                model_rows: dict[str, str] = {
                    "MAE": fmt_mw(r["mae_mw"], decimals=1),
                    "RMSE": fmt_mw(r["rmse_mw"], decimals=1),
                    "MAPE": fmt_pct(r["mape_pct"]),
                    "Selection basis": mds.selection_basis,
                }
                base_rows = mds.df[~mds.df["selected"]]
                if not base_rows.empty and pd.notna(base_rows.iloc[0]["mape_pct"]) and pd.notna(r["mape_pct"]):
                    b_mape = float(base_rows.iloc[0]["mape_pct"])
                    if b_mape > 0:
                        red_pct = (b_mape - float(r["mape_pct"])) / b_mape * 100.0
                        model_rows[f"MAPE vs. {base_rows.iloc[0]['model']}"] = (
                            f"{red_pct:.1f}% lower error"
                        )
                if artifacts["model_artifact"].status == "ok":
                    mi: ModelArtifactInfo = artifacts["model_artifact"].data
                    model_rows["Saved artifact"] = (
                        f"`sarimax_power_demand.pkl` ({mi.size_mb:.1f} MB, saved {mi.modified_str})"
                    )
                st.table(
                    model_rows,
                    border="horizontal",
                    alt="Selected model validation error metrics and saved artifact details",
                )
            else:
                st.info("No selected model row could be determined from `model_metrics.csv`.")
        else:
            st.caption(f"Place `{FILE_SPECS['model_metrics'].relative_path}` to display selected model metrics.")

    with col_right.card(
        "Artifact readiness",
        icon=":material/database:",
        caption=f"{loaded_count} of {len(artifacts)} expected project artifacts loaded",
    ):
        status_df = build_file_status_df(artifacts)
        st.dataframe(
            status_df[["File", "Status", "Unit"]],
            hide_index=True,
            height=275,
            alt="Status of all expected CSV, JSON, and model artifacts",
        )


# ---------------------------------------------------------------------------
# Section 2: Power Demand Forecast
# ---------------------------------------------------------------------------


def render_forecast(artifacts: dict[str, LoadResult]) -> None:
    st.subheader("Power demand forecast", icon=":material/trending_up:", anchor=False)
    st.caption("Daily power demand projections (MW) for January 1–31, 2027 with 95% confidence intervals.")

    jan_df, jan_ds, source_note = get_jan_2027_dataframe(artifacts)
    if jan_df is None:
        render_missing_alert(
            artifacts,
            ("jan_forecast", "forecast_path"),
            title="January 2027 forecast data unavailable",
        )
        _render_uncertainty_card(has_ci=False, ci_avg=None, ci_first=None, ci_last=None)
        return

    if source_note:
        st.warning(source_note, icon=":material/info:")

    valid_jan = jan_df.dropna(subset=["forecast_mw"])
    avg_mw = float(valid_jan["forecast_mw"].mean()) if not valid_jan.empty else None
    high_row = valid_jan.loc[valid_jan["forecast_mw"].idxmax()] if not valid_jan.empty else None
    low_row = valid_jan.loc[valid_jan["forecast_mw"].idxmin()] if not valid_jan.empty else None

    has_ci = (
        {"lower_95_mw", "upper_95_mw"}.issubset(jan_df.columns)
        and jan_df["lower_95_mw"].notna().any()
        and jan_df["upper_95_mw"].notna().any()
    )
    ci_avg = float(jan_df["ci_width_mw"].mean()) if has_ci else None
    ci_first = float(jan_df["ci_width_mw"].dropna().iloc[0]) if has_ci and jan_df["ci_width_mw"].notna().any() else None
    ci_last = float(jan_df["ci_width_mw"].dropna().iloc[-1]) if has_ci and jan_df["ci_width_mw"].notna().any() else None

    # Forecast summary KPIs
    with st.grid(4, min_column_width=200, gap="medium"):
        st.metric(
            "Average forecast",
            fmt_mw(avg_mw),
            delta_description=f"{len(valid_jan)} forecast days (Jan 1–31, 2027)",
            icon=":material/avg_pace:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Maximum forecast",
            fmt_mw(float(high_row["forecast_mw"])) if high_row is not None else "—",
            delta_description=f"Peak on {fmt_date(high_row['date'])}" if high_row is not None else "—",
            icon=":material/arrow_upward:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Minimum forecast",
            fmt_mw(float(low_row["forecast_mw"])) if low_row is not None else "—",
            delta_description=f"Low on {fmt_date(low_row['date'])}" if low_row is not None else "—",
            icon=":material/arrow_downward:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Avg 95% CI width",
            fmt_mw(ci_avg),
            delta_description=(
                f"{ci_first:,.0f} → {ci_last:,.0f} MW across month"
                if ci_first is not None and ci_last is not None
                else "Confidence bounds not in file"
            ),
            help="Average gap between the upper and lower 95% confidence bounds.",
            icon=":material/unfold_more:",
            border=True,
            height="stretch",
        )

    st.space("small")

    bridge_available = artifacts["forecast_path"].status == "ok"
    bridge_ds: ForecastDataset | None = (
        artifacts["forecast_path"].data if bridge_available else None
    )
    hist_available = artifacts["power_demand"].status == "ok"
    spec_label = get_sarimax_spec_label(artifacts) or "SARIMAX"

    with st.card(
        "January 1–31, 2027 daily forecast",
        icon=":material/area_chart:",
        caption=f"{spec_label} point forecasts (MW) with shaded 95% confidence interval ribbon",
    ) as card:
        show_ci = card.header_extras.toggle(
            "95% CI",
            value=has_ci,
            disabled=not has_ci,
            key="forecast_show_ci",
        )
        show_bridge = card.header_extras.toggle(
            "Dec 28–31 bridge",
            value=bridge_available,
            disabled=not bridge_available,
            key="forecast_show_bridge",
        )
        show_recent = card.header_extras.toggle(
            "120d history",
            value=False,
            disabled=not hist_available,
            key="forecast_show_recent",
            help="Overlay the trailing 120 days of observed actual MW demand before Dec 28, 2026.",
        )

        recent_df: pd.DataFrame | None = None
        if show_recent and hist_available:
            hdf: pd.DataFrame = artifacts["power_demand"].data.df
            cutoff = hdf["date"].max() - pd.Timedelta(days=119)
            recent_df = hdf[hdf["date"] >= cutoff].copy()

        fig = build_forecast_fig(
            jan_df,
            bridge_df=bridge_ds.df if (show_bridge and bridge_ds is not None) else None,
            recent_history_df=recent_df,
            show_ci=show_ci,
            height=430,
        )
        st.plotly_chart(
            fig,
            config=PLOTLY_CONFIG,
            alt="Daily power demand forecast in MW for January 1 to 31, 2027 with 95% confidence intervals and peak and low markers",
        )

    # Companion row: horizon uncertainty growth + explanation
    col_chart, col_explain = st.columns([3, 2])
    with col_chart.card(
        "Uncertainty growth across horizon",
        icon=":material/signal_cellular_alt:",
        caption="Width of the 95% confidence interval (Upper − Lower) in MW",
    ):
        plot_src = (
            bridge_ds.df
            if (show_bridge and bridge_ds is not None and "ci_width_mw" in bridge_ds.df.columns)
            else jan_df
        )
        if "ci_width_mw" in plot_src.columns and plot_src["ci_width_mw"].notna().any():
            st.plotly_chart(
                build_ci_width_fig(plot_src, height=270),
                config=PLOTLY_CONFIG,
                alt="Bar chart showing the daily 95% confidence interval width in MW widening across the forecast horizon",
            )
            if has_ci:
                avg_lo = float(jan_df["lower_95_mw"].mean())
                avg_hi = float(jan_df["upper_95_mw"].mean())
                st.caption(
                    f"January 2027 mean 95% CI bounds: **{fmt_mw(avg_lo)}** to **{fmt_mw(avg_hi)}** "
                    f"(avg width **{fmt_mw(ci_avg)}**)."
                )
        else:
            st.info(
                "Lower/upper 95% confidence interval columns were not present in the forecast CSV.",
                icon=":material/info:",
            )

    with col_explain:
        _render_uncertainty_card(
            has_ci=has_ci,
            ci_avg=ci_avg,
            ci_first=ci_first,
            ci_last=ci_last,
            spec_label=spec_label,
        )

    # Daily forecast table + CSV download
    table_df = jan_df.copy()
    table_df["Day"] = table_df["date"].dt.day_name()
    display_cols = ["date", "Day", "forecast_mw"]
    col_config: dict[str, Any] = {
        "date": st.column_config.DateColumn("Date", format="MMM DD, YYYY"),
        "Day": st.column_config.TextColumn("Weekday"),
        "forecast_mw": st.column_config.NumberColumn("Forecast (MW)", format="%,.0f MW"),
    }
    if has_ci:
        display_cols.extend(["lower_95_mw", "upper_95_mw", "ci_width_mw"])
        col_config["lower_95_mw"] = st.column_config.NumberColumn("Lower 95% CI", format="%,.0f MW")
        col_config["upper_95_mw"] = st.column_config.NumberColumn("Upper 95% CI", format="%,.0f MW")
        col_config["ci_width_mw"] = st.column_config.NumberColumn("95% CI Width", format="%,.0f MW")

    with st.card(
        "Daily forecast table",
        icon=":material/table_chart:",
        caption=f"Source: {jan_ds.source_label if jan_ds else FILE_SPECS['jan_forecast'].relative_path}",
    ) as card:
        csv_bytes = table_df[display_cols].to_csv(index=False).encode("utf-8")
        card.header_extras.download_button(
            "Download CSV",
            data=csv_bytes,
            file_name="january_2027_power_demand_forecast.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.dataframe(
            table_df[display_cols],
            column_config=col_config,
            hide_index=True,
            height=420,
            alt="Daily power demand forecast table for January 1 to 31, 2027 in MW with 95% confidence bounds",
        )

    render_figure_gallery(
        (MW_FIGURES[0],),
        expander_title="Reference forecast figure from pipeline (results/figures/)",
        columns=1,
    )


def _render_uncertainty_card(
    *,
    has_ci: bool,
    ci_avg: float | None,
    ci_first: float | None,
    ci_last: float | None,
    spec_label: str = "SARIMAX",
) -> None:
    """Explain forecast uncertainty clearly for technical and non-technical readers."""
    with st.card(
        "Understanding forecast uncertainty",
        icon=":material/psychology_alt:",
        caption="How to interpret the 95% confidence interval",
    ):
        if has_ci and ci_avg is not None:
            st.markdown(
                f"Across January 2027, the **95% confidence interval** averages "
                f"**{fmt_mw(ci_avg)}** wide"
                + (
                    f" (expanding from **{fmt_mw(ci_first)}** on Jan 1 to **{fmt_mw(ci_last)}** on Jan 31)."
                    if ci_first is not None and ci_last is not None
                    else "."
                )
            )
        st.markdown(
            f"""
            - **Statistical range, not a hard cap:** Under `{spec_label}` assumptions, realized
              daily demand is expected inside the lower–upper 95% band roughly 95% of the time;
              1 in 20 days can still fall outside during sharp grid shocks.
            - **Why the interval widens so quickly:** Because the model uses **non-seasonal
              differencing (`d=1`)**, step-ahead forecast shocks accumulate across the 35-day
              path from **Dec 28, 2026 to Jan 31, 2027**, causing interval width to expand
              monotonically with horizon.
            - **External risks not directly modeled:** Sudden cold waves or heatwaves,
              unscheduled thermal/renewable outages, major festival or industrial demand shifts,
              and rapid solar/wind swings can move actual MW load away from the point estimate.
            - **Unit reminder:** Every forecast figure here is **MW** (daily peak power demand),
              never **MU** (total 24-hour energy consumed).
            """
        )


# ---------------------------------------------------------------------------
# Section 3: Model Performance
# ---------------------------------------------------------------------------


def render_model_performance(artifacts: dict[str, LoadResult]) -> None:
    st.subheader("Model performance", icon=":material/analytics:", anchor=False)
    st.caption(
        f"Head-to-head comparison of Seasonal Naive and SARIMAX on a "
        f"{EXPECTED_HOLDOUT_DAYS}-day chronological holdout."
    )

    metrics_res = artifacts["model_metrics"]
    eval_res = artifacts["eval_predictions"]
    missing_keys = tuple(
        k for k in ("model_metrics", "eval_predictions") if artifacts[k].status != "ok"
    )
    if missing_keys:
        render_missing_alert(
            artifacts,
            missing_keys,
            title="Model evaluation artifacts incomplete",
        )

    selected_model: str | None = None
    spec_label = get_sarimax_spec_label(artifacts)
    if metrics_res.status == "ok":
        mds: MetricsDataset = metrics_res.data
        selected_model = mds.selected_model
        mdf = mds.df.copy()

        if mds.mape_note:
            st.caption(f"Note: {mds.mape_note}")

        # Show dynamic error reduction vs. baseline when exactly 2+ models are present.
        sel_rows = mdf[mdf["selected"]]
        base_rows = mdf[~mdf["selected"]]
        if not sel_rows.empty and not base_rows.empty:
            sr = sel_rows.iloc[0]
            br = base_rows.iloc[0]
            with st.grid(3, min_column_width=210, gap="medium"):
                for label, col_key, fmt_fn in (
                    ("MAE reduction", "mae_mw", lambda v: fmt_mw(v, decimals=1)),
                    ("RMSE reduction", "rmse_mw", lambda v: fmt_mw(v, decimals=1)),
                    ("MAPE reduction", "mape_pct", lambda v: fmt_pct(v)),
                ):
                    sv, bv = sr[col_key], br[col_key]
                    if pd.notna(sv) and pd.notna(bv) and float(bv) > 0:
                        pct_imp = (float(bv) - float(sv)) / float(bv) * 100.0
                        st.metric(
                            f"{sr['model']} {label}",
                            f"{pct_imp:.1f}% lower",
                            delta_description=f"{fmt_fn(sv)} vs. {fmt_fn(bv)} ({br['model']})",
                            icon=":material/trending_down:",
                            border=True,
                            height="stretch",
                        )
            st.space("small")

        # Side-by-side model highlight cards (Weekly Seasonal Naive vs SARIMAX, or all rows)
        num_cards = min(max(len(mdf), 1), 4)
        with st.grid(num_cards, min_column_width=240, gap="medium"):
            for row in mdf.itertuples():
                is_sel = bool(row.selected)
                badge_label = "Selected model" if is_sel else "Baseline model"
                badge_color: Literal["green", "orange"] = "green" if is_sel else "orange"
                badge_icon = ":material/verified:" if is_sel else ":material/compare_arrows:"
                card_title = (spec_label or str(row.model)) if is_sel else str(row.model)
                with st.card(
                    card_title,
                    icon=":material/verified:" if is_sel else ":material/timeline:",
                    caption=mds.selection_basis if is_sel else "Benchmark reference",
                    elevated=is_sel,
                ):
                    st.badge(badge_label, icon=badge_icon, color=badge_color)
                    st.table(
                        {
                            "MAE": fmt_mw(row.mae_mw, decimals=1),
                            "RMSE": fmt_mw(row.rmse_mw, decimals=1),
                            "MAPE": fmt_pct(row.mape_pct),
                        },
                        border="horizontal",
                        alt=f"Validation metrics for {card_title}",
                    )

        st.space("small")

        # Separate charts by unit: MW errors vs MAPE (%)
        col_mw, col_pct = st.columns(2)
        with col_mw.card(
            "MAE & RMSE comparison (MW)",
            icon=":material/bar_chart:",
            caption="Lower values indicate smaller MW prediction error",
        ):
            st.plotly_chart(
                build_metrics_mw_fig(mdf, height=320),
                config=PLOTLY_CONFIG,
                alt="Grouped bar chart comparing MAE and RMSE in MW across Seasonal Naive and SARIMAX models",
            )
        with col_pct.card(
            "MAPE comparison (%)",
            icon=":material/percent:",
            caption="Lower percentage indicates higher relative accuracy",
        ):
            if mdf["mape_pct"].notna().any():
                st.plotly_chart(
                    build_metrics_mape_fig(mdf, height=320),
                    config=PLOTLY_CONFIG,
                    alt="Bar chart comparing validation MAPE percentages across Seasonal Naive and SARIMAX models",
                )
            else:
                st.info("MAPE column was not found in `model_metrics.csv`.")

        # Highlighted metrics table (Styler for row color only; column_config for formatting)
        display_metrics = mdf[["model", "mae_mw", "rmse_mw", "mape_pct", "selected"]].copy()
        display_metrics["Status"] = display_metrics["selected"].map(
            lambda x: "Selected" if x else "Baseline"
        )
        display_metrics = display_metrics.drop(columns=["selected"])

        def _highlight_selected(row: pd.Series) -> list[str]:
            if row["Status"] == "Selected":
                return [f"background-color: {PALETTE['selected_row']}"] * len(row)
            return [""] * len(row)

        styled_metrics = display_metrics.style.apply(_highlight_selected, axis=1)
        with st.card(
            "Validation metrics summary",
            icon=":material/table_chart:",
            caption="Selected model row highlighted in green",
        ):
            st.dataframe(
                styled_metrics,
                column_config={
                    "model": st.column_config.TextColumn("Model"),
                    "mae_mw": st.column_config.NumberColumn("MAE (MW)", format="%,.2f MW"),
                    "rmse_mw": st.column_config.NumberColumn("RMSE (MW)", format="%,.2f MW"),
                    "mape_pct": st.column_config.NumberColumn("MAPE (%)", format="%.2f%%"),
                    "Status": st.column_config.TextColumn("Selection"),
                },
                hide_index=True,
                alt="Comparison table of MAE, RMSE, and MAPE for Seasonal Naive and SARIMAX with selected model highlighted",
            )

    # Actual vs. Predicted holdout comparison
    if eval_res.status == "ok":
        eds: EvalDataset = eval_res.data
        holdout_span = (
            f"{fmt_date(eds.start_date)} – {fmt_date(eds.end_date)} ({eds.holdout_days} days)"
            if eds.start_date is not None and eds.end_date is not None
            else f"{eds.holdout_days} days"
        )
        with st.card(
            "Actual vs. predicted demand (MW)",
            icon=":material/ssid_chart:",
            caption=f"Holdout window: {holdout_span}",
        ) as card:
            has_eval_ci = bool(eds.lower_col and eds.upper_col)
            show_eval_ci = card.header_extras.toggle(
                "95% PI",
                value=has_eval_ci,
                disabled=not has_eval_ci,
                key="eval_show_ci",
            )
            st.plotly_chart(
                build_eval_comparison_fig(
                    eds,
                    selected_model=selected_model,
                    show_ci=show_eval_ci,
                    height=400,
                ),
                config=PLOTLY_CONFIG,
                alt=f"Line chart comparing actual daily power demand in MW against model predictions across the {eds.holdout_days}-day chronological holdout",
            )

        if "actual_mw" in eds.df.columns and eds.model_cols:
            with st.card(
                "Holdout prediction residuals (Actual − Predicted)",
                icon=":material/difference:",
                caption="Positive bars indicate under-forecasting; negative bars indicate over-forecasting",
            ):
                st.plotly_chart(
                    build_residuals_fig(eds, selected_model=selected_model, height=280),
                    config=PLOTLY_CONFIG,
                    alt="Grouped bar chart showing daily holdout forecast residuals in MW for each evaluated model",
                )
                # Holdout bias & tail-error diagnostics computed directly from real predictions
                diag_rows = []
                for mcol in eds.model_cols:
                    diff = eds.df["actual_mw"] - eds.df[mcol]
                    diag_rows.append(
                        {
                            "Model": mcol,
                            "Actual mean (MW)": float(eds.df["actual_mw"].mean()),
                            "Predicted mean (MW)": float(eds.df[mcol].mean()),
                            "Mean bias (Actual − Pred)": float(diff.mean()),
                            "Max abs error (MW)": float(diff.abs().max()),
                        }
                    )
                st.dataframe(
                    pd.DataFrame(diag_rows),
                    column_config={
                        "Actual mean (MW)": st.column_config.NumberColumn(format="%,.0f MW"),
                        "Predicted mean (MW)": st.column_config.NumberColumn(format="%,.0f MW"),
                        "Mean bias (Actual − Pred)": st.column_config.NumberColumn(format="%+,.0f MW"),
                        "Max abs error (MW)": st.column_config.NumberColumn(format="%,.0f MW"),
                    },
                    hide_index=True,
                    alt="Holdout residual summary showing mean actual, mean predicted, bias, and maximum absolute error in MW",
                )

    # Chronological holdout methodology card
    with st.card(
        "Validation methodology: 35-day chronological holdout",
        icon=":material/fact_check:",
        caption="Leakage-free time-series evaluation protocol",
    ):
        holdout_detail = ""
        if eval_res.status == "ok" and eval_res.data.start_date is not None:
            holdout_detail = (
                f" In the loaded predictions file, this spans **{fmt_date(eval_res.data.start_date)} "
                f"to {fmt_date(eval_res.data.end_date)}** ({eval_res.data.holdout_days} days)."
            )
        spec_note = (
            f" The selected model is **`{spec_label}`** with 3 annual Fourier harmonic pairs "
            "(`year_sin_1..3`, `year_cos_1..3`) and a linear `trend_years` exogenous term."
            if spec_label
            else ""
        )
        st.markdown(
            f"""
            Model evaluation uses a **strict 35-day chronological holdout** rather than a
            random train/test split.{holdout_detail}{spec_note}

            - **Prevents temporal leakage:** Future observations are never exposed during
              model fitting, preserving realistic operational forecasting conditions.
            - **Matches the operational forecast horizon:** The 35-day holdout length mirrors
              the full forecast path from **Dec 28, 2026 through Jan 31, 2027** (4 bridge days
              + 31 January target days).
            - **Fair baseline comparison:** Both **Weekly Seasonal Naive** and **SARIMAX** are
              scored on the exact same out-of-sample dates using **MAE (MW)**, **RMSE (MW)**,
              and **MAPE (%)**.
            """
        )

    render_figure_gallery(
        (MW_FIGURES[1],),
        expander_title="Reference evaluation figure from pipeline (results/figures/)",
        columns=1,
    )


# ---------------------------------------------------------------------------
# Section 4: Historical Analysis
# ---------------------------------------------------------------------------


def render_historical_analysis(artifacts: dict[str, LoadResult], coverage_text: str) -> None:
    st.subheader("Historical analysis", icon=":material/history:", anchor=False)
    st.caption(
        f"Multi-year demand trend, seasonality, weekday effects, and data quality · "
        f"Coverage: {coverage_text}"
    )

    hist_res = artifacts["power_demand"]
    energy_res = artifacts["energy_mu"]

    if hist_res.status != "ok":
        render_missing_alert(
            artifacts,
            ("power_demand",),
            title="Historical power demand dataset unavailable",
        )
        if energy_res.status == "ok":
            _render_separate_energy_mu_card(energy_res.data)
        return

    hds: DemandDataset = hist_res.data
    df_full = hds.df.copy()

    # Interactive range toolbar for the 5-year trend
    with st.container(horizontal=True, vertical_alignment="center"):
        range_choice = st.segmented_control(
            "Time window",
            ["All 5Y", "Last 3Y", "Last 1Y"],
            default="All 5Y",
            required=True,
            key="hist_window",
            label_visibility="collapsed",
        )
        show_ma7 = st.toggle("7-day rolling avg", value=False, key="hist_ma7")
        show_ma30 = st.toggle("30-day rolling avg", value=True, key="hist_ma30")
        has_imp_points = bool(hds.quality.imputed_count and hds.quality.imputed_count > 0)
        show_imputed = st.toggle(
            "Mark imputed dates",
            value=False,
            disabled=not has_imp_points,
            key="hist_show_imputed",
        )

    max_date = df_full["date"].max()
    if range_choice == "Last 1Y":
        df_view = df_full[df_full["date"] >= max_date - pd.Timedelta(days=364)].copy()
    elif range_choice == "Last 3Y":
        df_view = df_full[df_full["date"] >= max_date - pd.Timedelta(days=365 * 3 - 1)].copy()
    else:
        df_view = df_full

    # Five-year demand trend
    with st.card(
        "Five-year electricity demand trend (MW)",
        icon=":material/timeline:",
        caption=f"Displaying {len(df_view):,} daily records ({fmt_date(df_view['date'].min())} – {fmt_date(df_view['date'].max())})",
    ):
        st.plotly_chart(
            build_historical_trend_fig(
                df_view,
                show_ma7=show_ma7,
                show_ma30=show_ma30,
                show_imputed=show_imputed,
                height=390,
            ),
            config=PLOTLY_CONFIG,
            alt="Historical electricity power demand trend in MW with optional rolling averages and peak demand marker",
        )

    # Monthly average demand (prefer precomputed monthly summary CSV with min–max range)
    monthly_res = artifacts["monthly_demand"]
    if monthly_res.status == "ok":
        mdf_sum: pd.DataFrame = monthly_res.data.df
        partial_months = mdf_sum[mdf_sum["days_observed"].notna() & (mdf_sum["days_observed"] < 28)]
        partial_note = ""
        if not partial_months.empty:
            labels = [
                f"{r.date.strftime('%b %Y')} ({int(r.days_observed)}d)"
                for r in partial_months.itertuples()
            ]
            partial_note = f" · Partial months: {', '.join(labels)}"
        with st.card(
            "Monthly average demand (MW)",
            icon=":material/bar_chart:",
            caption=f"Monthly mean, min, and max from `monthly_power_demand_summary.csv`{partial_note}",
        ):
            st.plotly_chart(
                build_monthly_summary_fig(mdf_sum, height=360),
                config=PLOTLY_CONFIG,
                alt="Bar and range chart showing monthly average, minimum, and maximum India power demand in MW across 61 months",
            )
    else:
        with st.card(
            "Monthly average demand (MW)",
            icon=":material/bar_chart:",
            caption="Chronological monthly mean power demand across the full 5-year record",
        ):
            st.plotly_chart(
                build_monthly_avg_fig(df_full, height=340),
                config=PLOTLY_CONFIG,
                alt="Bar chart showing monthly average India power demand in MW across the five-year history",
            )

    # Monthly seasonal patterns (distribution + year×month heatmap)
    col_season, col_heat = st.columns(2)
    with col_season.card(
        "Monthly seasonal pattern (MW)",
        icon=":material/calendar_month:",
        caption="Monthly mean with interquartile (25th–75th) and min–max envelopes",
    ):
        st.plotly_chart(
            build_seasonal_profile_fig(df_full, height=350),
            config=PLOTLY_CONFIG,
            alt="Seasonal profile chart showing January through December average power demand in MW with interquartile and min-max ranges",
        )
    with col_heat.card(
        "Month × year demand heatmap (MW)",
        icon=":material/grid_on:",
        caption="Dark-to-bright electric blue scale tracks seasonal and annual growth",
    ):
        st.plotly_chart(
            build_monthly_heatmap_fig(df_full, height=350),
            config=PLOTLY_CONFIG,
            alt="Heatmap of average power demand in MW by month and year",
        )

    # Weekly demand patterns
    valid_wk = df_full.dropna(subset=["demand_mw"]).copy()
    valid_wk["is_weekend"] = valid_wk["date"].dt.day_of_week >= 5
    wkday_avg = valid_wk.loc[~valid_wk["is_weekend"], "demand_mw"].mean()
    wkend_avg = valid_wk.loc[valid_wk["is_weekend"], "demand_mw"].mean()
    wk_diff = wkday_avg - wkend_avg if pd.notna(wkday_avg) and pd.notna(wkend_avg) else None

    col_wk_chart, col_wk_stats = st.columns([3, 1])
    with col_wk_chart.card(
        "Weekly demand patterns (MW)",
        icon=":material/date_range:",
        caption="Average power demand by day of week (weekdays in blue, weekends hatched amber)",
    ):
        st.plotly_chart(
            build_weekly_pattern_fig(df_full, height=330),
            config=PLOTLY_CONFIG,
            alt="Bar chart comparing average power demand in MW from Monday through Sunday, distinguishing weekdays and weekends",
        )
    with col_wk_stats:
        with st.container(gap="small"):
            st.metric(
                "Weekday avg",
                fmt_mw(wkday_avg),
                delta_description="Mon – Fri",
                border=True,
            )
            st.metric(
                "Weekend avg",
                fmt_mw(wkend_avg),
                delta_description="Sat – Sun",
                border=True,
            )
            st.metric(
                "Weekday − Weekend",
                fmt_mw(wk_diff),
                delta_description="Average load drop",
                border=True,
            )

    # Data quality & imputation statistics
    q = hds.quality
    with st.card(
        "Data quality & imputation statistics",
        icon=":material/health_and_safety:",
        caption=f"Coverage: {coverage_text}",
    ):
        with st.grid(4, min_column_width=185, gap="medium"):
            st.metric(
                "Total observations",
                f"{q.row_count:,}",
                delta_description=f"{q.expected_calendar_days:,} expected calendar days" if q.expected_calendar_days is not None else "—",
                border=True,
                height="stretch",
            )
            st.metric(
                "Missing calendar days",
                f"{q.missing_calendar_days:,}" if q.missing_calendar_days is not None else "—",
                delta_description=f"{q.duplicate_dates:,} duplicate dates",
                border=True,
                height="stretch",
            )
            st.metric(
                "Null MW values",
                f"{q.null_value_rows:,}",
                delta_description=f"{q.invalid_date_rows:,} invalid dates",
                border=True,
                height="stretch",
            )
            st.metric(
                "Imputed records",
                f"{q.imputed_count:,}" if q.imputed_count is not None else "N/A",
                delta_description=(
                    f"{q.imputed_pct:.2f}% of records"
                    if q.imputed_pct is not None
                    else "No imputation flag column"
                ),
                border=True,
                height="stretch",
            )

        quality_list = [q]
        if energy_res.status == "ok":
            quality_list.append(energy_res.data.quality)
        render_data_quality_table(quality_list)
        if q.imputed_source:
            st.caption(
                f"Imputation source (power demand MW): {q.imputed_source} · "
                "Missing dates were filled using the same-weekday mean of the preceding "
                "and following weeks: (t − 7d + t + 7d) / 2."
            )

        if has_imp_points:
            imp_dates = (
                df_full.loc[df_full["is_imputed"].astype(bool), "date"]
                .dt.strftime("%Y-%m-%d")
                .tolist()
            )
            with st.expander(
                f"Inspect {len(imp_dates)} imputed power-demand dates",
                icon=":material/event_note:",
            ):
                st.write(", ".join(f"`{d}`" for d in imp_dates))

    # Strictly separated Energy Met (MU) panel — NEVER mixed with MW
    monthly_energy_res = artifacts["monthly_energy"]
    if energy_res.status == "ok":
        _render_separate_energy_mu_card(
            energy_res.data,
            monthly_energy_res.data if monthly_energy_res.status == "ok" else None,
        )
    elif energy_res.status == "error":
        render_missing_alert(artifacts, ("energy_mu",), title="Energy met (MU) dataset error")
    else:
        st.caption(
            f"Optional reference file `{FILE_SPECS['energy_mu'].relative_path}` (daily energy "
            "met in **MU**, separate from MW demand) is not present."
        )

    # Lazy reference PNG figure galleries grouped strictly by unit
    render_figure_gallery(
        MW_FIGURES[2:],
        expander_title="Reference power demand figures from pipeline — MW (results/figures/)",
        columns=2,
    )
    render_figure_gallery(
        MU_FIGURES,
        expander_title="Reference energy met figures from pipeline — MU, not MW (results/figures/)",
        columns=2,
    )


def _render_separate_energy_mu_card(
    eds: EnergyDataset,
    monthly_eds: MonthlyEnergyDataset | None = None,
) -> None:
    """Render daily & monthly energy consumption/met strictly labeled in MU (never MW)."""
    df_e = eds.df.dropna(subset=["energy_mu"])
    avg_mu = float(df_e["energy_mu"].mean()) if not df_e.empty else None
    max_mu = float(df_e["energy_mu"].max()) if not df_e.empty else None
    max_mu_date = (
        df_e.loc[df_e["energy_mu"].idxmax(), "date"] if not df_e.empty else None
    )
    with st.card(
        "Daily energy met (MU — separate unit)",
        icon=":material/energy_savings_leaf:",
        caption="Million Units (GWh/day energy volume). Strictly separated from MW peak power demand.",
    ):
        st.info(
            "**Unit distinction:** Energy consumption values below are in **MU (Million Units)**, "
            "representing total daily electricity volume—they are **never** plotted on MW axes or "
            "reported as MW power demand.",
            icon=":material/info:",
        )
        c1, c2 = st.columns(2)
        c1.metric("Average daily energy met", fmt_mu(avg_mu), border=True, height="stretch")
        c2.metric(
            "Maximum daily energy met",
            fmt_mu(max_mu),
            delta_description=f"Peak on {fmt_date(max_mu_date)}" if max_mu_date is not None else None,
            border=True,
            height="stretch",
        )
        st.plotly_chart(
            build_energy_mu_fig(eds.df, height=320),
            config=PLOTLY_CONFIG,
            alt="Historical daily energy met trend in Million Units (MU), strictly separated from MW power demand",
        )
        if monthly_eds is not None:
            st.plotly_chart(
                build_monthly_energy_fig(monthly_eds.df, height=280),
                config=PLOTLY_CONFIG,
                alt="Monthly average daily energy met in Million Units (MU) with monthly total in tooltip, strictly separate from MW demand",
            )


# ---------------------------------------------------------------------------
# App entry point (top-level direct script per Streamlit best practices)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=":material/bolt:",
    layout="wide",
    initial_sidebar_state="expanded",
)

artifacts = load_all_artifacts()
coverage_text = get_coverage_text(artifacts)
render_sidebar(artifacts, coverage_text)

# Header bar with title, coverage subtitle, and compact data-status popove
with st.container(horizontal=True, vertical_alignment="center"):
    st.title(PAGE_TITLE, icon=":material/bolt:", anchor=False)
    with st.popover("Data status", icon=":material/database:", size="medium"):
        loaded_n = sum(1 for r in artifacts.values() if r.status == "ok")
        st.markdown(f"**{loaded_n} / {len(artifacts)}** expected artifacts loaded from disk.")
        st.dataframe(
            build_file_status_df(artifacts),
            hide_index=True,
            alt="Inventory of expected CSV and JSON files with load status",
        )

st.caption(
    f"Historical coverage: {coverage_text} · Forecast target: Jan 1–31, 2027 · "
    "All power demand values shown in **MW** (comma-formatted)"
)

# Section navigation bound to URL query param for shareable section links
active_section = st.segmented_control(
    "Dashboard section",
    options=list(SECTIONS),
    default=SECTIONS[0],
    required=True,
    format_func=lambda s: f"{SECTION_ICONS[s]} {s}",
    key="section",
    bind="query-params",
    label_visibility="collapsed",
)

st.space("small")

if active_section == "Overview":
    render_overview(artifacts, coverage_text)
elif active_section == "Power Demand Forecast":
    render_forecast(artifacts)
elif active_section == "Model Performance":
    render_model_performance(artifacts)
elif active_section == "Historical Analysis":
    render_historical_analysis(artifacts, coverage_text)

render_footer(coverage_text)
