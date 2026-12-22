# -*- coding: utf-8 -*-
"""
Automated Data Analysis & Visualization Platform
=================================================
A dynamic Streamlit application that lets a user upload any CSV / Excel
dataset and then clean, explore, visualize, preprocess and export it.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Code layout (top to bottom):
    1.  Imports & page configuration
    2.  Generic helpers (column detection, formatting)
    3.  Dataset loading & validation
    4.  Data quality report
    5.  Data cleaning functions
    6.  EDA functions
    7.  Preprocessing functions
    8.  Export functions (CSV, Excel, Markdown, PDF, charts)
    9.  Streamlit pages (7 sections)
    10. Main entry point
"""

# =============================================================================
# 1. IMPORTS & PAGE CONFIGURATION
# =============================================================================
import io
import warnings
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

st.set_page_config(
    page_title="Data Analysis Platform",
    page_icon="📊",
    layout="wide",
)

# Constants
MAX_SCATTER_POINTS = 20000
HISTORY_LIMIT = 10  # number of cleaning steps that can be undone
PLACEHOLDER_TOKENS = ["missing", "unknown", "unknown_category", "n/a", "na",
                      "null", "none", "nan", "-", "?", ""]
PAGES = [
    "Dashboard",
    "Data Explorer",
    "Data Cleaning",
    "Exploratory Data Analysis",
    "Visualization",
    "Data Preprocessing",
    "Export & Download",
]


# =============================================================================
# 2. GENERIC HELPERS
# =============================================================================
def now():
    """Current time as a short string (used in operation logs)."""
    return datetime.now().strftime("%H:%M:%S")


def to_num(series):
    """Convert a series to float safely (invalid values become NaN)."""
    return pd.to_numeric(series, errors="coerce").astype("float64")


def split_columns(df):
    """Detect numeric, categorical and datetime columns automatically."""
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    categorical = [c for c in df.columns if c not in numeric and c not in datetime_cols]
    return numeric, categorical, datetime_cols


def is_identifier(series, name=""):
    """Heuristic: does this column look like an ID (should not be scaled/encoded)?"""
    n = series.notna().sum()
    if n < 10:
        return False
    ratio = series.nunique(dropna=True) / n
    name_hint = str(name).lower().replace(" ", "_")
    name_hint = name_hint == "id" or name_hint.endswith("_id") or name_hint.endswith("id")
    is_int_like = pd.api.types.is_integer_dtype(series) or is_text_dtype(series)
    if name_hint and ratio > 0.9:
        return True
    return bool(ratio >= 0.999 and is_int_like)


def low_cardinality_columns(df, cols, limit=30):
    """Columns with a small number of distinct values (good for grouping/colour)."""
    return [c for c in cols if df[c].nunique(dropna=True) <= limit]


def is_text_dtype(series):
    """True for text columns in both older pandas (object) and pandas 3 (str)."""
    return series.dtype == object or pd.api.types.is_string_dtype(series)


def safe_df(df):
    """Make a dataframe safe to display (mixed-type object columns -> text)."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object and out[c].map(type).nunique() > 1:
            out[c] = out[c].where(out[c].isna(), out[c].astype(str))
    return out


def show_df(df, **kwargs):
    """Display a dataframe safely."""
    st.dataframe(safe_df(df), **kwargs)


def flash(message, kind="success"):
    """Store a message to show after the next rerun."""
    st.session_state.flash.append((kind, message))


def show_flash():
    """Display and clear queued messages."""
    for kind, message in st.session_state.flash:
        getattr(st, kind)(message)
    st.session_state.flash = []


def column_summary(df):
    """One row per column: type, kind, missing and unique counts."""
    numeric, _, dts = split_columns(df)
    rows = []
    for c in df.columns:
        kind = "Numerical" if c in numeric else ("Datetime" if c in dts else "Categorical")
        miss = int(df[c].isna().sum())
        rows.append({
            "Column": c,
            "Data Type": str(df[c].dtype),
            "Kind": kind,
            "Non-Null": int(df[c].notna().sum()),
            "Missing": miss,
            "Missing %": round(miss / len(df) * 100, 2) if len(df) else 0.0,
            "Unique": int(df[c].nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


def missing_table(df):
    """Missing count and percentage for each column."""
    t = column_summary(df)[["Column", "Data Type", "Missing", "Missing %"]]
    return t.sort_values("Missing", ascending=False).reset_index(drop=True)


# =============================================================================
# 3. DATASET LOADING & VALIDATION
# =============================================================================
def excel_sheet_names(data):
    """Return the sheet names of an Excel file (bytes)."""
    return pd.ExcelFile(io.BytesIO(data)).sheet_names


def read_dataset(data, filename, sheet=None):
    """Read CSV or Excel bytes into a dataframe; raises ValueError on problems."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(data), sheet_name=sheet if sheet is not None else 0)
    elif name.endswith(".csv"):
        df = None
        last_error = None
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(data), encoding=encoding)
                if df.shape[1] == 1:  # maybe a different separator
                    df = pd.read_csv(io.BytesIO(data), encoding=encoding,
                                     sep=None, engine="python")
                break
            except UnicodeDecodeError as err:
                last_error = err
        if df is None:
            raise ValueError(f"Could not decode the CSV file: {last_error}")
    else:
        raise ValueError("Unsupported file type. Please upload CSV, XLSX or XLS.")

    if df.empty or df.shape[1] == 0:
        raise ValueError("The file contains no data.")
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("The file contains duplicated column names; please fix them first.")
    return df


# =============================================================================
# 4. DATA QUALITY REPORT
# =============================================================================
def iqr_bounds(series, k=1.5):
    """Lower/upper fences of the IQR method."""
    s = to_num(series).dropna()
    if s.empty:
        return np.nan, np.nan
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def outlier_table(df, cols, k=1.5):
    """Count IQR outliers for each numeric column."""
    rows = []
    for c in cols:
        s = to_num(df[c])
        low, high = iqr_bounds(s, k)
        if np.isnan(low):
            continue
        n_out = int(((s < low) | (s > high)).sum())
        rows.append({"Column": c, "Lower Bound": round(low, 4), "Upper Bound": round(high, 4),
                     "Outliers": n_out,
                     "Outliers %": round(n_out / max(s.notna().sum(), 1) * 100, 2)})
    return pd.DataFrame(rows)


def quality_report(df):
    """Automatic data-quality report with a simple 0-100 score."""
    numeric, categorical, _ = split_columns(df)
    cells = df.shape[0] * df.shape[1]
    missing = int(df.isna().sum().sum())
    missing_pct = missing / cells * 100 if cells else 0
    dups = int(df.duplicated().sum())
    dup_pct = dups / len(df) * 100 if len(df) else 0
    constant = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    id_like = [c for c in df.columns if is_identifier(df[c], c)]
    high_card = [c for c in categorical if df[c].nunique() > 50 and c not in id_like]
    out_tab = outlier_table(df, numeric)
    outliers = int(out_tab["Outliers"].sum()) if not out_tab.empty else 0

    penalty = min(40, missing_pct * 2) + min(20, dup_pct * 2) + min(15, len(constant) * 5)
    issues = []
    if missing:
        issues.append(f"{missing:,} missing cells ({missing_pct:.2f}%).")
    if dups:
        issues.append(f"{dups:,} duplicate rows ({dup_pct:.2f}%).")
    if constant:
        issues.append(f"Constant columns (no information): {', '.join(constant)}.")
    if id_like:
        issues.append(f"Identifier-like columns (excluded from scaling by default): {', '.join(id_like)}.")
    if high_card:
        issues.append(f"High-cardinality text columns (>50 unique values): {', '.join(high_card)}.")
    if outliers:
        issues.append(f"{outliers:,} IQR outliers across numeric columns.")
    return {
        "rows": len(df), "cols": df.shape[1], "numeric": len(numeric),
        "categorical": len(categorical), "missing": missing, "missing_pct": missing_pct,
        "duplicates": dups, "constant": constant, "id_like": id_like,
        "outliers": outliers, "score": round(max(0, 100 - penalty), 1), "issues": issues,
    }


# =============================================================================
# 5. DATA CLEANING FUNCTIONS (each returns a NEW dataframe + a message)
# =============================================================================
def handle_missing(df, cols, strategy):
    """Fill or drop missing values in the chosen columns."""
    out = df.copy()
    before = int(out[cols].isna().sum().sum())
    skipped = []
    if strategy == "Drop Missing Values":
        out = out.dropna(subset=cols)
        return out, f"Dropped {len(df) - len(out)} rows with missing values in {len(cols)} column(s)."
    for c in cols:
        if strategy in ("Mean", "Median"):
            if not pd.api.types.is_numeric_dtype(out[c]):
                skipped.append(c)
                continue
            value = out[c].mean() if strategy == "Mean" else out[c].median()
        else:  # Mode
            modes = out[c].mode(dropna=True)
            if modes.empty:
                skipped.append(c)
                continue
            value = modes.iloc[0]
        if pd.isna(value):  # e.g. a column that is entirely missing has no mean/median
            skipped.append(c)
            continue
        if pd.api.types.is_integer_dtype(out[c]) and strategy != "Mode":
            value = round(value)
        out[c] = out[c].fillna(value)
    after = int(out[cols].isna().sum().sum())
    msg = f"Missing values ({strategy}): filled {before - after} cell(s)."
    if skipped:
        msg += f" Skipped (not applicable): {', '.join(skipped)}."
    return out, msg


def drop_missing_columns(df):
    """Drop every column that contains at least one missing value."""
    counts = df.isna().sum()
    to_drop = counts[counts > 0].index.tolist()
    if not to_drop:
        raise ValueError("No columns contain missing values.")
    if len(to_drop) == len(df.columns):
        raise ValueError("Every column contains missing values; dropping them all would leave an empty dataset.")
    out = df.drop(columns=to_drop)
    return out, f"Dropped {len(to_drop)} column(s) containing missing values: {', '.join(to_drop)}."


def parse_custom_value(series, text):
    """Convert the text typed by the user to a value suitable for this column's type.
    Raises ValueError with a readable message when the value does not fit."""
    text = str(text).strip()
    if text == "":
        raise ValueError("the replacement value is empty")
    if pd.api.types.is_bool_dtype(series):
        mapping = {"true": True, "yes": True, "y": True, "1": True,
                   "false": False, "no": False, "n": False, "0": False}
        if text.lower() not in mapping:
            raise ValueError(f"'{text}' is not a valid Boolean (use True/False, Yes/No or 1/0)")
        return mapping[text.lower()]
    if pd.api.types.is_integer_dtype(series):
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"'{text}' is not a valid whole number")
        if not number.is_integer():
            raise ValueError(f"'{text}' has decimals but the column is an integer column")
        return int(number)
    if pd.api.types.is_numeric_dtype(series):
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"'{text}' is not a valid number")
        if not np.isfinite(number):
            raise ValueError(f"'{text}' is not a finite number")
        return number
    if pd.api.types.is_datetime64_any_dtype(series):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return pd.to_datetime(text)
        except Exception:
            raise ValueError(f"'{text}' is not a valid date")
    return text  # text / category columns accept any non-empty value


def impute_custom_value(df, cols, text):
    """Fill missing values of the selected columns with a custom value.
    All columns are validated first, so nothing changes if any column is invalid."""
    values, errors = {}, []
    for c in cols:
        try:
            values[c] = parse_custom_value(df[c], text)
        except ValueError as err:
            errors.append(f"'{c}' ({df[c].dtype}): {err}")
    if errors:
        raise ValueError("Invalid value for " + "; ".join(errors))
    out = df.copy()
    filled = 0
    for c in cols:
        n = int(out[c].isna().sum())
        if isinstance(out[c].dtype, pd.CategoricalDtype) and values[c] not in out[c].cat.categories:
            out[c] = out[c].cat.add_categories([values[c]])
        out[c] = out[c].fillna(values[c])
        filled += n
    return out, f"Custom value imputation: filled {filled} missing cell(s) in {len(cols)} column(s) with '{text.strip()}'."


def remove_duplicates(df, subset=None, keep="first"):
    """Drop duplicate rows."""
    out = df.drop_duplicates(subset=subset or None, keep=keep)
    return out, f"Removed {len(df) - len(out)} duplicate row(s)."


def convert_dtype(df, col, target, strict=False, allow_loss=False):
    """Convert one column to another type. Raises ValueError when impossible, or when
    more than 50% of the existing values would become missing (unless allow_loss is True)."""
    s = df[col]
    out = df.copy()
    if target in ("Integer", "Float"):
        conv = pd.to_numeric(s, errors="raise" if strict else "coerce")
        if target == "Integer":
            if not (conv.dropna() % 1 == 0).all():
                raise ValueError("Column has decimal values; convert to Float instead.")
            conv = conv.astype("Int64")
        else:
            conv = conv.astype("float64")
    elif target == "String (text)":
        conv = s.astype(object).where(s.isna(), s.astype(str))
    elif target == "Category":
        conv = s.astype("category")
    elif target == "Datetime":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            conv = pd.to_datetime(s, errors="raise" if strict else "coerce")
    elif target == "Boolean":
        mapping = {"true": True, "false": False, "yes": True, "no": False, "y": True,
                   "n": False, "t": True, "f": False, "1": True, "0": False}
        conv = s.astype(str).str.strip().str.lower().map(mapping)
        conv = conv.where(s.notna())
        if strict and (conv.isna() & s.notna()).any():
            raise ValueError("Some values cannot be interpreted as Boolean.")
        conv = conv.astype("boolean")
    else:
        raise ValueError("Unknown target type.")
    new_missing = int(conv.isna().sum() - s.isna().sum())
    non_null = int(s.notna().sum())
    if (not allow_loss and non_null > 0 and new_missing / non_null > 0.5
            and target in ("Integer", "Float", "Datetime", "Boolean")):
        raise ValueError(
            f"converting '{col}' to {target} would turn {new_missing:,} of {non_null:,} values "
            f"({new_missing / non_null:.0%}) into missing values, so it was cancelled. "
            "Tick 'Allow conversion even if more than 50% of values become missing' to force it.")
    out[col] = conv
    msg = f"Converted '{col}' to {target}."
    if new_missing > 0:
        msg += f" {new_missing} invalid value(s) became missing."
    return out, msg


def suggest_conversions(df):
    """Automatic data-type detection: suggest better types for text columns."""
    suggestions = []
    for c in df.columns:
        s = df[c]
        if not is_text_dtype(s):
            continue
        sample = s.dropna().astype(str).head(500)
        if sample.empty:
            continue
        if pd.to_numeric(sample, errors="coerce").notna().mean() >= 0.9:
            suggestions.append({"Column": c, "Current": str(s.dtype), "Suggested": "Float"})
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, errors="coerce")
        if parsed.notna().mean() >= 0.9:
            suggestions.append({"Column": c, "Current": str(s.dtype), "Suggested": "Datetime"})
    return pd.DataFrame(suggestions)


def handle_outliers(df, cols, k, action):
    """Apply an outlier-handling action using the IQR method."""
    out = df.copy()
    masks = {}
    for c in cols:
        if not pd.api.types.is_numeric_dtype(out[c]):
            continue  # IQR only applies to numerical columns
        s = to_num(out[c])
        low, high = iqr_bounds(s, k)
        if np.isnan(low):
            continue
        masks[c] = (s < low) | (s > high)
    total = int(sum(m.sum() for m in masks.values()))
    if action == "Remove rows":
        any_mask = pd.concat(masks.values(), axis=1).any(axis=1) if masks else pd.Series(False, index=out.index)
        out = out[~any_mask]
        return out, f"Removed {len(df) - len(out)} row(s) containing IQR outliers."
    for c, mask in masks.items():
        low, high = iqr_bounds(out[c], k)
        s = to_num(out[c])
        if action == "Cap (winsorize)":
            new = s.clip(low, high)  # clipping keeps existing NaN and never creates new ones
            if pd.api.types.is_integer_dtype(out[c]):
                new = new.round().astype("Int64") if str(out[c].dtype) == "Int64" else new.round().astype(out[c].dtype)
        elif action == "Replace with median":
            new = s.where(~mask, s.median())
        else:  # Replace with NaN
            new = s.where(~mask, np.nan)
        out[c] = new.astype(out[c].dtype) if pd.api.types.is_integer_dtype(out[c]) and action != "Replace with NaN" and new.notna().all() else new
    return out, f"Outliers handled ({action}): {total} value(s) affected."


def standardize_text(df, cols, case, placeholders_to_nan):
    """Strip spaces, unify case and turn placeholder words into real missing values."""
    out = df.copy()
    for c in cols:
        s = out[c].astype(object).where(out[c].isna(), out[c].astype(str).str.strip())
        if case == "Title Case":
            s = s.where(s.isna(), s.astype(str).str.title())
        elif case == "lowercase":
            s = s.where(s.isna(), s.astype(str).str.lower())
        elif case == "UPPERCASE":
            s = s.where(s.isna(), s.astype(str).str.upper())
        if placeholders_to_nan:
            is_placeholder = s.astype(str).str.strip().str.lower().isin(PLACEHOLDER_TOKENS) & s.notna()
            s = s.mask(is_placeholder, np.nan)
        out[c] = s
    return out, f"Standardized text in {len(cols)} column(s)."


def numbers_from_text(df, cols):
    """Remove stray characters from numeric-looking text and convert to numbers."""
    out = df.copy()
    for c in cols:
        cleaned = out[c].astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
        out[c] = pd.to_numeric(cleaned.replace("", np.nan), errors="coerce")
    return out, f"Extracted numbers from text in {len(cols)} column(s)."


# =============================================================================
# 6. EDA FUNCTIONS
# =============================================================================
def numeric_stats(df, cols):
    """Mean, median, mode, std, min, max (+ quartiles, skew) for numeric columns."""
    rows = []
    for c in cols:
        s = to_num(df[c]).dropna()
        mode = s.mode()
        rows.append({
            "Column": c, "Count": len(s), "Mean": s.mean(), "Median": s.median(),
            "Mode": mode.iloc[0] if len(mode) else np.nan, "Std Dev": s.std(),
            "Min": s.min(), "Q1": s.quantile(0.25), "Q3": s.quantile(0.75),
            "Max": s.max(), "Skewness": s.skew(),
        })
    return pd.DataFrame(rows).round(4)


def categorical_stats(df, cols):
    """Count, unique values and mode for categorical columns."""
    rows = []
    for c in cols:
        s = df[c].dropna()
        vc = s.astype(str).value_counts()
        rows.append({
            "Column": c, "Count": len(s), "Unique": s.nunique(),
            "Mode": vc.index[0] if len(vc) else None,
            "Mode Frequency": int(vc.iloc[0]) if len(vc) else 0,
            "Mode %": round(vc.iloc[0] / len(s) * 100, 2) if len(vc) else 0,
        })
    return pd.DataFrame(rows)


def frequency_table(series, bins=None):
    """Frequency distribution of a column (binned when numeric and bins given)."""
    s = series.dropna()
    if bins and pd.api.types.is_numeric_dtype(s):
        s = pd.cut(to_num(s), bins=bins).astype(str)
    vc = s.astype(str).value_counts().reset_index()
    vc.columns = ["Value", "Frequency"]
    vc["Percent"] = (vc["Frequency"] / vc["Frequency"].sum() * 100).round(2)
    vc["Cumulative %"] = vc["Percent"].cumsum().round(2)
    return vc


def top_correlations(corr, n=10):
    """Strongest pairs from a correlation matrix."""
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            value = corr.iloc[i, j]
            if pd.notna(value):
                pairs.append((cols[i], cols[j], round(float(value), 4)))
    out = pd.DataFrame(pairs, columns=["Column A", "Column B", "Correlation"])
    if out.empty:
        return out
    return out.reindex(out["Correlation"].abs().sort_values(ascending=False).index).head(n).reset_index(drop=True)


def cramers_v(a, b):
    """Association strength between two categorical columns (0..1)."""
    table = pd.crosstab(a, b)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan
    observed = table.values.astype(float)
    expected = observed.sum(1, keepdims=True) @ observed.sum(0, keepdims=True) / observed.sum()
    chi2 = ((observed - expected) ** 2 / expected).sum()
    n = observed.sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


# =============================================================================
# 7. PREPROCESSING FUNCTIONS
# =============================================================================
def label_encode(df, cols, replace):
    """Label-encode columns. Returns new df, message and mappings."""
    out = df.copy()
    maps = {}
    for c in cols:
        mask = out[c].notna()
        enc = LabelEncoder()
        values = pd.Series(pd.NA, index=out.index, dtype="Int64")
        values[mask] = enc.fit_transform(out.loc[mask, c].astype(str))
        maps[c] = {str(cls): int(i) for i, cls in enumerate(enc.classes_)}
        out[c if replace else f"{c}_label"] = values
    return out, f"Label encoded {len(cols)} column(s).", maps


def one_hot_encode(df, cols, drop_first):
    """One-hot encode columns (missing values get all-zero rows)."""
    out = pd.get_dummies(df, columns=cols, drop_first=drop_first, dtype=int)
    return out, f"One-hot encoded {len(cols)} column(s) -> {out.shape[1] - df.shape[1] + len(cols)} new columns."


def scale_columns(df, cols, method, replace):
    """Apply StandardScaler or MinMaxScaler to numeric columns."""
    out = df.copy()
    valid, skipped = [], []
    for c in cols:
        values = to_num(out[c])
        if values.notna().sum() == 0:
            skipped.append(f"{c} (all values missing)")
        elif values.nunique() <= 1:
            skipped.append(f"{c} (constant column)")
        else:
            valid.append(c)
    if not valid:
        raise ValueError("No column could be scaled. Skipped: " + "; ".join(skipped) + ".")
    scaler = StandardScaler() if method == "StandardScaler" else MinMaxScaler()
    scaled = scaler.fit_transform(out[valid].apply(to_num))
    for i, c in enumerate(valid):
        out[c if replace else f"{c}_scaled"] = scaled[:, i]
    msg = f"{method} applied to {len(valid)} column(s)."
    if skipped:
        msg += " Skipped: " + "; ".join(skipped) + "."
    return out, msg


# =============================================================================
# 8. EXPORT FUNCTIONS
# =============================================================================
def df_to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def df_to_excel_bytes(sheets):
    """Write {sheet_name: dataframe} to an in-memory .xlsx file."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
    return buffer.getvalue()


def fig_to_html_bytes(fig):
    return fig.to_html(include_plotlyjs="cdn").encode("utf-8")


def fig_to_png_bytes(fig):
    """PNG export needs the optional 'kaleido' package; returns None if unavailable."""
    try:
        return fig.to_image(format="png", width=1000, height=560, scale=1)
    except Exception:
        return None


def build_markdown_report(orig, clean, processed, clean_log, prep_log, figs, extra_tables):
    """Plain-text analysis report using the real results of the session."""
    q = quality_report(clean)
    numeric, categorical, _ = split_columns(clean)
    lines = [
        "# Data Analysis Report",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        "",
        "## 1. Dataset Overview",
        f"- Original: {orig.shape[0]:,} rows x {orig.shape[1]} columns",
        f"- Cleaned: {clean.shape[0]:,} rows x {clean.shape[1]} columns",
        f"- Numerical columns ({len(numeric)}): {', '.join(numeric) or '-'}",
        f"- Categorical columns ({len(categorical)}): {', '.join(categorical) or '-'}",
        "",
        "## 2. Data Quality (cleaned data)",
        f"- Quality score: {q['score']}/100",
        f"- Missing cells: {q['missing']:,} ({q['missing_pct']:.2f}%)",
        f"- Duplicate rows: {q['duplicates']:,}",
        f"- IQR outliers: {q['outliers']:,}",
    ]
    lines += [f"- Issue: {i}" for i in q["issues"]]
    lines += ["", "## 3. Column Summary", column_summary(clean).to_markdown(index=False), ""]
    if numeric:
        lines += ["## 4. Descriptive Statistics (numerical)",
                  numeric_stats(clean, numeric).to_markdown(index=False), ""]
    if categorical:
        lines += ["## 5. Categorical Summary",
                  categorical_stats(clean, categorical[:30]).to_markdown(index=False), ""]
    if len(numeric) >= 2:
        top = top_correlations(clean[numeric].corr(), 10)
        if not top.empty:
            lines += ["## 6. Strongest Correlations (Pearson)", top.to_markdown(index=False), ""]
    for title, table in extra_tables.items():
        lines += [f"## Saved analysis: {title}", table.head(50).to_markdown(index=False), ""]
    lines += ["## Cleaning Operations"] + ([f"- {x}" for x in clean_log] or ["- None applied."])
    lines += ["", "## Preprocessing Operations"] + ([f"- {x}" for x in prep_log] or ["- None applied."])
    if processed is not None:
        lines.append(f"- Preprocessed dataset: {processed.shape[0]:,} rows x {processed.shape[1]} columns")
    lines += ["", "## Saved Visualizations"] + ([f"- {t}" for t in figs] or ["- None saved."])
    return "\n".join(lines)


def build_pdf_report(orig, clean, processed, clean_log, prep_log, figs, extra_tables):
    """PDF report built with reportlab. Charts are embedded when kaleido is installed."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape

    styles = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=styles["BodyText"], fontSize=7, leading=8)
    story = []

    def h(text):
        story.append(Spacer(1, 8))
        story.append(Paragraph(escape(text), styles["Heading2"]))

    def p(text):
        story.append(Paragraph(escape(str(text)), styles["BodyText"]))

    def table(frame, max_rows=40, max_cols=9):
        frame = frame.iloc[:max_rows, :max_cols]
        def fmt(v):
            if isinstance(v, (float, np.floating)):
                return "" if pd.isna(v) else f"{v:.3f}"
            return escape(str(v))[:28]
        data = [[Paragraph(escape(str(c))[:28], small) for c in frame.columns]]
        data += [[Paragraph(fmt(v), small) for v in row] for row in frame.itertuples(index=False)]
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7f5")),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(t)

    q = quality_report(clean)
    numeric, categorical, _ = split_columns(clean)
    story.append(Paragraph("Data Analysis Report", styles["Title"]))
    p(f"Generated: {datetime.now():%Y-%m-%d %H:%M}")

    h("1. Dataset Overview")
    p(f"Original: {orig.shape[0]:,} rows x {orig.shape[1]} columns. "
      f"Cleaned: {clean.shape[0]:,} rows x {clean.shape[1]} columns.")
    p(f"Numerical columns ({len(numeric)}): {', '.join(numeric) or '-'}")
    p(f"Categorical columns ({len(categorical)}): {', '.join(categorical) or '-'}")

    h("2. Data Quality (cleaned data)")
    p(f"Quality score: {q['score']}/100. Missing cells: {q['missing']:,} ({q['missing_pct']:.2f}%). "
      f"Duplicate rows: {q['duplicates']:,}. IQR outliers: {q['outliers']:,}.")
    for issue in q["issues"]:
        p("- " + issue)

    h("3. Column Summary")
    table(column_summary(clean), max_rows=60)
    if numeric:
        h("4. Descriptive Statistics (numerical)")
        table(numeric_stats(clean, numeric), max_rows=40, max_cols=11)
    if categorical:
        h("5. Categorical Summary")
        table(categorical_stats(clean, categorical[:30]))
    if len(numeric) >= 2:
        top = top_correlations(clean[numeric].corr(), 10)
        if not top.empty:
            h("6. Strongest Correlations (Pearson)")
            table(top)
    for title, tab in extra_tables.items():
        h(f"Saved analysis: {title}")
        table(tab)

    h("Cleaning Operations")
    for x in clean_log or ["None applied."]:
        p("- " + x)
    h("Preprocessing Operations")
    for x in prep_log or ["None applied."]:
        p("- " + x)
    if processed is not None:
        p(f"Preprocessed dataset: {processed.shape[0]:,} rows x {processed.shape[1]} columns.")

    h("Saved Visualizations")
    if not figs:
        p("None saved.")
    for title, fig in figs.items():
        png = fig_to_png_bytes(fig)
        p(title)
        if png:
            story.append(Image(io.BytesIO(png), width=16 * cm, height=16 * cm * 560 / 1000))
        else:
            p("(Chart image not embedded: install 'kaleido' to enable PNG export.)")

    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                      topMargin=1.5 * cm, bottomMargin=1.5 * cm).build(story)
    return buffer.getvalue()


# =============================================================================
# 9. STREAMLIT PAGES
# =============================================================================
def init_state():
    """Create all session-state keys once."""
    defaults = {
        "orig": None, "clean": None, "processed": None, "sig": None,
        "clean_log": [], "prep_log": [], "figs": {}, "flash": [], "clean_history": [],
        "encoding_maps": {}, "extra_tables": {}, "report_md": None,
        "report_pdf": None, "excel_bytes": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_new_dataset(df, sig):
    """Reset the whole session for a freshly uploaded dataset."""
    st.session_state.orig = df
    st.session_state.clean = df.copy()
    st.session_state.processed = None
    st.session_state.sig = sig
    for key in ("clean_log", "prep_log", "clean_history"):
        st.session_state[key] = []
    st.session_state.figs = {}
    st.session_state.extra_tables = {}
    st.session_state.encoding_maps = {}
    st.session_state.report_md = st.session_state.report_pdf = st.session_state.excel_bytes = None


def active_df():
    """Dataset chosen in the sidebar for Explorer / EDA / Visualization."""
    source = st.session_state.get("source", "Cleaned")
    if source == "Original":
        return st.session_state.orig
    if source == "Preprocessed" and st.session_state.processed is not None:
        return st.session_state.processed
    return st.session_state.clean


def apply_clean(new_df, message):
    """Store a cleaned dataframe, log the operation and refresh the page."""
    # Keep a snapshot so the last cleaning steps can be undone (limited to save memory).
    st.session_state.clean_history.append((st.session_state.clean, list(st.session_state.clean_log)))
    del st.session_state.clean_history[:-HISTORY_LIMIT]
    st.session_state.clean = new_df.reset_index(drop=True)
    st.session_state.clean_log.append(f"{now()} - {message}")
    if st.session_state.processed is not None:
        st.session_state.processed = None
        st.session_state.prep_log = []
        flash("Preprocessed data was reset because the cleaned data changed.", "warning")
    flash(message, "success")
    st.rerun()


# ---------------------------------------------------------------- Dashboard
def page_dashboard():
    st.header("📊 Dashboard")
    show_flash()
    df = active_df()
    q = quality_report(df)
    st.caption(f"Showing: **{st.session_state.get('source', 'Cleaned')}** data")

    c = st.columns(6)
    c[0].metric("Rows", f"{q['rows']:,}")
    c[1].metric("Columns", q["cols"])
    c[2].metric("Numerical", q["numeric"])
    c[3].metric("Categorical", q["categorical"])
    c[4].metric("Missing cells", f"{q['missing']:,}")
    c[5].metric("Duplicate rows", f"{q['duplicates']:,}")

    st.subheader("Automatic Data Quality Report")
    left, right = st.columns([1, 2])
    left.metric("Quality score", f"{q['score']} / 100")
    left.progress(int(q["score"]))
    left.caption("Score = 100 minus penalties for missing cells, duplicate rows and constant columns.")
    with right:
        if q["issues"]:
            for issue in q["issues"]:
                st.warning(issue)
        else:
            st.success("No data-quality issues detected.")

    col1, col2 = st.columns(2)
    with col1:
        types = pd.DataFrame({"Kind": ["Numerical", "Categorical"],
                              "Columns": [q["numeric"], q["categorical"]]})
        types = types[types["Columns"] > 0]
        st.plotly_chart(px.pie(types, names="Kind", values="Columns", title="Column types"))
    with col2:
        miss = missing_table(df)
        miss = miss[miss["Missing"] > 0]
        n_missing_cols = len(miss)
        miss = miss.head(15)
        if miss.empty:
            st.info("No missing values in this dataset.")
        else:
            st.plotly_chart(px.bar(miss, x="Column", y="Missing", title=(f"Missing values per column ({n_missing_cols} column(s) affected)" if n_missing_cols <= 15 else f"Missing values per column (top 15 of {n_missing_cols})")))

    st.subheader("Original vs Cleaned")
    o, cl = st.session_state.orig, st.session_state.clean
    comp = pd.DataFrame({
        "Dataset": ["Original", "Cleaned"],
        "Rows": [len(o), len(cl)], "Columns": [o.shape[1], cl.shape[1]],
        "Missing cells": [int(o.isna().sum().sum()), int(cl.isna().sum().sum())],
        "Duplicate rows": [int(o.duplicated().sum()), int(cl.duplicated().sum())],
    })
    show_df(comp, hide_index=True)

    if st.session_state.clean_log or st.session_state.prep_log:
        with st.expander("Operation log"):
            for x in st.session_state.clean_log:
                st.write("🧹 " + x)
            for x in st.session_state.prep_log:
                st.write("⚙️ " + x)


# ------------------------------------------------------------ Data Explorer
def build_filter_mask(df):
    """Advanced interactive filtering widgets -> boolean mask."""
    numeric, categorical, dts = split_columns(df)
    chosen = st.multiselect("Columns to filter on", list(df.columns), key="flt_cols")
    mask = pd.Series(True, index=df.index)
    include_na = st.checkbox("Keep rows with missing values in filtered columns", True, key="flt_na")
    for c in chosen:
        s = df[c]
        if c in numeric:
            vals = to_num(s).dropna()
            if vals.empty or vals.min() == vals.max():
                st.info(f"'{c}' has no range to filter.")
                continue
            integer = pd.api.types.is_integer_dtype(s)
            lo, hi = (int(vals.min()), int(vals.max())) if integer else (float(vals.min()), float(vals.max()))
            lo, hi = sorted((lo, hi))  # the slider range must always be ascending
            a, b = st.slider(c, lo, hi, (lo, hi), key=f"flt_{c}")
            m = to_num(s).between(a, b)
        elif c in dts:
            vals = s.dropna()
            if vals.empty:
                continue
            a, b = st.date_input(c, (vals.min().date(), vals.max().date()), key=f"flt_{c}") \
                if True else (None, None)
            m = s.between(pd.Timestamp(a), pd.Timestamp(b))
        else:
            options = s.dropna().astype(str).unique().tolist()
            if len(options) > 200:
                text = st.text_input(f"{c} contains", key=f"flt_{c}")
                m = s.astype(str).str.contains(text, case=False, na=False) if text else pd.Series(True, index=df.index)
            else:
                picked = st.multiselect(c, sorted(options), key=f"flt_{c}")
                m = s.astype(str).isin(picked) if picked else pd.Series(True, index=df.index)
        m = m | s.isna() if include_na else m & s.notna()
        mask &= m
    return mask


def page_explorer():
    st.header("🔎 Data Explorer")
    df = active_df()
    st.caption(f"Showing: **{st.session_state.get('source', 'Cleaned')}** data")
    numeric, categorical, dts = split_columns(df)

    c = st.columns(4)
    c[0].metric("Rows", f"{df.shape[0]:,}")
    c[1].metric("Columns", df.shape[1])
    c[2].metric("Numerical columns", len(numeric))
    c[3].metric("Categorical columns", len(categorical))

    tabs = st.tabs(["Preview", "Columns & Types", "Descriptive Statistics", "Filter"])
    with tabs[0]:
        n = st.slider("Rows to display", 1, min(100, max(len(df), 1)), min(5, len(df)), key="exp_n")
        st.subheader("First rows")
        show_df(df.head(n))
        st.subheader("Last rows")
        show_df(df.tail(n))
    with tabs[1]:
        show_df(column_summary(df), hide_index=True)
        a, b = st.columns(2)
        a.markdown("**Numerical columns**")
        a.write(", ".join(numeric) or "None")
        b.markdown("**Categorical columns**")
        b.write(", ".join(categorical + dts) or "None")
    with tabs[2]:
        if numeric:
            st.subheader("Numerical columns")
            show_df(df[numeric].describe().T.round(4))
        else:
            st.info("This dataset has no numerical columns.")
        if categorical:
            st.subheader("Categorical columns")
            show_df(categorical_stats(df, categorical), hide_index=True)
        else:
            st.info("This dataset has no categorical columns.")
    with tabs[3]:
        mask = build_filter_mask(df)
        filtered = df[mask]
        st.success(f"{len(filtered):,} of {len(df):,} rows match the filters.")
        show_df(filtered.head(500))
        st.download_button("Download filtered rows (CSV)", df_to_csv_bytes(filtered),
                           "filtered_data.csv", "text/csv")


# ------------------------------------------------------------ Data Cleaning
def page_cleaning():
    st.header("🧹 Data Cleaning")
    show_flash()
    st.info("Operations are applied to a **copy** of the data (the cleaned dataset). "
            "The original upload is never modified.")
    clean = st.session_state.clean
    numeric, categorical, _ = split_columns(clean)

    top = st.columns(5)
    top[0].metric("Rows", f"{len(clean):,}")
    top[1].metric("Missing cells", f"{int(clean.isna().sum().sum()):,}")
    top[2].metric("Duplicate rows", f"{int(clean.duplicated().sum()):,}")
    if top[3].button("↩ Reset to original data"):
        st.session_state.clean = st.session_state.orig.copy()
        st.session_state.clean_log = []
        st.session_state.clean_history = []
        st.session_state.processed = None
        st.session_state.prep_log = []
        flash("Cleaned data reset to the original dataset.", "success")
        st.rerun()
    if top[4].button("⟲ Undo last step", disabled=not st.session_state.clean_history):
        st.session_state.clean, st.session_state.clean_log = st.session_state.clean_history.pop()
        if st.session_state.processed is not None:
            st.session_state.processed = None
            st.session_state.prep_log = []
            flash("Preprocessed data was reset because the cleaned data changed.", "warning")
        flash("Undid the last cleaning step.", "success")
        st.rerun()

    tabs = st.tabs(["Missing Values", "Duplicates", "Data Types", "Outliers (IQR)", "Text & Numbers"])

    with tabs[0]:
        table = missing_table(clean)
        show_df(table, hide_index=True)
        with_missing = table[table["Missing"] > 0]["Column"].tolist()
        if not with_missing:
            st.success("No missing values detected.")
        else:
            cols = st.multiselect("Columns to handle", with_missing, default=with_missing, key="mv_cols")
            strategy = st.selectbox("Strategy", ["Mean", "Median", "Mode", "Drop Missing Values",
                                                 "Custom Value Imputation"], key="mv_strat")
            st.caption("Mean/Median only apply to numerical columns; Mode works for any column.")
            custom_text = ""
            if strategy == "Custom Value Imputation":
                custom_text = st.text_input("Replacement value", key="mv_custom",
                                            help="Checked against each selected column's data type.")
            if st.button("Apply missing-value strategy"):
                if not cols:
                    st.warning("Select at least one column.")
                elif strategy == "Custom Value Imputation":
                    try:
                        new, msg = impute_custom_value(clean, cols, custom_text)
                        apply_clean(new, msg)
                    except ValueError as err:
                        st.error(f"Could not apply custom value: {err}")
                else:
                    new, msg = handle_missing(clean, cols, strategy)
                    apply_clean(new, msg)

        st.divider()
        st.subheader("Drop columns containing missing values")
        if not with_missing:
            st.info("No columns contain missing values, so there is nothing to drop.")
        else:
            show_df(table[table["Missing"] > 0][["Column", "Missing"]], hide_index=True)
            st.caption(f"{len(with_missing)} column(s) contain missing values. "
                       "This is applied to the cleaned dataset only.")
            if st.button("Drop all columns with missing values"):
                try:
                    new, msg = drop_missing_columns(clean)
                    apply_clean(new, msg)
                except ValueError as err:
                    st.error(f"Could not drop columns: {err}")

    with tabs[1]:
        dups = int(clean.duplicated().sum())
        st.metric("Duplicate rows", dups)
        subset = st.multiselect("Only compare these columns (empty = all columns)", list(clean.columns), key="dup_cols")
        keep = st.selectbox("Keep", ["first", "last"], key="dup_keep")
        count = int(clean.duplicated(subset=subset or None).sum())
        st.write(f"Duplicates with this selection: **{count}**")
        if count and count / len(clean) > 0.5:
            st.warning(f"Removing these duplicates would delete {count:,} of {len(clean):,} rows "
                       f"({count / len(clean):.0%}). Check the selected columns before continuing "
                       "(you can undo this step).")
        if count and st.button("Remove duplicate rows"):
            new, msg = remove_duplicates(clean, subset, keep)
            apply_clean(new, msg)
        elif not count:
            st.success("No duplicates found.")

    with tabs[2]:
        st.subheader("Automatic type detection")
        sugg = suggest_conversions(clean)
        if sugg.empty:
            st.success("No obvious type problems detected.")
        else:
            show_df(sugg, hide_index=True)
            if st.button("Apply all suggestions (invalid values become missing)"):
                new, msgs = clean, []
                for row in sugg.itertuples():
                    try:
                        new, m = convert_dtype(new, row.Column, row.Suggested, strict=False)
                        msgs.append(m)
                    except Exception as err:
                        msgs.append(f"'{row.Column}': {err}")
                apply_clean(new, " ".join(msgs))
        st.subheader("Manual conversion")
        col = st.selectbox("Column", list(clean.columns), key="dt_col")
        target = st.selectbox("Convert to", ["Integer", "Float", "String (text)", "Category",
                                             "Datetime", "Boolean"], key="dt_target")
        strict = st.checkbox("Cancel if any value cannot be converted", key="dt_strict")
        allow_loss = st.checkbox("Allow conversion even if more than 50% of values become missing",
                                 key="dt_allow_loss")
        st.caption(f"Current type of '{col}': {clean[col].dtype}")
        if st.button("Convert column"):
            try:
                new, msg = convert_dtype(clean, col, target, strict, allow_loss)
                apply_clean(new, msg)
            except Exception as err:
                st.error(f"Conversion failed: {err}")

    with tabs[3]:
        if not numeric:
            st.info("No numerical columns available for outlier detection.")
        else:
            k = st.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.1, key="out_k")
            table = outlier_table(clean, numeric, k)
            show_df(table, hide_index=True)
            with_out = table[table["Outliers"] > 0]["Column"].tolist() if not table.empty else []
            if not with_out:
                st.success("No outliers detected with this multiplier.")
            else:
                cols = st.multiselect("Columns to handle", with_out, default=with_out, key="out_cols")
                action = st.selectbox("Action", ["Cap (winsorize)", "Remove rows",
                                                 "Replace with median", "Replace with NaN"], key="out_act")
                if st.button("Apply outlier handling"):
                    if not cols:
                        st.warning("Select at least one column.")
                    else:
                        new, msg = handle_outliers(clean, cols, k, action)
                        apply_clean(new, msg)

    with tabs[4]:
        st.subheader("Standardize text columns")
        text_cols = [c for c in categorical if is_text_dtype(clean[c])]
        if not text_cols:
            st.info("No text columns found.")
        else:
            cols = st.multiselect("Text columns", text_cols, key="tx_cols")
            case = st.selectbox("Letter case", ["Keep as is", "Title Case", "lowercase", "UPPERCASE"], key="tx_case")
            ph = st.checkbox("Treat placeholders (Missing, Unknown, N/A, null, ...) as missing values", True, key="tx_ph")
            if st.button("Standardize text"):
                if cols:
                    new, msg = standardize_text(clean, cols, case, ph)
                    apply_clean(new, msg)
                else:
                    st.warning("Select at least one column.")
            st.subheader("Extract numbers from text")
            st.caption("Removes stray characters (e.g. '85%') and converts to numbers; "
                       "unreadable values become missing.")
            ncols = st.multiselect("Columns", text_cols, key="nx_cols")
            if st.button("Convert text to numbers"):
                if ncols:
                    new, msg = numbers_from_text(clean, ncols)
                    apply_clean(new, msg)
                else:
                    st.warning("Select at least one column.")

    if st.session_state.clean_log:
        with st.expander("Cleaning log", expanded=False):
            for x in st.session_state.clean_log:
                st.write("• " + x)


# ----------------------------------------------------- Exploratory Analysis
def page_eda():
    st.header("📈 Exploratory Data Analysis")
    df = active_df()
    st.caption(f"Showing: **{st.session_state.get('source', 'Cleaned')}** data")
    numeric, categorical, dts = split_columns(df)
    all_cols = list(df.columns)

    tabs = st.tabs(["Descriptive Statistics", "Frequency Distribution", "GroupBy & Aggregation",
                    "Correlation", "Relationships"])

    with tabs[0]:
        ncols = st.multiselect("Numerical columns", numeric, default=numeric[:10], key="eda_num")
        if ncols:
            show_df(numeric_stats(df, ncols), hide_index=True)
        elif not numeric:
            st.info("No numerical columns in this dataset.")
        ccols = st.multiselect("Categorical columns", categorical, default=categorical[:10], key="eda_cat")
        if ccols:
            show_df(categorical_stats(df, ccols), hide_index=True)
        elif not categorical:
            st.info("No categorical columns in this dataset.")

    with tabs[1]:
        col = st.selectbox("Column", all_cols, key="fq_col")
        bins = None
        if col in numeric and df[col].nunique() > 20:
            bins = st.slider("Number of bins", 3, 50, 10, key="fq_bins")
        table = frequency_table(df[col], bins)
        if table.empty:
            st.warning("This column has no values.")
        else:
            top_n = st.slider("Show top values", 1, min(100, len(table)), min(20, len(table)), key="fq_top") \
                if len(table) > 1 else 1
            show_df(table.head(top_n), hide_index=True)
            fig = px.bar(table.head(top_n), x="Value", y="Frequency", title=f"Frequency distribution of {col}")
            st.plotly_chart(fig)

    with tabs[2]:
        group_options = categorical + [c for c in numeric if df[c].nunique() <= 30] + dts
        groups = st.multiselect("Group by", group_options, key="gb_groups")
        value_options = [c for c in numeric if c not in groups]
        values = st.multiselect("Value columns", value_options, key="gb_vals")
        aggs = st.multiselect("Aggregation functions",
                              ["count", "mean", "median", "sum", "min", "max", "std", "nunique"],
                              default=["count", "mean"], key="gb_aggs")
        if not groups:
            st.info("Choose at least one column to group by.")
        elif not values:
            result = df.groupby(groups, dropna=False).size().reset_index(name="count")
            show_df(result, hide_index=True)
            st.session_state.extra_tables["GroupBy " + ", ".join(groups)] = result
        elif not aggs:
            st.info("Choose at least one aggregation function.")
        else:
            try:
                result = df.groupby(groups, dropna=False)[values].agg(aggs)
                result.columns = [f"{v} ({a})" for v, a in result.columns]
                result = result.reset_index().round(4)
                show_df(result, hide_index=True)
                st.session_state.extra_tables["GroupBy " + ", ".join(groups)] = result
                if len(groups) == 1 and len(result) <= 60:
                    ycol = result.columns[1]
                    st.plotly_chart(px.bar(result, x=groups[0], y=ycol, title=f"{ycol} by {groups[0]}"))
            except Exception as err:
                st.error(f"Could not compute the aggregation: {err}")

    with tabs[3]:
        if len(numeric) < 2:
            st.info("At least two numerical columns are required for correlation analysis.")
        else:
            cols = st.multiselect("Columns", numeric, default=numeric[:15], key="cr_cols")
            method = st.selectbox("Method", ["pearson", "spearman", "kendall"], key="cr_method")
            if len(cols) < 2:
                st.warning("Select at least two columns.")
            else:
                corr = df[cols].apply(to_num).corr(method=method)
                show_df(corr.round(3))
                fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                title=f"Correlation matrix ({method})", aspect="auto")
                st.plotly_chart(fig)
                top = top_correlations(corr, 10)
                st.subheader("Strongest relationships")
                show_df(top, hide_index=True)
                st.session_state.extra_tables[f"Correlation ({method})"] = top

    with tabs[4]:
        if len(all_cols) < 2:
            st.info("At least two columns are required.")
        else:
            a = st.selectbox("Column A", all_cols, key="rel_a")
            b = st.selectbox("Column B", [c for c in all_cols if c != a], key="rel_b")
            a_num, b_num = a in numeric, b in numeric
            try:
                if a_num and b_num:
                    d = df[[a, b]].apply(to_num).dropna()
                    if len(d) < 3:
                        st.warning("Not enough complete rows.")
                    else:
                        c1, c2 = st.columns(2)
                        c1.metric("Pearson correlation", f"{d[a].corr(d[b]):.4f}")
                        c2.metric("Spearman correlation", f"{d[a].corr(d[b], method='spearman'):.4f}")
                        st.plotly_chart(px.scatter(d.head(MAX_SCATTER_POINTS), x=a, y=b, title=f"{a} vs {b}"))
                elif a_num != b_num:
                    num_col, cat_col = (a, b) if a_num else (b, a)
                    if df[cat_col].nunique() > 50:
                        st.warning(f"'{cat_col}' has too many categories ({df[cat_col].nunique()}) to compare.")
                    else:
                        stats = df.groupby(cat_col)[num_col].agg(["count", "mean", "median", "std", "min", "max"]).round(4).reset_index()
                        show_df(stats, hide_index=True)
                        st.plotly_chart(px.box(df, x=cat_col, y=num_col, title=f"{num_col} by {cat_col}"))
                else:
                    if df[a].nunique() > 50 or df[b].nunique() > 50:
                        st.warning("Too many categories for a contingency table (limit: 50 per column).")
                    else:
                        table = pd.crosstab(df[a], df[b])
                        show_df(table)
                        v = cramers_v(df[a], df[b])
                        st.metric("Cramér's V (association 0-1)", "n/a" if np.isnan(v) else f"{v:.4f}")
                        st.plotly_chart(px.imshow(table, text_auto=True, title=f"{a} vs {b}", aspect="auto", color_continuous_scale="Blues"))
            except Exception as err:
                st.error(f"Could not analyse this pair: {err}")


# ------------------------------------------------------------ Visualization
CHART_TYPES = ["Histogram", "Bar Chart", "Pie Chart", "Box Plot", "Scatter Plot",
               "Line Chart", "Correlation Heatmap"]


def page_visualization():
    st.header("🎨 Data Visualization")
    df = active_df()
    st.caption(f"Showing: **{st.session_state.get('source', 'Cleaned')}** data")
    numeric, categorical, dts = split_columns(df)
    grouping = low_cardinality_columns(df, categorical + [c for c in numeric], 30)
    cat_like = categorical + [c for c in numeric if df[c].nunique() <= 30]

    kind = st.selectbox("Chart type", CHART_TYPES, key="viz_kind")
    custom_title = st.text_input("Chart title (optional)", key="viz_title")
    fig, default_title = None, ""

    try:
        if kind == "Histogram":
            if not numeric:
                st.warning("A histogram needs at least one numerical column.")
            else:
                col = st.selectbox("Numerical column", numeric, key="h_col")
                bins = st.slider("Bins", 5, 100, 30, key="h_bins")
                color = st.selectbox("Colour by (optional)", [None] + [c for c in grouping if c != col], key="h_color")
                marginal = st.selectbox("Marginal plot", [None, "box", "violin", "rug"], key="h_marg")
                default_title = f"Distribution of {col}"
                fig = px.histogram(df, x=col, nbins=bins, color=color, marginal=marginal,
                                   labels={col: col}, title=custom_title or default_title)
                fig.update_yaxes(title_text="Count") if marginal is None else None

        elif kind == "Bar Chart":
            if not cat_like:
                st.warning("A bar chart needs a categorical (or low-cardinality) column.")
            else:
                x = st.selectbox("Category column (X)", cat_like, key="b_x")
                y_opts = ["Count of rows"] + [c for c in numeric if c != x]
                y = st.selectbox("Value (Y)", y_opts, key="b_y")
                agg = st.selectbox("Aggregation", ["mean", "sum", "median", "min", "max"], key="b_agg") \
                    if y != "Count of rows" else None
                top_n = st.slider("Top categories", 3, 50, 15, key="b_top")
                horizontal = st.checkbox("Horizontal bars", key="b_h")
                if y == "Count of rows":
                    d = df[x].value_counts().head(top_n).reset_index()
                    d.columns = [x, "Count"]
                    ycol = "Count"
                else:
                    d = df.groupby(x)[y].agg(agg).sort_values(ascending=False).head(top_n).reset_index()
                    ycol = f"{agg.title()} of {y}"
                    d.columns = [x, ycol]
                default_title = f"{ycol} by {x}"
                fig = px.bar(d, x=ycol, y=x, orientation="h", title=custom_title or default_title) if horizontal \
                    else px.bar(d, x=x, y=ycol, title=custom_title or default_title)

        elif kind == "Pie Chart":
            if not cat_like:
                st.warning("A pie chart needs a categorical (or low-cardinality) column.")
            else:
                col = st.selectbox("Category column", cat_like, key="p_col")
                top_n = st.slider("Top categories", 2, 15, 8, key="p_top")
                weight = st.selectbox("Slice size", ["Count of rows"] + [c for c in numeric if c != col], key="p_w")
                if weight == "Count of rows":
                    d = df[col].value_counts().reset_index()
                    d.columns = [col, "Value"]
                else:
                    d = df.groupby(col)[weight].sum().sort_values(ascending=False).reset_index()
                    d.columns = [col, "Value"]
                if len(d) > top_n:
                    other = d["Value"].iloc[top_n:].sum()
                    d = pd.concat([d.head(top_n), pd.DataFrame({col: ["Other"], "Value": [other]})])
                default_title = f"Share of {col}"
                fig = px.pie(d, names=col, values="Value", title=custom_title or default_title)

        elif kind == "Box Plot":
            if not numeric:
                st.warning("A box plot needs at least one numerical column.")
            else:
                y = st.selectbox("Numerical column (Y)", numeric, key="bx_y")
                x = st.selectbox("Group by (optional)", [None] + [c for c in cat_like if c != y], key="bx_x")
                default_title = f"Box plot of {y}" + (f" by {x}" if x else "")
                fig = px.box(df, x=x, y=y, color=x, title=custom_title or default_title)

        elif kind == "Scatter Plot":
            if len(numeric) < 2:
                st.warning("A scatter plot needs at least two numerical columns.")
            else:
                x = st.selectbox("X axis", numeric, key="s_x")
                y = st.selectbox("Y axis", [c for c in numeric if c != x], key="s_y")
                color = st.selectbox("Colour by (optional)", [None] + [c for c in grouping if c not in (x, y)], key="s_c")
                d = df
                if len(df) > MAX_SCATTER_POINTS:
                    d = df.sample(MAX_SCATTER_POINTS, random_state=42)
                    st.info(f"Showing a random sample of {MAX_SCATTER_POINTS:,} points for speed.")
                default_title = f"{y} vs {x}"
                fig = px.scatter(d, x=x, y=y, color=color, opacity=0.7, title=custom_title or default_title)

        elif kind == "Line Chart":
            x_opts = dts + numeric + categorical
            if not numeric or not x_opts:
                st.warning("A line chart needs at least one numerical column for the Y axis.")
            else:
                x = st.selectbox("X axis", x_opts, key="l_x")
                ys = st.multiselect("Y axis (one or more)", [c for c in numeric if c != x],
                                    default=[c for c in numeric if c != x][:1], key="l_y")
                agg = st.selectbox("If X repeats, aggregate with", ["mean", "sum", "median", "none"], key="l_agg")
                if not ys:
                    st.info("Select at least one Y column.")
                else:
                    d = df[[x] + ys].dropna(subset=[x])
                    if agg != "none":
                        d = d.groupby(x)[ys].agg(agg).reset_index()
                    d = d.sort_values(x)
                    default_title = f"{', '.join(ys)} over {x}"
                    fig = px.line(d, x=x, y=ys, markers=len(d) <= 100, title=custom_title or default_title)
                    fig.update_layout(yaxis_title=", ".join(ys))

        else:  # Correlation Heatmap
            if len(numeric) < 2:
                st.warning("A correlation heatmap needs at least two numerical columns.")
            else:
                cols = st.multiselect("Columns", numeric, default=numeric[:15], key="hm_cols")
                method = st.selectbox("Method", ["pearson", "spearman", "kendall"], key="hm_m")
                if len(cols) < 2:
                    st.info("Select at least two columns.")
                else:
                    corr = df[cols].apply(to_num).corr(method=method)
                    default_title = f"Correlation heatmap ({method})"
                    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                    aspect="auto", title=custom_title or default_title)
    except Exception as err:
        st.error(f"This chart cannot be created with the current selection: {err}")
        fig = None

    if fig is not None:
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig)
        title = custom_title or default_title
        c1, c2, c3 = st.columns(3)
        if c1.button("💾 Save chart to report"):
            st.session_state.figs[title] = fig
            st.session_state.report_md = st.session_state.report_pdf = None
            st.success(f"Saved '{title}'. It will be included in the Export page.")
        c2.download_button("⬇ Download (interactive HTML)", fig_to_html_bytes(fig),
                           f"{kind.lower().replace(' ', '_')}.html", "text/html")
        if c3.button("Prepare PNG download"):
            png = fig_to_png_bytes(fig)
            if png:
                st.session_state["png_ready"] = png
            else:
                st.session_state["png_ready"] = None
                st.warning("PNG export needs the optional 'kaleido' package (pip install kaleido). "
                           "The HTML download works without it.")
        if st.session_state.get("png_ready"):
            st.download_button("⬇ Download PNG", st.session_state["png_ready"], "chart.png", "image/png")


# ----------------------------------------------------------- Preprocessing
def page_preprocessing():
    st.header("⚙️ Data Preprocessing")
    show_flash()
    clean = st.session_state.clean
    proc = st.session_state.processed

    st.info("Preprocessing starts from the **cleaned** dataset and is stored separately. "
            "Neither the original nor the cleaned data is changed.")
    c1, c2 = st.columns(2)
    if c1.button("▶ Start / restart from cleaned data"):
        st.session_state.processed = clean.copy()
        st.session_state.prep_log = []
        st.session_state.encoding_maps = {}
        flash("Preprocessing started from the cleaned dataset.", "success")
        st.rerun()
    if proc is None:
        st.warning("Press **Start** to create the preprocessing workspace.")
        return
    c2.metric("Preprocessed shape", f"{proc.shape[0]:,} x {proc.shape[1]}")

    def commit(new, msg):
        st.session_state.processed = new
        st.session_state.prep_log.append(f"{now()} - {msg}")
        flash(msg, "success")
        st.rerun()

    numeric, categorical, _ = split_columns(proc)
    tabs = st.tabs(["Missing Data", "Label Encoding", "One-Hot Encoding", "StandardScaler", "MinMaxScaler"])

    with tabs[0]:
        table = missing_table(proc)
        with_missing = table[table["Missing"] > 0]["Column"].tolist()
        if not with_missing:
            st.success("No missing values in the preprocessed data.")
        else:
            show_df(table[table["Missing"] > 0], hide_index=True)
            cols = st.multiselect("Columns", with_missing, default=with_missing, key="pp_mv_cols")
            strat = st.selectbox("Strategy", ["Mean", "Median", "Mode", "Drop Missing Values"], key="pp_mv_s")
            if st.button("Apply", key="pp_mv_b"):
                if cols:
                    new, msg = handle_missing(proc, cols, strat)
                    commit(new, msg)
                else:
                    st.warning("Select at least one column.")

    with tabs[1]:
        cands = [c for c in categorical if c in proc.columns]
        if not cands:
            st.info("No categorical columns available.")
        else:
            cols = st.multiselect("Columns to label-encode", cands, key="pp_le_cols")
            replace = st.checkbox("Replace original columns (otherwise add '_label' columns)", True, key="pp_le_r")
            if st.button("Apply label encoding"):
                if cols:
                    new, msg, maps = label_encode(proc, cols, replace)
                    st.session_state.encoding_maps.update(maps)
                    commit(new, msg)
                else:
                    st.warning("Select at least one column.")
        if st.session_state.encoding_maps:
            with st.expander("Encoding mappings"):
                for col, mapping in st.session_state.encoding_maps.items():
                    st.write(f"**{col}**")
                    show_df(pd.DataFrame({"Category": list(mapping), "Code": list(mapping.values())}), hide_index=True)

    with tabs[2]:
        cands = [c for c in categorical if c in proc.columns]
        if not cands:
            st.info("No categorical columns available.")
        else:
            cols = st.multiselect("Columns to one-hot encode", cands, key="pp_oh_cols")
            drop_first = st.checkbox("Drop first category (avoid dummy-variable trap)", True, key="pp_oh_d")
            wide = [c for c in cols if proc[c].nunique() > 50]
            if wide:
                st.warning(f"High-cardinality columns will create many new columns: {', '.join(wide)}")
            if st.button("Apply one-hot encoding"):
                if cols:
                    new, msg = one_hot_encode(proc, cols, drop_first)
                    commit(new, msg)
                else:
                    st.warning("Select at least one column.")

    for tab, method, key in ((tabs[3], "StandardScaler", "std"), (tabs[4], "MinMaxScaler", "mm")):
        with tab:
            safe = [c for c in numeric if c in proc.columns and not is_identifier(proc[c], c)]
            skipped = [c for c in numeric if c not in safe]
            if skipped:
                st.caption(f"Identifier-like columns hidden by default: {', '.join(skipped)}")
            show_ids = st.checkbox("Allow identifier-like columns", key=f"pp_{key}_ids") if skipped else False
            options = numeric if show_ids else safe
            if not options:
                st.info("No suitable numerical columns available for scaling.")
            else:
                cols = st.multiselect("Columns to scale", options, default=options, key=f"pp_{key}_cols")
                replace = st.checkbox("Replace original columns (otherwise add '_scaled' columns)", True,
                                      key=f"pp_{key}_r")
                if st.button(f"Apply {method}", key=f"pp_{key}_b"):
                    if cols:
                        try:
                            new, msg = scale_columns(proc, cols, method, replace)
                            commit(new, msg)
                        except ValueError as err:
                            st.warning(f"Scaling not applied: {err}")
                    else:
                        st.warning("Select at least one column.")

    st.subheader("Preprocessed dataset")
    show_df(proc.head(100))
    with st.expander("Data types of preprocessed columns"):
        show_df(column_summary(proc), hide_index=True)
    if st.session_state.prep_log:
        with st.expander("Preprocessing log"):
            for x in st.session_state.prep_log:
                st.write("• " + x)


# ------------------------------------------------------- Export & Download
def page_export():
    st.header("📦 Export & Download")
    ss = st.session_state
    clean, proc = ss.clean, ss.processed

    st.subheader("1. Datasets")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Cleaned dataset** ({clean.shape[0]:,} x {clean.shape[1]})")
        st.download_button("⬇ Cleaned data (CSV)", df_to_csv_bytes(clean), "cleaned_data.csv", "text/csv")
        if clean.shape[0] >= 1_048_576:
            st.warning("The dataset is too large for an Excel sheet (limit 1,048,576 rows). Use CSV.")
        elif st.button("Prepare Excel file (cleaned data)"):
            sheets = {"Cleaned Data": clean, "Column Summary": column_summary(clean),
                      "Cleaning Log": pd.DataFrame({"Operation": ss.clean_log or ["None"]})}
            if proc is not None and proc.shape[0] < 1_048_576:
                sheets["Preprocessed Data"] = proc
            ss.excel_bytes = df_to_excel_bytes(sheets)
        if ss.excel_bytes:
            st.download_button("⬇ Cleaned data (Excel)", ss.excel_bytes, "cleaned_data.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    with c2:
        if proc is not None:
            st.markdown(f"**Preprocessed dataset** ({proc.shape[0]:,} x {proc.shape[1]})")
            st.download_button("⬇ Preprocessed data (CSV)", df_to_csv_bytes(proc), "preprocessed_data.csv", "text/csv")
        else:
            st.info("No preprocessed dataset yet (see Data Preprocessing).")

    st.subheader("2. Analysis report")
    st.caption("The report uses the current cleaned data, your logs, saved GroupBy/Correlation tables "
               "and saved charts. Regenerate it after making changes.")
    if st.button("Generate report"):
        try:
            args = (ss.orig, clean, proc, ss.clean_log, ss.prep_log, ss.figs, ss.extra_tables)
            ss.report_md = build_markdown_report(*args).encode("utf-8")
        except Exception as err:
            ss.report_md = None
            st.error(f"Could not build the text report: {err}")
        try:
            ss.report_pdf = build_pdf_report(*args)
        except Exception as err:
            ss.report_pdf = None
            st.error(f"Could not build the PDF report: {err}")
    r1, r2 = st.columns(2)
    if ss.report_md:
        r1.download_button("⬇ Report (Markdown)", ss.report_md, "analysis_report.md", "text/markdown")
    if ss.report_pdf:
        r2.download_button("⬇ Report (PDF)", ss.report_pdf, "analysis_report.pdf", "application/pdf")

    st.subheader("3. Visualizations")
    if not ss.figs:
        st.info("No charts saved yet. In the Visualization page, press **Save chart to report**.")
    else:
        for title, fig in list(ss.figs.items()):
            a, b = st.columns([4, 1])
            a.write("📈 " + title)
            b.download_button("HTML", fig_to_html_bytes(fig), f"{title[:40].replace(' ', '_')}.html",
                              "text/html", key=f"dl_{title}")
        if st.button("Prepare ZIP of all charts"):
            buffer = io.BytesIO()
            has_png = False
            with zipfile.ZipFile(buffer, "w") as z:
                for i, (title, fig) in enumerate(ss.figs.items(), 1):
                    z.writestr(f"{i:02d}_{title[:40].replace(' ', '_').replace('/', '-')}.html", fig_to_html_bytes(fig))
                    png = fig_to_png_bytes(fig)
                    if png:
                        has_png = True
                        z.writestr(f"{i:02d}_{title[:40].replace(' ', '_').replace('/', '-')}.png", png)
            ss["zip_bytes"] = buffer.getvalue()
            if not has_png:
                st.info("ZIP contains HTML charts only (install 'kaleido' to include PNG images).")
        if ss.get("zip_bytes"):
            st.download_button("⬇ All charts (ZIP)", ss["zip_bytes"], "charts.zip", "application/zip")
        if st.button("Clear saved charts"):
            ss.figs = {}
            ss["zip_bytes"] = None
            st.rerun()


# =============================================================================
# 10. MAIN ENTRY POINT
# =============================================================================
def sidebar_upload():
    """Upload widget, worksheet selector, navigation and data-source choice."""
    st.sidebar.title("📊 Data Analysis Platform")
    uploaded = st.sidebar.file_uploader("Upload a dataset", type=["csv", "xlsx", "xls"])
    if uploaded is not None:
        data = uploaded.getvalue()
        sheet = None
        if uploaded.name.lower().endswith((".xlsx", ".xls")):
            try:
                sheets = excel_sheet_names(data)
                default = next((i for i, s in enumerate(sheets) if s.strip().lower() == "data"), 0)
                sheet = st.sidebar.selectbox("Worksheet", sheets, index=default)
            except Exception as err:
                st.sidebar.error(f"Could not read the Excel file: {err}")
                return
        sig = (uploaded.name, len(data), sheet)
        if sig != st.session_state.sig:
            try:
                df = read_dataset(data, uploaded.name, sheet)
                load_new_dataset(df, sig)
                st.sidebar.success(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
            except Exception as err:
                st.sidebar.error(f"Could not load the file: {err}")

    if st.session_state.orig is None:
        return
    st.sidebar.divider()
    st.sidebar.radio("Navigation", PAGES, key="page")
    sources = ["Cleaned", "Original"] + (["Preprocessed"] if st.session_state.processed is not None else [])
    st.sidebar.radio("Data used for Explorer / EDA / Charts", sources, key="source")


def main():
    init_state()
    sidebar_upload()
    if st.session_state.orig is None:
        st.title("📊 Automated Data Analysis & Visualization Platform")
        st.info("👈 Upload a CSV or Excel file in the sidebar to begin.")
        st.markdown(
            "**What you can do**\n"
            "- Explore any dataset (types, statistics, filters)\n"
            "- Clean it (missing values, duplicates, types, IQR outliers)\n"
            "- Run EDA (statistics, GroupBy, correlation) and build 7 chart types\n"
            "- Preprocess (label / one-hot encoding, scaling)\n"
            "- Export cleaned data, reports (Markdown / PDF) and charts"
        )
        return
    pages = {
        "Dashboard": page_dashboard,
        "Data Explorer": page_explorer,
        "Data Cleaning": page_cleaning,
        "Exploratory Data Analysis": page_eda,
        "Visualization": page_visualization,
        "Data Preprocessing": page_preprocessing,
        "Export & Download": page_export,
    }
    pages[st.session_state.get("page", "Dashboard")]()


main()
