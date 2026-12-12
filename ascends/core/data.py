"""CSV I/O, schema checks, train/test splits."""

import logging
import re
from typing import Tuple, Optional
import pandas as pd

from ascends.utils.validation import task_code
from dataclasses import dataclass
from sklearn.model_selection import (
    train_test_split,
    StratifiedShuffleSplit,
    GroupShuffleSplit,
    TimeSeriesSplit,
)

logger = logging.getLogger(__name__)
NON_ASCII_COLUMN_MESSAGE = (
    "Some columns contain non-ASCII characters; use ASCII column names for best compatibility."
)


@dataclass
class SplitConfig:
    """Configuration for train/test data splitting."""

    method: str  # 'random', 'stratified', 'group', 'time'
    test_size: float = 0.2
    random_state: Optional[int] = None
    stratify_col: Optional[str] = None
    group_col: Optional[str] = None


@dataclass
class PreparedFeatureFrame:
    """Numeric feature frame prepared for analysis or GUI model fitting."""

    frame: pd.DataFrame
    used_inputs: list[str]
    skipped_identifier_inputs: list[str]
    skipped_non_numeric_inputs: list[str]
    rows_in: int
    rows_used: int


def is_likely_identifier_column(column: object) -> bool:
    """Return True for common identifier/index columns that should not be modeled."""
    text = str(column).strip()
    lower = text.lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", lower).strip("_")
    compact = normalized.replace("_", "")

    if lower.startswith("unnamed:"):
        return True
    if normalized in {
        "id",
        "index",
        "row",
        "row_id",
        "sample_id",
        "specimen_id",
        "record_id",
        "run_id",
        "case_id",
    }:
        return True
    return normalized.endswith("_id") or compact in {"sampleid", "specimenid", "recordid", "runid", "caseid"}


def prepare_numeric_features(
    df: pd.DataFrame,
    inputs: list[str],
    target: str,
    task: str = "r",
) -> PreparedFeatureFrame:
    """Read all columns but keep only numeric non-ID inputs for analysis/model fitting.

    Classification targets may remain categorical strings. Regression targets are
    coerced to numeric so invalid target values are dropped before fitting.
    """
    task_key = task_code(task, default="r")
    skipped_identifier: list[str] = []
    skipped_non_numeric: list[str] = []
    used_inputs: list[str] = []
    prepared: dict[str, pd.Series] = {}

    for column in inputs:
        if column not in df.columns:
            continue
        if is_likely_identifier_column(column):
            skipped_identifier.append(column)
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        if int(numeric.notna().sum()) == 0:
            skipped_non_numeric.append(column)
            continue
        prepared[column] = numeric
        used_inputs.append(column)

    if target in df.columns:
        if task_key == "c":
            prepared[target] = df[target]
        else:
            prepared[target] = pd.to_numeric(df[target], errors="coerce")

    frame = pd.DataFrame(prepared, index=df.index)
    rows_in = len(frame)
    frame = frame.dropna(axis=0, how="any")
    rows_used = len(frame)
    numeric_inputs = [column for column in used_inputs if column in frame.columns]
    if numeric_inputs:
        frame.loc[:, numeric_inputs] = frame.loc[:, numeric_inputs].astype("float64")
    if task_key != "c" and target in frame.columns:
        frame.loc[:, target] = frame.loc[:, target].astype("float64")

    return PreparedFeatureFrame(
        frame=frame,
        used_inputs=used_inputs,
        skipped_identifier_inputs=skipped_identifier,
        skipped_non_numeric_inputs=skipped_non_numeric,
        rows_in=rows_in,
        rows_used=rows_used,
    )


def split_train_test(
    df: pd.DataFrame, target: str, cfg: SplitConfig
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into train and test sets.

    Args:
        df: The DataFrame to split.
        target: The target column for prediction.
        cfg: Configuration for the split.

    Returns:
        A tuple containing the train and test DataFrames.

    Raises:
        ValueError: If the configuration is invalid or required columns are missing.
    """
    if cfg.method not in ["random", "stratified", "group", "time"]:
        raise ValueError(
            f"Invalid split method: {cfg.method}. Choose from 'random', 'stratified', 'group', 'time'."
        )

    if cfg.method == "stratified" and cfg.stratify_col is None:
        raise ValueError("Stratified split requires 'stratify_col' to be set.")

    if cfg.method == "group" and cfg.group_col is None:
        raise ValueError("Group split requires 'group_col' to be set.")

    if cfg.method == "random":
        stratify = (
            df[cfg.stratify_col]
            if cfg.stratify_col and cfg.stratify_col in df.columns
            else None
        )
        if stratify is not None:
            class_counts = stratify.value_counts(dropna=True)
            if len(class_counts) < 2 or int(class_counts.min()) < 2:
                stratify = None
        return train_test_split(
            df,
            test_size=cfg.test_size,
            random_state=cfg.random_state,
            stratify=stratify,
        )

    elif cfg.method == "stratified":
        stratifier = StratifiedShuffleSplit(
            n_splits=1, test_size=cfg.test_size, random_state=cfg.random_state
        )
        train_idx, test_idx = next(stratifier.split(df, df[cfg.stratify_col]))
        return df.iloc[train_idx], df.iloc[test_idx]

    # Group/time methods are implemented in the helper.
    return split_group_or_time(df, cfg)


def find_non_ascii_columns(columns) -> list[str]:
    """Return column names containing non-ASCII characters."""
    return [str(column) for column in columns if not str(column).isascii()]


def warn_non_ascii_columns(columns) -> list[str]:
    """Log and return non-ASCII column names for caller-visible notices."""
    non_ascii = find_non_ascii_columns(columns)
    if non_ascii:
        logger.warning("%s Columns: %s", NON_ASCII_COLUMN_MESSAGE, ", ".join(non_ascii))
    return non_ascii


def align_to_features(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """
    One-hot encode categoricals (drop_first=False), reindex to the given features (fill_value=0),
    return DataFrame with columns ordered as features.
    """
    warn_non_ascii_columns(df.columns)
    df_dum = pd.get_dummies(df, drop_first=False)
    return df_dum.reindex(columns=features, fill_value=0)


MAX_LISTED_COLUMNS = 5
ROWS_PER_INPUT_GUIDE = 10
OUTLIER_IQR_FACTOR = 3.0
IMBALANCE_SHARE = 0.2
OUTLIER_MAX_SHARE = 0.02


def _list_columns(columns: list[str]) -> str:
    shown = ", ".join(str(c) for c in columns[:MAX_LISTED_COLUMNS])
    extra = len(columns) - MAX_LISTED_COLUMNS
    return f"{shown} (+{extra} more)" if extra > 0 else shown


def diagnose_dataset(
    df: pd.DataFrame, target: str, inputs: list[str], task: str = "r"
) -> list[dict[str, str]]:
    """Plain-language data checks shown before training.

    Returns a list of ``{"level": "warning" | "info" | "ok", "message": ...}``.
    The checks only describe the data; they never change it.
    """
    task = task_code(task, default="r")
    checks: list[dict[str, str]] = []

    def add(level: str, message: str) -> None:
        checks.append({"level": level, "message": message})

    inputs = [c for c in inputs if c in df.columns and c != target]
    if target not in df.columns or not inputs:
        return checks
    frame = df[inputs + [target]]
    n_rows = len(frame)

    target_missing = int(frame[target].isna().sum())
    if target_missing:
        add("warning", f"Target '{target}' is empty in {target_missing} of {n_rows} rows; those rows cannot be used.")

    missing = frame[inputs].isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing):
        parts = [f"{col} ({int(n)})" for col, n in missing.items()]
        rows_affected = int(frame[inputs].isna().any(axis=1).sum())
        add(
            "warning",
            f"Missing values in {_list_columns(parts)}. {rows_affected} of {n_rows} rows "
            "will be removed before training.",
        )

    identifiers = [c for c in inputs if is_likely_identifier_column(c)]
    if identifiers:
        add("warning", f"Looks like an ID or index, not a measurement: {_list_columns(identifiers)}. It will be skipped.")

    numeric_inputs = [c for c in inputs if pd.api.types.is_numeric_dtype(frame[c])]
    text_inputs = [c for c in inputs if c not in numeric_inputs and c not in identifiers]
    if text_inputs:
        add("info", f"Text columns will be skipped as inputs: {_list_columns(text_inputs)}.")

    constant = [c for c in inputs if frame[c].nunique(dropna=True) <= 1]
    if constant:
        add("warning", f"Same value in every row, so it cannot explain anything: {_list_columns(constant)}.")

    outlier_cols: list[str] = []
    for col in numeric_inputs + ([target] if pd.api.types.is_numeric_dtype(frame[target]) else []):
        values = frame[col].dropna()
        if len(values) < 8:
            continue
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            continue
        n_out = int(((values < q1 - OUTLIER_IQR_FACTOR * iqr) | (values > q3 + OUTLIER_IQR_FACTOR * iqr)).sum())
        # Many "extreme" values usually mean a skewed or multi-mode variable
        # (e.g. different process routes), not typos; only flag rare ones.
        if 0 < n_out <= max(1, int(OUTLIER_MAX_SHARE * len(values))):
            outlier_cols.append(f"{col} ({n_out})")
    if outlier_cols:
        add(
            "info",
            f"Extreme values far outside the typical range in {_list_columns(outlier_cols)}. "
            "Check for typos or unit mix-ups; keep them if they are real.",
        )

    duplicates = int(frame.duplicated().sum())
    if duplicates:
        add(
            "info",
            f"{duplicates} rows are exact duplicates. Repeated experiments are fine, but copies "
            "can land in both train and test and make the test score look better than it is.",
        )

    usable_inputs = [c for c in numeric_inputs if c not in identifiers and c not in constant]
    if usable_inputs and n_rows < ROWS_PER_INPUT_GUIDE * len(usable_inputs):
        add(
            "warning",
            f"{n_rows} rows for {len(usable_inputs)} inputs. With fewer than about "
            f"{ROWS_PER_INPUT_GUIDE} rows per input, a model can find patterns that are not real. "
            "Consider fewer inputs or more experiments.",
        )

    y = frame[target].dropna()
    if task == "c":
        counts = y.value_counts()
        if len(counts) >= 2:
            share = counts.min() / counts.sum()
            if share < IMBALANCE_SHARE:
                add(
                    "warning",
                    f"Class imbalance: '{counts.idxmin()}' is only {share:.0%} of rows. "
                    "Accuracy can look good while that class is always missed; watch F1 and the confusion matrix.",
                )
        if pd.api.types.is_float_dtype(y) and y.nunique() > 20:
            add("info", f"Target '{target}' has {y.nunique()} different numeric values. Did you mean regression?")
    elif pd.api.types.is_numeric_dtype(y) and 1 < y.nunique() <= 5:
        add(
            "info",
            f"Target '{target}' has only {y.nunique()} different values. If they are categories, use classification.",
        )
    elif not pd.api.types.is_numeric_dtype(y):
        add("warning", f"Target '{target}' is text. Regression needs a numeric target; use classification.")

    if not any(c["level"] == "warning" for c in checks):
        checks.insert(
            0,
            {"level": "ok", "message": f"No blocking data problems found: {n_rows} rows, {len(inputs)} inputs."},
        )
    return checks


def compare_prediction_columns(
    columns: list[str], inputs: list[str], target: Optional[str] = None
) -> dict[str, list]:
    """Compare a prediction CSV's columns with the inputs a model was trained on.

    Returns ``missing`` (required inputs not found), ``case_matched``
    (``(expected, found)`` pairs matched ignoring case), and ``ignored``
    (columns the model will not use, excluding the target).
    """
    lower: dict[str, list[str]] = {}
    for column in columns:
        lower.setdefault(str(column).lower(), []).append(column)
    missing: list[str] = []
    case_matched: list[tuple[str, str]] = []
    used: set[str] = set()
    for feature in inputs:
        if feature in columns:
            used.add(feature)
            continue
        candidates = lower.get(str(feature).lower(), [])
        if len(candidates) == 1:
            case_matched.append((feature, candidates[0]))
            used.add(candidates[0])
        else:
            missing.append(feature)
    ignored = [c for c in columns if c not in used and c != target]
    return {"missing": missing, "case_matched": case_matched, "ignored": ignored}


def prediction_column_notices(comparison: dict[str, list]) -> list[str]:
    """Plain-language notices for a prediction column comparison (excluding missing)."""
    notices: list[str] = []
    if comparison["case_matched"]:
        pairs = ", ".join(f"{found} → {expected}" for expected, found in comparison["case_matched"])
        notices.append(f"Matched columns by name ignoring upper/lower case: {pairs}.")
    if comparison["ignored"]:
        notices.append(
            f"Ignored columns the model was not trained on: {_list_columns([str(c) for c in comparison['ignored']])}."
        )
    return notices


def split_group_or_time(
    df: pd.DataFrame, cfg: SplitConfig
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split data using group or time method based on configuration."""
    if cfg.method == "group":
        grouper = GroupShuffleSplit(
            n_splits=1, test_size=cfg.test_size, random_state=cfg.random_state
        )
        train_idx, test_idx = next(grouper.split(df, groups=df[cfg.group_col]))
        return df.iloc[train_idx], df.iloc[test_idx]

    elif cfg.method == "time":
        tscv = TimeSeriesSplit(n_splits=int(1 / cfg.test_size))
        train_idx, test_idx = next(tscv.split(df))
        return df.iloc[train_idx], df.iloc[test_idx]
