"""
Validation: plain-Python checks that run after the LLM's cleaning code.

Two kinds of checks:

1. Built-in checks (check_cleaning) always run. They catch code that ran
   without crashing but did the wrong thing, like erasing a column,
   breaking the 40% missing-values rule, or filling blanks with the wrong
   value. A "fail" is sent back to the LLM so it can fix its code.
   When the user gives custom instructions, the user is in charge, so
   every built-in problem becomes a warning instead of a failure.

2. Custom rules (check_rules) are chosen by the user. Each rule is plain
   data, no code. They check facts about the data and are reported to the
   user, not sent back to the LLM.

    {"column": "age", "type": "range", "min": 18, "max": 70}
    {"column": "department", "type": "allowed_values", "values": ["Sales", "IT"]}
    {"column": "name", "type": "not_blank"}
    {"column": "employee_id", "type": "unique"}
"""

import re

import pandas as pd

from .utils import decimals_used

RULE_TYPES = ["range", "allowed_values", "not_blank", "unique"]


def _issue(severity, check, column, message):
    return {"severity": severity, "check": check, "column": column, "message": message}


def _same(a: pd.Series, b: pd.Series) -> pd.Series:
    """Cell-by-cell: are two columns equal (numbers within float noise)?"""
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        return (a.astype(float) - b.astype(float)).abs() <= 1e-9 * a.astype(float).abs() + 1e-9
    return a.astype(str) == b.astype(str)


def check_cleaning(before: pd.DataFrame, after: pd.DataFrame, max_missing: float = 0.4, strict: bool = True,
                   imputation_plan: dict = None):
    """
    Compare the data before and after cleaning.

    Parameters
    ----------
    before : pd.DataFrame
        Data the LLM's code received (types already fixed).
    after : pd.DataFrame
        Data after the LLM's code and rounding.
    max_missing : float, default 0.4
        Columns with a larger share of missing values should be dropped, and only those.
    strict : bool, default True
        False when the user gave custom instructions: problems become warnings, not failures.
    imputation_plan : dict, optional
        From utils.choose_imputation. Checks the blanks were filled with the planned values.

    Returns
    -------
    list of dict
        Each issue has severity ("fail" or "warn"), check, column and message.
    """
    if after is None or after.empty:
        return [_issue("fail", "empty_result", None, "The cleaned data is empty.")]
    severity = "fail" if strict else "warn"
    issues = []

    # Rows: only duplicates should be removed. Filling blanks can turn two rows into twins,
    # so count duplicates after applying the planned fills too.
    rows_removed = len(before) - len(after)
    duplicates = max(int(before.duplicated().sum()), _duplicates_after_fill(before, imputation_plan or {}))
    if rows_removed > duplicates:
        issues.append(_issue(severity, "rows_lost", None,
            f"{rows_removed} rows were removed, but only {duplicates} were duplicates."))
    left_over = int(after.duplicated().sum())
    if left_over:
        issues.append(_issue(severity, "duplicates_left", None,
            f"{left_over} duplicate rows are still in the cleaned data. Remove them with drop_duplicates()."))

    labels_kept = after.index.isin(before.index).all()
    for col in before.columns:
        missing = before[col].isna().mean()
        if col not in after.columns:
            if missing <= max_missing:
                issues.append(_issue(severity, "column_dropped", col,
                    f"Column '{col}' was dropped but is only {missing:.0%} missing (limit {max_missing:.0%})."))
            continue
        if missing > max_missing:
            issues.append(_issue(severity, "column_kept", col,
                f"Column '{col}' was kept but is {missing:.0%} missing (limit {max_missing:.0%}). "
                "Keep only columns where data_raw.isna().mean() <= 0.4."))

        # Numbers and dates must not turn back into text
        was_typed = pd.api.types.is_numeric_dtype(before[col]) or pd.api.types.is_datetime64_any_dtype(before[col])
        if was_typed and after[col].dtype == object:
            issues.append(_issue(severity, "type_lost", col, f"Column '{col}' was {before[col].dtype} and became text."))
            continue

        # Real values must stay as they were (only blanks may change)
        if labels_kept:
            rows = before.index[before[col].notna()].intersection(after.index)
            changed = ~_same(before.loc[rows, col], after.loc[rows, col])
            if changed.any():
                issues.append(_issue(severity, "values_changed", col,
                    f"Column '{col}': {int(changed.sum())} existing values were changed or erased. "
                    "Only blanks may change. Keep the original row labels: do not reset or renumber the index."))

        # Blanks left behind (some are planned: dates and unique text are never invented)
        left = int(after[col].isna().sum())
        planned_blank = (imputation_plan or {}).get(col, {}).get("method") == "leave_blank"
        if left and not planned_blank:
            issues.append(_issue(severity, "blanks_left", col,
                f"Column '{col}' still has {left} blank cells. Every blank must be filled using the plan."))

    if not labels_kept:
        issues.append(_issue("warn", "not_checked", None,
            "Row labels changed, so existing values and fill values could not be checked."))
    else:
        issues += _check_imputation(before, after, imputation_plan or {}, severity)
    return issues


def _duplicates_after_fill(before, plan):
    """How many rows are duplicates once the planned fill values (rounded like the data) are in."""
    from .utils import round_like_original
    values = {c: p["value"] for c, p in plan.items() if p["method"] != "leave_blank" and c in before.columns}
    filled = before.fillna(values) if values else before
    try:
        filled = round_like_original(filled, before)
    except Exception:
        pass
    return int(filled.duplicated().sum())


def _check_imputation(before, after, plan, severity):
    """Were the blanks filled with the planned value (median, mean, mode...)?"""
    issues = []
    for col, p in plan.items():
        if col not in after.columns:
            continue
        rows = before.index[before[col].isna()].intersection(after.index)
        if rows.empty:
            continue
        filled = after.loc[rows, col]
        if p["method"] == "leave_blank":
            if filled.notna().any():
                issues.append(_issue(severity, "fill_wrong", col,
                    f"Column '{col}': blanks should stay blank ({p['reason']}), but {int(filled.notna().sum())} were filled."))
            continue
        expected = p["value"]
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            # Filled cells were rounded to the column's decimals, so allow exactly that much
            tolerance = 0.5 * 10 ** -decimals_used(before[col].dropna()) + 1e-9
            numbers = pd.to_numeric(filled, errors="coerce")
            wrong = numbers.isna() | ((numbers - expected).abs() > tolerance)
        elif isinstance(expected, pd.Timestamp):  # dates: compare the day (filled dates lose their time)
            days = pd.to_datetime(filled, errors="coerce")
            wrong = days.isna() | (days.dt.normalize() != expected.normalize())
        else:
            wrong = filled.astype(str) != str(expected)
        if wrong.any():
            got = filled[wrong].iloc[0]
            issues.append(_issue(severity, "fill_wrong", col,
                f"Column '{col}': blanks should be filled with {expected!r} ({p['method']}), but got {got!r}."))
    return issues


PERSONAL = re.compile(r"name|email|phone|address|(^|[^a-z])id([^a-z]|$)", re.IGNORECASE)


def find_possible_duplicate_people(df: pd.DataFrame):
    """
    The same name, email, phone or ID on more than one row.
    Not removed: two people can share a name. Reported so the user can check.
    Emails and phones are always checked. Names and IDs only when most values are unique
    (first names in a class, or a sensor's many readings, repeat on purpose).

    Returns
    -------
    (list of dict: column, value, rows), list of the columns checked
    """
    found, checked = [], []
    for col in df.columns:
        if not PERSONAL.search(str(col)) or df[col].dtype.kind not in "OSU":
            continue
        values = df[col].dropna().astype(str).str.strip().str.lower()
        values = values[values != "unknown"]
        always = re.search(r"email|phone", str(col), re.IGNORECASE)
        if values.empty or (not always and values.nunique() < 0.5 * len(values)):
            continue
        checked.append(col)
        counts = values.value_counts()
        for value, n in counts[counts > 1].items():
            shown = df[col].dropna()[values == value].iloc[0]
            found.append({"column": col, "value": shown, "rows": int(n)})
    return found, checked


def find_outliers(df: pd.DataFrame, min_values: int = 5):
    """
    Flag unusual numbers with the IQR rule, so the user sees them without writing rules.
    The data is not changed: only the user knows if 250 is a typo or real.

    Returns
    -------
    list of dict
        One per column with outliers: column, count, normal range (low, high) and example values.
    """
    found = []
    for col in df.select_dtypes("number").columns:
        values = df[col].dropna()
        if pd.api.types.is_bool_dtype(values) or len(values) < min_values:
            continue
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        if values.min() >= 0:
            low = max(low, 0)  # prices, counts: the usual range never goes below 0
        odd = values[(values < low) | (values > high)]
        if len(odd):
            found.append({"column": col, "count": len(odd), "low": low, "high": high,
                          "examples": odd.drop_duplicates().head(5).tolist()})
    return found


def check_rules(df: pd.DataFrame, rules: list):
    """
    Check the user's custom rules on the cleaned data.

    Returns
    -------
    list of dict
        One result per rule: the rule, passed (bool), bad_rows (count) and message.
    """
    results = []

    def result(rule, passed, bad_rows, message):
        results.append({"rule": rule, "passed": passed, "bad_rows": bad_rows, "message": message})

    for rule in rules or []:
        col, kind = rule.get("column"), rule.get("type")
        if col not in df.columns:
            result(rule, False, None, f"Column '{col}' is not in the cleaned data "
                                      "(it was removed during cleaning, or this file does not have it).")
            continue
        values = df[col]

        if kind == "range":
            if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
                result(rule, False, None, f"'{col}' is not a number column ({values.dtype}), so a range rule cannot check it.")
                continue
            try:
                rule = {**rule, **{k: float(rule[k]) for k in ("min", "max") if rule.get(k) is not None}}
            except (TypeError, ValueError):
                result(rule, False, None, f"The range rule for '{col}' needs numbers for min and max.")
                continue
            bad = pd.Series(False, index=values.index)
            if rule.get("min") is not None:
                bad |= values < rule["min"]
            if rule.get("max") is not None:
                bad |= values > rule["max"]
            label = f"between {rule.get('min', '-inf')} and {rule.get('max', 'inf')}"
        elif kind == "allowed_values":
            allowed = list(rule.get("values", []))
            if pd.api.types.is_numeric_dtype(values):
                allowed_cmp = pd.to_numeric(pd.Series(allowed, dtype=object), errors="coerce").dropna().tolist()
                bad = values.notna() & ~values.isin(allowed_cmp)
            else:
                allowed_cmp = {str(v).strip() for v in allowed}
                bad = values.notna() & ~values.astype(str).str.strip().isin(allowed_cmp)
            label = f"one of {sorted(map(str, allowed))}"
        elif kind == "not_blank":
            bad = values.isna() | (values.astype(str).str.strip() == "")
            label = "never blank"
        elif kind == "unique":
            bad = values.notna() & values.duplicated(keep=False)
            label = "unique"
        else:
            result(rule, False, None, f"Unknown rule type '{kind}'. Use one of {RULE_TYPES}.")
            continue

        count = int(bad.sum())
        result(rule, count == 0, count,
               f"'{col}' should be {label}: " + ("all rows pass." if count == 0 else f"{count} rows break it."))
    return results
