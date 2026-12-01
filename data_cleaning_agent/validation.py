"""
Validation: plain-Python checks that run after the LLM's cleaning code.

Two kinds of checks:

1. Built-in checks (check_cleaning) always run. They catch code that ran
   without crashing but did the wrong thing, like erasing a column or
   breaking the 40% missing-values rule. A "fail" is sent back to the LLM
   so it can fix its code.

2. Custom rules (check_rules) are chosen by the user. Each rule is plain
   data, no code. They check facts about the data and are reported to the
   user, not sent back to the LLM.

    {"column": "age", "type": "range", "min": 18, "max": 70}
    {"column": "department", "type": "allowed_values", "values": ["Sales", "IT"]}
    {"column": "name", "type": "not_blank"}
    {"column": "employee_id", "type": "unique"}
"""

import pandas as pd

RULE_TYPES = ["range", "allowed_values", "not_blank", "unique"]


def _issue(severity, check, column, message):
    return {"severity": severity, "check": check, "column": column, "message": message}


def check_cleaning(before: pd.DataFrame, after: pd.DataFrame, max_missing: float = 0.4, strict_columns: bool = True,
                   imputation_plan: dict = None):
    """
    Compare the data before and after cleaning.

    Parameters
    ----------
    before : pd.DataFrame
        Data the LLM's code received (types already fixed).
    after : pd.DataFrame
        Data the LLM's code returned (numbers already rounded).
    max_missing : float, default 0.4
        Columns with a larger share of missing values should be dropped, and only those.
    strict_columns : bool, default True
        When False (the user gave custom instructions), column problems are warnings, not failures.
    imputation_plan : dict, optional
        From utils.choose_imputation. Checks the blanks were filled with the planned values.

    Returns
    -------
    list of dict
        Each issue has severity ("fail" or "warn"), check, column and message.
    """
    issues = []
    if after is None or after.empty:
        return [_issue("fail", "empty_result", None, "The cleaned data is empty.")]

    # Rows: only duplicates should be removed (5% slack for rows that became duplicates after filling)
    rows_removed = len(before) - len(after)
    allowed = int(before.duplicated().sum()) + int(0.05 * len(before))
    if rows_removed > allowed:
        issues.append(_issue("fail", "rows_lost", None,
            f"{rows_removed} rows were removed, but only {int(before.duplicated().sum())} were duplicates."))

    column_severity = "fail" if strict_columns else "warn"
    for col in before.columns:
        missing = before[col].isna().mean()
        if col not in after.columns:
            if missing <= max_missing:
                issues.append(_issue(column_severity, "column_dropped", col,
                    f"Column '{col}' was dropped but is only {missing:.0%} missing (limit {max_missing:.0%})."))
            continue
        if missing > max_missing:
            issues.append(_issue(column_severity, "column_kept", col,
                f"Column '{col}' was kept but is {missing:.0%} missing (limit {max_missing:.0%})."))

        # A column must never lose real values (compare counts: removed duplicates change percentages)
        blanks_before, blanks_after = int(before[col].isna().sum()), int(after[col].isna().sum())
        if blanks_after > blanks_before:
            issues.append(_issue("fail", "values_erased", col,
                f"Column '{col}' has more blanks after cleaning ({blanks_after}) than before ({blanks_before})."))

        # Numbers and dates must not turn back into text
        was_typed = pd.api.types.is_numeric_dtype(before[col]) or pd.api.types.is_datetime64_any_dtype(before[col])
        if was_typed and after[col].dtype == object:
            issues.append(_issue("fail", "type_lost", col,
                f"Column '{col}' was {before[col].dtype} and became text."))

        # Blanks left behind (dates are allowed to stay blank: we never invent a date)
        left = int(after[col].isna().sum())
        if left and not pd.api.types.is_datetime64_any_dtype(after[col]):
            issues.append(_issue("warn", "blanks_left", col, f"Column '{col}' still has {left} blank cells."))

    issues += _check_imputation(before, after, imputation_plan or {}, column_severity)
    return issues


def _check_imputation(before, after, plan, severity):
    """Were the blanks filled with the planned value (median, mean, mode...)?"""
    issues = []
    if not after.index.isin(before.index).all():
        return [_issue("warn", "fill_not_checked", None, "Row labels changed, so the fill values could not be checked.")]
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
        if isinstance(expected, (int, float)):
            numbers = pd.to_numeric(filled, errors="coerce")
            tolerance = max(0.5, 0.01 * abs(expected))  # rounding happens after filling
            wrong = numbers.isna() | ((numbers - expected).abs() > tolerance)
        else:
            wrong = filled != expected
        if wrong.any():
            got = filled[wrong].iloc[0]
            issues.append(_issue(severity, "fill_wrong", col,
                f"Column '{col}': blanks should be filled with {expected!r} ({p['method']}), but got {got!r}."))
    return issues


def check_rules(df: pd.DataFrame, rules: list):
    """
    Check the user's custom rules on the cleaned data.

    Returns
    -------
    list of dict
        One result per rule: the rule, passed (bool), bad_rows (count) and message.
    """
    results = []
    for rule in rules or []:
        col, kind = rule.get("column"), rule.get("type")
        if col not in df.columns:
            results.append({"rule": rule, "passed": False, "bad_rows": None, "message": f"Column '{col}' is not in the cleaned data."})
            continue
        values = df[col]

        if kind == "range":
            numbers = pd.to_numeric(values, errors="coerce")
            bad = numbers.isna() & values.notna()  # text in a number rule
            if rule.get("min") is not None:
                bad |= numbers < rule["min"]
            if rule.get("max") is not None:
                bad |= numbers > rule["max"]
            label = f"between {rule.get('min', '-inf')} and {rule.get('max', 'inf')}"
        elif kind == "allowed_values":
            allowed = set(rule.get("values", []))
            bad = values.notna() & ~values.isin(allowed)
            label = f"one of {sorted(allowed)}"
        elif kind == "not_blank":
            bad = values.isna()
            label = "never blank"
        elif kind == "unique":
            bad = values.notna() & values.duplicated(keep=False)
            label = "unique"
        else:
            results.append({"rule": rule, "passed": False, "bad_rows": None, "message": f"Unknown rule type '{kind}'. Use one of {RULE_TYPES}."})
            continue

        count = int(bad.sum())
        message = f"'{col}' should be {label}: " + ("all rows pass." if count == 0 else f"{count} rows break it.")
        results.append({"rule": rule, "passed": count == 0, "bad_rows": count, "message": message})
    return results
