# Utility functions for lightweight data cleaning agent

import re
import logging
import pandas as pd
from langchain_core.output_parsers import BaseOutputParser

logger = logging.getLogger(__name__)


class PythonOutputParser(BaseOutputParser):
    """Extract Python code from LLM responses."""
    
    def parse(self, text: str):
        """Extract code from ```python``` blocks or return text as-is."""
        python_code_match = re.search(r'```python(.*?)```', text, re.DOTALL)
        if python_code_match:
            return python_code_match.group(1).strip()
        return text


def get_dataframe_summary(df: pd.DataFrame) -> str:
    """
    Generate a simple summary of a DataFrame for the LLM.
    
    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to summarize.
    
    Returns
    -------
    str
        A text summary of the DataFrame.
    """
    missing_stats = (df.isna().sum() / len(df) * 100).sort_values(ascending=False)
    missing_summary = "\n".join([f"{col}: {val:.2f}%" for col, val in missing_stats.items()])
    
    column_types = "\n".join([f"{col}: {dtype}" for col, dtype in df.dtypes.items()])
    
    summary = f"""
        Dataset Summary:
        ----------------
        Column Data Types:
        {column_types}

        Missing Value Percentage:
        {missing_summary}"""

    return summary.strip()


NUMBER_PATTERN = re.compile(
    r"^[-+]?\$?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?%?$"  # 50000, $50,000, 1,250.75, 45%, -3.2
)
LEADING_ZERO = re.compile(r"^0\d")  # zip codes and IDs like 02134 or 0001
LONG_DIGITS = re.compile(r"^\+?\d{9,}$")  # phone numbers, card or account numbers: codes, not amounts
TIME_ONLY = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?\s*([AaPp][Mm])?$")  # 10:30, 10:30 PM: no date in them
ID_NAME = re.compile(r"(^|[^a-z])(id|sku|zip)([^a-z]|$)", re.IGNORECASE)  # id, emp_id, "Order ID", sku
CAMEL_ID = re.compile(r"[a-z](Id|ID)$")  # userId, orderID (case matters: "paid" is not an ID)
# Text that means "no value". pandas already treats "", "NA", "N/A", "null", "None", "NaN" as blank on load.
BLANK_MARKERS = ["-", "--", "?", "n.a.", "N.A."]
DAY_MONTH = re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}")


def _to_number(text: pd.Series):
    """Convert strings like "$1,250.50" or "45%" to numbers. Anything else becomes NaN."""
    valid = text.str.match(NUMBER_PATTERN)
    cleaned = text.where(valid).str.replace(r"[$,%]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def _date_order(text: pd.Series):
    """
    Decide if dates like 03/04/2020 are day-first or month-first.

    Returns True (day first), False (month first), or None (cannot tell, so do not convert).
    """
    parts = text.str.extract(DAY_MONTH).dropna().astype(int)
    if parts.empty:
        return False  # only ISO dates like 2020-03-04, order does not matter
    first_over_12 = (parts[0] > 12).any()
    second_over_12 = (parts[1] > 12).any()
    if first_over_12 and second_over_12:
        return None  # both orders appear: the column is inconsistent
    if first_over_12:
        return True
    if second_over_12:
        return False
    if (parts[0] == parts[1]).all():
        return False  # 05/05/2020 reads the same both ways
    return None  # every date fits both orders


def fix_data_types(df: pd.DataFrame, min_share: float = 0.9):
    """
    Turn text columns that really hold numbers or dates into real numbers or dates.

    Plain Python, so it does the same thing on every run (the LLM does not).
    A text column is converted only when at least `min_share` of its filled
    cells convert. Names, categories and free text are left alone.
    - Numbers: "$50,000", "1,250.75", "45%" (percent stays 0-100).
      Values with leading zeros (zip codes, IDs like 0001) stay text.
    - Dates: mixed formats are fine. For dates like 03/04/2020 the day/month
      order is worked out from the column; if it cannot be told, the column stays text.

    Returns
    -------
    (pd.DataFrame, list of str)
        The fixed copy, and one plain-English line per column that changed or was skipped.
    """
    df = df.copy()
    changes = []
    for col in df.columns:
        if df[col].dtype.kind not in "OSU":  # only text columns
            continue
        filled = df[col].notna() & (df[col].astype(str).str.strip() != "")
        if not filled.any():
            continue
        text = df.loc[filled, col].astype(str).str.strip()

        # Numbers stored as text
        numbers = _to_number(text)
        if numbers.notna().mean() >= min_share:
            if text.str.match(LEADING_ZERO).any():
                changes.append(f"{col}: kept as text (leading zeros, like a zip code or ID)")
                continue
            if ID_NAME.search(str(col)) or CAMEL_ID.search(str(col)):
                changes.append(f"{col}: kept as text (an ID: you never add up or average IDs)")
                continue
            if text.str.match(LONG_DIGITS).all():
                changes.append(f"{col}: kept as text (long digit codes, like phone or account numbers)")
                continue
            new_col = pd.Series(float("nan"), index=df.index, dtype="float64")  # space-only cells become blank
            new_col[filled] = numbers
            df[col] = new_col
            kind = "percent number (0-100)" if text.str.endswith("%").any() else "number"
            lost = int(numbers.isna().sum())
            changes.append(f"{col}: text -> {kind}" + (f" ({lost} unreadable cells, like {text[numbers.isna()].iloc[0]!r}, became blank)" if lost else ""))
            continue

        # Dates stored as text (a time alone, like 10:30, is not a date)
        if text.str.match(TIME_ONLY).all():
            continue
        dates = pd.to_datetime(text, errors="coerce", format="mixed")
        if dates.notna().mean() >= min_share:
            day_first = _date_order(text)
            if day_first is None:
                changes.append(f"{col}: kept as text (dates like 03/04 could be March 4 or April 3)")
                continue
            dates = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=day_first)
            if not pd.api.types.is_datetime64_any_dtype(dates):  # mixed time zones
                changes.append(f"{col}: kept as text (mixed time zones)")
                continue
            new_col = pd.Series(pd.NaT, index=df.index, dtype=dates.dtype)
            new_col[filled] = dates
            df[col] = new_col
            order = " (day first)" if day_first else ""
            lost = int(dates.isna().sum())
            changes.append(f"{col}: text -> date{order}" + (f" ({lost} unreadable cells, like {text[dates.isna()].iloc[0]!r}, became blank)" if lost else ""))

    return df, changes


def standardize_text(df: pd.DataFrame):
    """
    Tidy text columns that are still text after type fixing.
    - Trim spaces and collapse double spaces. Cells that are only spaces become blank.
    - Spellings that differ only by capital letters or spaces ("er", "ER ", "Er") become
      the most common spelling in that column. Different words are never merged.

    Returns
    -------
    (pd.DataFrame, list of str)
        The tidy copy, and one plain-English line per column that changed.
    """
    df = df.copy()
    changes = []
    for col in df.columns:
        if df[col].dtype.kind not in "OSU":
            continue
        filled = df[col].notna()
        text = df.loc[filled, col].astype(str).str.split().str.join(" ")
        blank = (text == "") | text.isin(BLANK_MARKERS)
        blanked = int(blank.sum())
        text = text.where(~blank, None)
        key = text.str.lower()
        # most common spelling per lower-case key (ties: the one seen first)
        counts = pd.DataFrame({"key": key, "text": text}).dropna().value_counts(sort=False)
        best = {}
        for (k, t), n in counts.items():
            if k not in best or n > best[k][1]:
                best[k] = (t, n)
        unified = key.map(lambda k: best[k][0] if k in best else None)
        has_digit = text.fillna("").str.contains(r"\d")
        unified = unified.where(~has_digit, text)  # codes like aB12 keep their exact spelling
        original = df.loc[filled, col].astype(str)
        merged = sorted({f"{x} -> {y}" for x, y in zip(text, unified) if x is not None and x != y})
        df[col] = df[col].astype(object)
        df.loc[filled, col] = unified.where(unified.notna(), None)
        if merged:
            shown = ", ".join(merged[:4]) + (f" and {len(merged) - 4} more" if len(merged) > 4 else "")
            changes.append(f"{col}: unified spelling ({shown})")
        elif (original != text.fillna("")).any():
            changes.append(f"{col}: tidied spaces" + (f" ({blanked} cells like '-' or '  ' became blank)" if blanked else ""))
    return df, changes


RANGE_BY_NAME = [  # (pattern in the column name, lowest, highest): limits nobody can be outside
    (re.compile(r"(^|[^a-z])age([^a-z]|$)", re.IGNORECASE), 0, 120),
    (re.compile(r"percent|pct|%", re.IGNORECASE), 0, 100),
]
SCALE_NAME = re.compile(r"rating|score|stars|grade|satisfaction|exam|midterm|final|test|quiz", re.IGNORECASE)
NO_VALUE_CODE = re.compile(r"^-?9{3,}(\.0+)?$")  # -999, 9999, 9999999: codes for "no value", not numbers


def _valid_range(col_name: str, values: pd.Series):
    """Work out the range a column must be in, or None. Rating-like columns use the scale most values fit (1-5, 1-10, 0-100)."""
    for pattern, low, high in RANGE_BY_NAME:
        if pattern.search(str(col_name)):
            return low, high
    if SCALE_NAME.search(str(col_name)) and (values >= 0).mean() >= 0.8:
        for high in (5, 10, 100):
            if ((values >= 0) & (values <= high)).mean() >= 0.8:  # most values fit; the rest are typos
                return (1 if (values >= 1).mean() >= 0.8 and high <= 10 else 0), high
    return None


def fix_impossible_values(df: pd.DataFrame):
    """
    Numbers outside the range a column must be in (an age of 250, a 1-5 rating of 7 or 50)
    are typos. They become blank, so they are filled like any other blank.

    Returns
    -------
    (pd.DataFrame, list of str)
    """
    df = df.copy()
    changes = []
    for col in df.select_dtypes("number").columns:
        values = df[col].dropna()
        if values.empty or pd.api.types.is_bool_dtype(values):
            continue
        # "No value" codes like -999 or 9999999, when far outside the rest of the column
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        far = (df[col] < q1 - 3 * (q3 - q1)) | (df[col] > q3 + 3 * (q3 - q1))
        code = df[col].notna() & far & df[col].map(lambda v: pd.notna(v) and float(v).is_integer() and bool(NO_VALUE_CODE.match(str(int(v)))))
        if code.any():
            shown = ", ".join((f"{float(v):,.0f}" if float(v).is_integer() else f"{float(v):,}") for v in df.loc[code, col].drop_duplicates().head(5))
            df.loc[code, col] = float("nan")
            changes.append(f"{col}: {int(code.sum())} value(s) ({shown}) are codes for 'no value', "
                           "so they were treated as blank and filled")
            values = df[col].dropna()
            if values.empty:
                continue
        limits = _valid_range(col, values)
        if limits is None:
            continue
        low, high = limits
        bad = df[col].notna() & ((df[col] < low) | (df[col] > high))
        if bad.any():
            shown = ", ".join((f"{float(v):,.0f}" if float(v).is_integer() else f"{float(v):,}") for v in df.loc[bad, col].drop_duplicates().head(5))
            df.loc[bad, col] = float("nan")
            changes.append(f"{col}: {int(bad.sum())} impossible value(s) ({shown}) are outside {low} to {high}, "
                           "so they were treated as typos and filled like a blank")
    return df, changes


def remove_near_duplicates(df: pd.DataFrame, max_rows: int = 20000):
    """
    Remove rows that are copies of another row except for blank cells
    (Grace Lee twice, once with her age missing). The most complete row is kept.

    Returns
    -------
    (pd.DataFrame, list of str)
    """
    if len(df) > max_rows or not df.isna().any().any():
        return df, []
    filled = df.notna().sum(axis=1)
    order = filled.sort_values(ascending=False, kind="stable").index  # most complete first
    kept, dropped = [], []
    for i in order:
        row = df.loc[i]
        cols = row.index[row.notna()]
        is_copy = False
        for k in kept:
            other = df.loc[k, cols]
            if other.notna().all() and (other.astype(str) == row[cols].astype(str)).all():
                is_copy = True
                break
        (dropped if is_copy and row.isna().any() else kept).append(i)
    if not dropped:
        return df, []
    return df.drop(index=dropped), [f"rows: removed {len(dropped)} row(s) that copied another row except for blank cells"]


def choose_imputation(df: pd.DataFrame, max_missing: float = 0.4, max_guess: float = 0.15):
    """
    Pick how to fill the blanks in each column, and the exact value to use.

    Plain Python, so the choice is the same on every run and can be checked.
    - Numbers: median if the column has outliers or is lopsided (skewed), otherwise mean.
      Outliers use the IQR rule: below Q1 - 1.5*IQR or above Q3 + 1.5*IQR.
    - Text: mode (most common value). If 90%+ of values are unique (names, emails, IDs),
      copying another row's value would invent data, so blanks stay blank. If more than
      `max_guess` of the column is blank, one common value would be a guess for too many
      rows (an insurance status, a letter grade), so blanks stay blank.
    - Dates: left blank. We never invent a date.
    Columns over `max_missing` are skipped, because they will be dropped.

    Returns
    -------
    dict
        column -> {"method", "value", "reason"}, only for columns with blanks.
    """
    plan = {}
    for col in df.columns:
        values = df[col].dropna()
        blanks = int(df[col].isna().sum())
        if blanks == 0 or values.empty or df[col].isna().mean() > max_missing:
            continue

        if pd.api.types.is_datetime64_any_dtype(df[col]):
            middle = values.median().normalize()  # the same value df[col].median() gives, without the time
            plan[col] = {"method": "median", "value": middle,
                         "reason": "the middle date, so no row is left without one"}
        elif pd.api.types.is_numeric_dtype(df[col]) and (ID_NAME.search(str(col)) or CAMEL_ID.search(str(col))) and values.is_unique:
            plan[col] = {"method": "unknown", "value": "Unknown",
                         "reason": "it looks like an ID, so a made-up number would be wrong"}
        elif pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            q1, q3 = values.quantile(0.25), values.quantile(0.75)
            iqr = q3 - q1
            outliers = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
            skew = float(values.skew()) if len(values) > 2 else 0.0
            if outliers or abs(skew) > 1:
                why = f"{outliers} outlier(s)" if outliers else f"lopsided data (skew {skew:.1f})"
                plan[col] = {"method": "median", "value": float(values.median()),
                             "reason": f"{why}, so the middle value is safer than the average"}
            else:
                plan[col] = {"method": "mean", "value": float(values.mean()),
                             "reason": "no outliers, so the average is fine"}
        else:
            if values.nunique() >= 0.9 * len(values) and (len(values) >= 10 or values.is_unique):
                plan[col] = {"method": "unknown", "value": "Unknown",
                             "reason": "almost every value is unique (like names or emails), so copying another row's would be wrong"}
            elif df[col].isna().mean() > max_guess:
                plan[col] = {"method": "unknown", "value": "Unknown",
                             "reason": f"{df[col].isna().mean():.0%} blank is too many to guess with the most common value"}
            else:
                value = values.mode().iloc[0]
                plan[col] = {"method": "mode", "value": value.item() if hasattr(value, "item") else value,
                             "reason": "most common value for a category"}
    return plan


def format_imputation_plan(plan: dict) -> str:
    """Turn the plan into lines for the LLM prompt."""
    if not plan:
        return "No column needs filling."
    lines = []
    for col, p in plan.items():
        if p["method"] == "leave_blank":
            lines.append(f"- {col}: leave blanks as they are")
        else:
            how = {"median": f"df['{col}'].median()", "mean": f"df['{col}'].mean()",
                   "mode": f"df['{col}'].mode()[0]", "unknown": "the text 'Unknown'"}[p["method"]]
            lines.append(f"- {col}: fill blanks with the {p['method']}, computed from the data: {how}")
    return "\n".join(lines)


def decimals_used(values: pd.Series, max_decimals: int = 10) -> int:
    """How many decimals a column of numbers really uses (50000 -> 0, 4.5 -> 1, 0.0000002 -> 7)."""
    for d in range(max_decimals + 1):
        scaled = values.astype(float) * (10 ** d)
        if ((scaled - scaled.round()).abs() <= 1e-9 * scaled.abs() + 1e-12).all():
            return d
    return max_decimals


def round_like_original(cleaned: pd.DataFrame, original: pd.DataFrame) -> pd.DataFrame:
    """
    Round only the cells that were blank and got filled, to the decimals the column used.

    Filling blanks with the mean creates values like age 33.06 or salary
    58423.913. If every original age was a whole number, the filled ages
    become whole numbers too. Cells that were already filled are never touched,
    so a user's own transformation (like scaling) is kept.
    """
    cleaned = cleaned.copy()
    if not cleaned.index.isin(original.index).all():
        return cleaned  # rows were relabelled; we cannot tell which cells were filled
    for col in cleaned.columns:
        if col not in original.columns:
            continue
        filled_rows = original.index[original[col].isna()].intersection(cleaned.index)
        # Dates: if the original dates had no time of day, drop the time the filling created
        if pd.api.types.is_datetime64_any_dtype(cleaned[col]) and pd.api.types.is_datetime64_any_dtype(original[col]):
            ref = original[col].dropna()
            if not ref.empty and (ref == ref.dt.normalize()).all() and len(filled_rows):
                cleaned.loc[filled_rows, col] = cleaned.loc[filled_rows, col].dt.normalize()
            continue
        if not pd.api.types.is_numeric_dtype(cleaned[col]) or pd.api.types.is_bool_dtype(cleaned[col]):
            continue
        reference = original[col].dropna()
        if reference.empty or not pd.api.types.is_numeric_dtype(reference):
            continue
        decimals = decimals_used(reference)
        if len(filled_rows):
            cleaned.loc[filled_rows, col] = cleaned.loc[filled_rows, col].round(decimals)
        # Whole-number columns become integers (age 33, not 33.0), if nothing else changed that
        if decimals == 0 and cleaned[col].notna().all() and (cleaned[col] % 1 == 0).all():
            cleaned[col] = cleaned[col].astype("int64")
    return cleaned


def execute_agent_code(state, data_key, code_snippet_key, result_key, error_key, agent_function_name):
    """
    Execute the generated agent code on the data.
    
    Parameters
    ----------
    state : dict
        The current state containing data and code.
    data_key : str
        Key in state where the input data is stored.
    code_snippet_key : str
        Key in state where the generated code is stored.
    result_key : str
        Key to store the result in.
    error_key : str
        Key to store any error message in.
    agent_function_name : str
        Name of the function to execute from the generated code.
    
    Returns
    -------
    dict
        Dictionary with result and error keys.
    """
    logger.info("Executing agent code")
    
    data = state.get(data_key)
    agent_code = state.get(code_snippet_key)
    df = pd.DataFrame.from_dict(data)
    
    # Execute the LLM-generated code in a separate namespace.
    # Warning: this is NOT a sandbox. The code can do anything Python can (files, network).
    agent_error = None
    result = None
    try:
        # Inside the try so a syntax error or a missing function goes to the retry loop
        # instead of crashing the app.
        namespace = {}
        exec(agent_code, namespace)  # one namespace, so helper functions and top-level imports work

        agent_function = namespace.get(agent_function_name)
        if not agent_function or not callable(agent_function):
            raise ValueError(f"Function '{agent_function_name}' not found in generated code.")

        result = agent_function(df)
        if not isinstance(result, pd.DataFrame):
            raise ValueError(f"Function '{agent_function_name}' must return a DataFrame, got {type(result).__name__}.")
        result = result.to_dict()
    except Exception as e:
        result = None
        logger.error(f"Execution failed: {e}")
        agent_error = f"An error occurred during data cleaning: {str(e)}"
    
    return {result_key: result, error_key: agent_error}


def fix_agent_code(state, code_snippet_key, error_key, llm, prompt_template, function_name, retry_count_key="retry_count"):
    """
    Fix errors in the generated agent code using the LLM.
    
    Parameters
    ----------
    state : dict
        The current state containing code and error information.
    code_snippet_key : str
        Key in state where the broken code is stored.
    error_key : str
        Key in state where the error message is stored.
    llm : LLM
        The language model to use for fixing the code.
    prompt_template : str
        Template for the fix prompt (should have {code_snippet}, {error}, {function_name} placeholders).
    function_name : str
        Name of the function being fixed.
    retry_count_key : str, optional
        Key in state for tracking retry count. Defaults to "retry_count".
    
    Returns
    -------
    dict
        Dictionary with updated code, cleared error, and incremented retry count.
    """
    logger.info("Fixing agent code")
    logger.debug(f"Retry count: {state.get(retry_count_key)}")
    
    code_snippet = state.get(code_snippet_key)
    error_message = state.get(error_key)
    
    # Create the fix prompt
    prompt = prompt_template.format(
        code_snippet=code_snippet,
        error=error_message,
        function_name=function_name,
    )
    
    # Get fixed code from LLM
    response = (llm | PythonOutputParser()).invoke(prompt)
    
    return {
        code_snippet_key: response,
        error_key: None,
        retry_count_key: state.get(retry_count_key) + 1
    }
