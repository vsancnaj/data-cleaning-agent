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


def fix_data_types(df: pd.DataFrame, min_share: float = 0.9):
    """
    Turn text columns that really hold numbers or dates into real numbers or dates.

    Plain Python, so it does the same thing on every run (the LLM does not).
    A text column is converted only when at least `min_share` of its filled
    cells convert. Names, categories and free text are left alone.

    Returns
    -------
    (pd.DataFrame, list of str)
        The fixed copy, and one plain-English line per column that changed.
    """
    df = df.copy()
    changes = []
    for col in df.columns:
        if df[col].dtype.kind not in "OSU":  # only text columns
            continue
        filled = df[col].notna()
        if not filled.any():
            continue
        text = df.loc[filled, col].astype(str).str.strip()

        # Numbers stored as text, like "$50,000"
        numbers = pd.to_numeric(text.str.replace(r"[$,\s]", "", regex=True), errors="coerce")
        if numbers.notna().mean() >= min_share:
            new_col = pd.Series(float("nan"), index=df.index, dtype="float64")
            new_col[filled] = numbers
            df[col] = new_col
            lost = int(numbers.isna().sum())
            changes.append(f"{col}: text -> number" + (f" ({lost} unreadable cells became blank)" if lost else ""))
            continue

        # Dates stored as text, like "2021-03-15" or "03/22/2019"
        dates = pd.to_datetime(text, errors="coerce", format="mixed")
        if dates.notna().mean() >= min_share:
            new_col = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
            new_col[filled] = dates
            df[col] = new_col
            lost = int(dates.isna().sum())
            changes.append(f"{col}: text -> date" + (f" ({lost} unreadable cells became blank)" if lost else ""))

    return df, changes


def choose_imputation(df: pd.DataFrame, max_missing: float = 0.4):
    """
    Pick how to fill the blanks in each column, and the exact value to use.

    Plain Python, so the choice is the same on every run and can be checked.
    - Numbers: median if the column has outliers or is lopsided (skewed), otherwise mean.
      Outliers use the IQR rule: below Q1 - 1.5*IQR or above Q3 + 1.5*IQR.
    - Text: mode (most common value). If 90%+ of values are unique (names, IDs),
      copying another row's value would be wrong, so blanks become "Unknown".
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
            plan[col] = {"method": "leave_blank", "value": None, "reason": "dates are never invented"}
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
            if values.nunique() >= 0.9 * len(values):
                plan[col] = {"method": "constant", "value": "Unknown",
                             "reason": "mostly unique values (like names), so copying another row would be wrong"}
            else:
                plan[col] = {"method": "mode", "value": values.mode().iloc[0],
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
            lines.append(f"- {col}: fill blanks with {p['value']!r} ({p['method']})")
    return "\n".join(lines)


def _decimals_used(values: pd.Series, max_decimals: int = 6) -> int:
    """How many decimals a column of numbers really uses (50000 -> 0, 4.5 -> 1)."""
    for d in range(max_decimals + 1):
        scaled = values * (10 ** d)
        if (scaled - scaled.round()).abs().max() < 1e-6:
            return d
    return max_decimals


def round_like_original(cleaned: pd.DataFrame, original: pd.DataFrame) -> pd.DataFrame:
    """
    Round each number column to the decimals its original values used.

    Filling blanks with the mean creates values like age 33.06 or salary
    58423.913. If every original age was a whole number, the cleaned ages
    become whole numbers too.
    """
    cleaned = cleaned.copy()
    for col in cleaned.columns:
        if col not in original.columns:
            continue
        # Dates: if the original dates had no time of day, drop any time the filling created
        if pd.api.types.is_datetime64_any_dtype(cleaned[col]) and pd.api.types.is_datetime64_any_dtype(original[col]):
            ref = original[col].dropna()
            if not ref.empty and (ref == ref.dt.normalize()).all():
                cleaned[col] = cleaned[col].dt.normalize()
            continue
        if not pd.api.types.is_numeric_dtype(cleaned[col]) or pd.api.types.is_bool_dtype(cleaned[col]):
            continue
        reference = original[col].dropna()
        if reference.empty or not pd.api.types.is_numeric_dtype(reference):
            continue
        decimals = _decimals_used(reference)
        if decimals == 0:
            rounded = cleaned[col].round()
            cleaned[col] = rounded.astype("int64") if rounded.notna().all() else rounded.astype("Int64")
        else:
            cleaned[col] = cleaned[col].round(decimals)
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
        local_vars = {}
        global_vars = {}
        exec(agent_code, global_vars, local_vars)

        agent_function = local_vars.get(agent_function_name)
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
