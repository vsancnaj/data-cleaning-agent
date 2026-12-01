"""
Tests for the data cleaning agent. Free to run: a fake LLM returns fixed code,
so no OpenAI key or API calls are needed.

    poetry run pytest
"""

import warnings

import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from data_cleaning_agent import LightweightDataCleaningAgent
from data_cleaning_agent.utils import choose_imputation, fix_data_types, round_like_original
from data_cleaning_agent.validation import check_cleaning, check_rules

warnings.filterwarnings("ignore")

MESSY = "data/messy_test_data.csv"


def fake_code(body: str) -> str:
    """Wrap a function body the way the LLM answers."""
    return f"```python\ndef data_cleaner(data_raw):\n    import pandas as pd\n    df = data_raw.copy()\n{body}\n    return df\n```"


# Follows the fill plan for the messy file, computing each value from the data
GOOD = fake_code(
    "    df = df.loc[:, df.isna().mean() <= 0.4]\n"
    "    for col, how in {'age': 'median', 'salary': 'mean', 'rating': 'mean'}.items():\n"
    "        df[col] = df[col].fillna(getattr(df[col], how)())\n"
    "    df['city'] = df['city'].fillna(df['city'].mode()[0])\n"
    "    df = df.drop_duplicates()"
)
# The real bug gpt-4o-mini wrote: thresh keeps columns up to 60% empty
THRESH_BUG = GOOD.replace("df.loc[:, df.isna().mean() <= 0.4]", "df.dropna(thresh=0.4 * len(df), axis=1)")
# Fills age with the average, which the 250 outlier pulls up to 45
USES_MEAN = GOOD.replace("{'age': 'median'", "{'age': 'mean'")
SYNTAX_ERROR = "```python\ndef data_cleaner(data_raw)\n    return data_raw\n```"


def run(responses, **kwargs):
    agent = LightweightDataCleaningAgent(model=FakeListChatModel(responses=responses))
    agent.invoke_agent(data_raw=pd.read_csv(MESSY, dtype=str), **kwargs)
    return agent


# ---------- the workflow ----------

def test_good_code_passes_first_time():
    agent = run([GOOD])
    assert agent.response["retry_count"] == 0
    assert agent.response["data_cleaner_error"] is None
    cleaned = agent.get_data_cleaned()
    assert "bonus" not in cleaned.columns  # 50% empty, dropped
    charlie = cleaned[cleaned["name"] == "Charlie Davis"].iloc[0]
    assert charlie["age"] == 34  # median, not the outlier-pulled mean


def test_thresh_bug_is_caught_and_fixed():
    agent = run([THRESH_BUG, GOOD])
    assert agent.response["retry_count"] == 1
    assert agent.response["data_cleaner_error"] is None


def test_mean_instead_of_median_is_caught():
    agent = run([USES_MEAN, GOOD])
    assert agent.response["retry_count"] == 1


def test_syntax_error_retries_instead_of_crashing():
    agent = run([SYNTAX_ERROR, GOOD])
    assert agent.response["retry_count"] == 1
    assert agent.response["data_cleaner_error"] is None


def test_gives_up_after_max_retries():
    agent = run([THRESH_BUG] * 4)
    assert agent.response["retry_count"] == 3
    assert "bonus" in agent.response["data_cleaner_error"]


def test_custom_rules_are_reported():
    rules = [{"column": "age", "type": "range", "min": 18, "max": 70},
             {"column": "department", "type": "allowed_values", "values": ["Sales", "Marketing", "IT", "HR"]}]
    report = run([GOOD], validation_rules=rules).get_validation_report()
    assert [r["bad_rows"] for r in report["rules"]] == [1, 1]  # age 250, "Finance"


# ---------- data types ----------

@pytest.fixture
def typed():
    df = pd.DataFrame({
        "zip": ["02134", "10001", "60601", None], "money": ["$1,250.50", "$300", "$45,000", None],
        "pct": ["45%", "30%", None, "12%"], "euro": ["1,5", "2,5", "3,0", "4,0"],
        "dmy": ["13/02/2020", "01/03/2020", "05/04/2020", None], "mdy": ["02/13/2020", "03/01/2020", "04/05/2020", None],
        "ambiguous": ["01/02/2020", "03/04/2020", "05/06/2020", None], "name": ["Ann", "Bo", "Cy", "Di"],
    })
    return fix_data_types(df)[0]


def test_leading_zeros_stay_text(typed):
    assert typed["zip"].iloc[0] == "02134"


def test_money_and_percent_become_numbers(typed):
    assert typed["money"].iloc[0] == 1250.5
    assert typed["pct"].iloc[0] == 45.0


def test_european_decimals_are_not_misread(typed):
    assert typed["euro"].dtype == object


def test_day_and_month_order(typed):
    assert typed["dmy"].iloc[1] == pd.Timestamp("2020-03-01")
    assert typed["mdy"].iloc[1] == pd.Timestamp("2020-03-01")
    assert typed["ambiguous"].dtype == object


def test_names_untouched(typed):
    assert typed["name"].tolist() == ["Ann", "Bo", "Cy", "Di"]


# ---------- filling and rounding ----------

def test_median_when_outliers_mean_otherwise():
    df = pd.DataFrame({"age": [30, 31, 32, 33, 250, None], "score": [1.0, 2.0, 3.0, 4.0, 5.0, None]})
    plan = choose_imputation(df)
    assert plan["age"]["method"] == "median"
    assert plan["score"]["method"] == "mean"


def test_unique_text_is_left_blank():
    df = pd.DataFrame({"email": [f"p{i}@x.com" for i in range(12)] + [None]})
    assert choose_imputation(df)["email"]["method"] == "leave_blank"


def test_rounding_only_touches_filled_cells():
    original = pd.DataFrame({"age": [30.0, None, 40.0], "z": [10.0, None, 30.0]})
    cleaned = pd.DataFrame({"age": [30.0, 33.06, 40.0], "z": [-1.22, 0.0, 1.22]})
    rounded = round_like_original(cleaned, original)
    assert rounded["age"].tolist() == [30, 33, 40]
    assert rounded["z"].iloc[0] == -1.22  # a user's scaling is kept


# ---------- checks ----------

def test_custom_instructions_turn_failures_into_warnings():
    before = pd.DataFrame({"age": [25.0, 35.0, 45.0, 55.0]})
    after = before[before["age"] >= 30]
    assert any(i["severity"] == "fail" for i in check_cleaning(before, after, strict=True))
    assert all(i["severity"] == "warn" for i in check_cleaning(before, after, strict=False))


def test_rule_types():
    df = pd.DataFrame({"n": [1, 2, 3], "s": ["a", " ", "b"]})
    results = check_rules(df, [
        {"column": "n", "type": "allowed_values", "values": ["1", "2", 3]},
        {"column": "s", "type": "not_blank"},
        {"column": "s", "type": "range", "min": 0, "max": 1},
        {"column": "missing", "type": "unique"},
    ])
    assert results[0]["passed"]
    assert results[1]["bad_rows"] == 1
    assert results[2]["bad_rows"] is None and "not a number column" in results[2]["message"]
    assert not results[3]["passed"]


def test_outliers_are_flagged_not_changed():
    from data_cleaning_agent.validation import find_outliers
    df = pd.DataFrame({"age": [30, 31, 32, 33, 34, 250], "score": [1, 2, 3, 4, 5, 6]})
    found = find_outliers(df)
    assert [o["column"] for o in found] == ["age"] and found[0]["examples"] == [250]
    assert df["age"].iloc[-1] == 250


# ---------- found by the independent audit (any CSV, not just ours) ----------

def test_ids_and_unique_names_are_never_invented():
    df = pd.DataFrame({"emp_id": [1001.0, 1002.0, None, 1004.0], "name": ["Zoe", "Amy", None, "Bob"],
                       "score": [5.0, 6.0, 7.0, 8.0]})
    plan = choose_imputation(df)
    assert plan["emp_id"]["method"] == "leave_blank"
    assert plan["name"]["method"] == "leave_blank"


def test_categories_with_many_blanks_are_not_guessed():
    df = pd.DataFrame({"insured": ["yes", "no", "no", None, None, "yes", "no", None, "no", "yes"]})
    assert choose_imputation(df)["insured"]["method"] == "leave_blank"  # 30% blank


def test_phone_numbers_and_times_stay_text():
    df = pd.DataFrame({"phone": ["5551234567", "5559876543", "5550001111"], "start": ["10:30", "11:45", "9:00 PM"]})
    typed, _ = fix_data_types(df)
    assert typed["phone"].dtype == object and typed["start"].dtype == object


def test_spelling_variants_are_unified():
    from data_cleaning_agent.utils import standardize_text
    df = pd.DataFrame({"dept": ["ER", "er", "ER ", "Cardiology", "cardiology", "Cardiology", "-", "  "]})
    tidy, changes = standardize_text(df)
    assert tidy["dept"].tolist()[:6] == ["ER", "ER", "ER", "Cardiology", "Cardiology", "Cardiology"]
    assert tidy["dept"].iloc[6:].isna().all() and changes


def test_duplicates_made_by_filling_are_not_a_false_failure():
    # 3 rows are twins of another row once their blank is filled with "x" (30% blank, under the limit)
    before = pd.DataFrame({"a": ["x", None] * 3 + ["x", "y", "x", "y"], "i": ["0", "0", "1", "1", "2", "2", "3", "4", "5", "6"]})
    plan = {"a": {"method": "mode", "value": "x", "reason": ""}}
    after = before.fillna({"a": "x"}).drop_duplicates()
    assert not [i for i in check_cleaning(before, after, imputation_plan=plan) if i["severity"] == "fail"]


def test_duplicates_left_behind_fail():
    before = pd.DataFrame({"a": [1.0, 1.0, 2.0]})
    assert any(i["check"] == "duplicates_left" for i in check_cleaning(before, before.copy()))


def test_llm_code_with_a_helper_function_runs():
    helper = "```python\ndef helper(df):\n    return df.drop_duplicates()\n\n" + GOOD.split("```python\n")[1].replace(
        "    df = df.drop_duplicates()", "    df = helper(df)")
    agent = run([helper])
    assert agent.response["data_cleaner_error"] is None


# ---------- found by the second audit ----------

def test_counts_are_not_mistaken_for_ids():
    df = pd.DataFrame({"Number of Employees": [10.0, 25.0, 30.0, None, 40.0], "paid": [1.0, 2.0, 3.0, None, 5.0],
                       "Order ID": [1.0, 2.0, 3.0, None, 5.0], "userId": [1.0, 2.0, 3.0, None, 5.0]})
    methods = {c: p["method"] for c, p in choose_imputation(df).items()}
    assert methods == {"Number of Employees": "mean", "paid": "mean", "Order ID": "leave_blank", "userId": "leave_blank"}


def test_codes_with_digits_keep_their_spelling():
    from data_cleaning_agent.utils import standardize_text
    assert standardize_text(pd.DataFrame({"sku": ["aB12", "AB12", "AB12"]}))[0]["sku"].tolist() == ["aB12", "AB12", "AB12"]


def test_space_only_cell_does_not_block_a_number_column():
    assert fix_data_types(pd.DataFrame({"n": ["1", "2", "  ", "4", "5"]}))[0]["n"].dtype == "float64"
