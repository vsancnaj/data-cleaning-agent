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
    "    for col, how in {'age': 'mean', 'salary': 'mean', 'rating': 'mean', 'hire_date': 'median'}.items():\n"
    "        df[col] = df[col].fillna(getattr(df[col], how)())\n"
    "    df['city'] = df['city'].fillna(df['city'].mode()[0])\n"
    "    df = df.drop_duplicates()"
)
# The real bug gpt-4o-mini wrote: thresh keeps columns up to 60% empty
THRESH_BUG = GOOD.replace("df.loc[:, df.isna().mean() <= 0.4]", "df.dropna(thresh=0.4 * len(df), axis=1)")
# Fills age with the most common value instead of the planned average
WRONG_FILL = GOOD.replace("{'age': 'mean'", "{'age': 'max'")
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
    assert charlie["age"] == 35  # the average once the impossible 250 is treated as a typo
    assert int(cleaned.isna().sum().sum()) == 0  # no blank cells left
    assert 250 not in cleaned["age"].tolist()


def test_thresh_bug_is_caught_and_fixed():
    agent = run([THRESH_BUG, GOOD])
    assert agent.response["retry_count"] == 1
    assert agent.response["data_cleaner_error"] is None


def test_wrong_fill_value_is_caught():
    agent = run([WRONG_FILL, GOOD])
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
    assert [r["bad_rows"] for r in report["rules"]] == [0, 1]  # age 250 was already fixed as a typo; "Finance"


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


def test_unique_text_gets_unknown():
    df = pd.DataFrame({"email": [f"p{i}@x.com" for i in range(12)] + [None]})
    assert choose_imputation(df)["email"]["method"] == "unknown"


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
    assert plan["emp_id"]["method"] == "leave_blank"  # a number column cannot hold "Unknown"; CSVs keep IDs as text
    assert plan["name"]["method"] == "unknown"


def test_categories_with_many_blanks_are_not_guessed():
    df = pd.DataFrame({"insured": ["yes", "no", "no", None, None, "yes", "no", None, "no", "yes"]})
    assert choose_imputation(df)["insured"]["method"] == "unknown"  # 30% blank: too many to guess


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


# ---------- no blanks, no copies, no impossible values ----------

def test_impossible_values_become_typos():
    from data_cleaning_agent.utils import fix_impossible_values
    df = pd.DataFrame({"rating": [4.0, 3.5, 5.0, 7.0, 50.0, 4.5, 2.0, 3.0, 4.0, 5.0, 1.0],
                       "age": [30.0, 250.0, 40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0],
                       "salary": [50000.0, 900000.0, 51000.0, 52000.0, 53000.0, 54000.0, 55000.0, 56000.0, 57000.0, 58000.0, 59000.0]})
    fixed, changes = fix_impossible_values(df)
    assert fixed["rating"].isna().sum() == 2 and fixed["age"].isna().sum() == 1
    assert fixed["salary"].notna().all()  # a big salary is unusual, not impossible: kept and only flagged


def test_rows_that_differ_only_by_blanks_are_one_row():
    from data_cleaning_agent.utils import remove_near_duplicates
    names = ["Grace Lee", "Bo Chen", "Ann Diaz", "Cy Ford", "Di Gray", "Grace Lee"]
    df = pd.DataFrame({"name": names, "age": [30.0, 41.0, 29.0, 35.0, 50.0, None], "city": ["Austin"] * 6})
    out, changes = remove_near_duplicates(df)
    assert out["name"].tolist() == names[:5] and out["age"].notna().all() and changes
    # the same full record twice plus a copy with a blank: the blank copy still merges
    twice = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    assert len(remove_near_duplicates(twice)[0]) == 6
    # no identifying column: two coffees bought by Ann are two real purchases, both kept
    buys = pd.DataFrame({"buyer": ["Ann", "Ann", "Bo", "Bo", "Ann", "Bo"], "item": ["Coffee"] * 6,
                         "price": [3.5, None, 3.5, 4.0, 3.5, 3.5]})
    assert len(remove_near_duplicates(buys)[0]) == 6


def test_blanks_left_behind_fail():
    before = pd.DataFrame({"age": [30.0, None, 40.0, 50.0]})
    plan = {"age": {"method": "mean", "value": 40.0, "reason": ""}}
    assert any(i["check"] == "blanks_left" and i["severity"] == "fail" for i in check_cleaning(before, before, imputation_plan=plan))


def test_no_value_codes_and_exam_scores():
    from data_cleaning_agent.utils import fix_impossible_values
    df = pd.DataFrame({"price": [10.0, 12.0, 11.0, 9999999.0, 10.5, 12.5, 9.0, 11.5, 10.0, 13.0], "temp_c": [20.0, 21.0, 19.5, -999.0, 22.0, 20.5, 21.5, 19.0, 20.0, 22.5],
                       "midterm": [71.0, 80.0, 850.0, 65.0, 90.0, 78.0, -5.0, 88.0, 70.0, 75.0]})
    fixed, _ = fix_impossible_values(df)
    assert fixed["temp_c"].isna().sum() == 1 and fixed["midterm"].isna().sum() == 2 and fixed["price"].isna().sum() == 1


def test_repeating_first_names_are_not_duplicate_people():
    from data_cleaning_agent.validation import find_possible_duplicate_people
    assert not find_possible_duplicate_people(pd.DataFrame({"first_name": ["Amir", "Amir", "Li", "Li", "Tom"] * 3}))[0]
    names = [f"Person {i}" for i in range(14)] + ["Person 1", "Person 2", "Person 3"]  # 3 pairs, 82% unique
    assert len(find_possible_duplicate_people(pd.DataFrame({"name": names}))[0]) == 3
    emails = pd.DataFrame({"email": ["a@x.com", "A@x.com"] + [f"p{i}@x.com" for i in range(10)]})
    assert find_possible_duplicate_people(emails)[0][0]["rows"] == 2


def test_real_values_are_not_mistaken_for_typos():
    from data_cleaning_agent.utils import fix_impossible_values
    df = pd.DataFrame({
        "latest_price": [20.0, 30, 40, 50, 60, 70, 80, 90, 150, 200],
        "upgrade_cost": [20.0, 30, 40, 50, 60, 70, 80, 90, 150, 200],
        "revenue_change_pct": [5.0, -12, 130, 8, -3, 4, 6, 7, 2, 1],
        "rating": [5.0] * 6 + [8, 9, 10, 0],  # a 0 to 10 scale where most people said 5
    })
    fixed, changes = fix_impossible_values(df)
    assert fixed.notna().all().all() and not changes


def test_twenty_thousand_rows_are_fast():
    import time
    from data_cleaning_agent.utils import remove_near_duplicates
    n = 20000
    df = pd.DataFrame({"id": [f"u{i}" for i in range(n)], "city": ["Austin", "Boston"] * (n // 2),
                       "score": [float(i % 7) for i in range(n)]})
    df.loc[df.index % 20 == 0, "score"] = None
    start = time.time()
    remove_near_duplicates(df)
    assert time.time() - start < 20
