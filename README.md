# Data Cleaning Agent

An AI agent that cleans messy CSV files. An LLM writes the pandas cleaning code, and plain Python fixes data types, decides how to fill blanks, and checks the result. When a check fails, the agent sends the problem back to the LLM and tries again.

Built with LangChain, LangGraph, pandas and Streamlit, starting from a bootcamp starter project.

## What I added and why

While exploring the starter agent, I noticed that **nobody checked the code the LLM wrote**. If the code crashed, it retried. If the code ran but did the wrong thing, the app still said "Done!".

I found a real example in the first run. The prompt says "remove columns with more than 40% missing values". gpt-4o-mini wrote:

```python
data_cleaned = data_raw.dropna(thresh=0.4 * len(data_raw), axis=1)
```

`thresh` means "keep a column with at least this many filled cells". So this keeps columns that are up to **60%** empty. The code ran with no error, so the bug went unnoticed.

That shaped everything below.

### 1. Data type fixing (plain Python)

First I added type rules to the prompt. Then I tested them: on the same file, the LLM wrote different code each run, and only **1 of 6 runs** passed. One run turned every text column (names, cities) into blanks.

So I moved type fixing out of the LLM and into Python. It runs before the LLM, the same way every time:

| Input | Result |
|---|---|
| `"$50,000"`, `"1,250.75"` | Number |
| `"45%"` | Number (0 to 100) |
| `"2021-03-15"`, `"03/22/2019"` | Date. Day/month order is detected per column; ambiguous dates stay text |
| `"02134"`, `"0001"` | Stays text, so zip codes and IDs keep their leading zeros |
| `"5551234567"` | Stays text: long digit codes (phones, accounts) are not amounts |
| `"10:30"` | Stays text: a time alone is not a date |
| `"er"`, `"ER "`, `"Er"` | One spelling, the most common one in the column |
| `"-"`, `"?"`, `"N/A"`, `"  "` | Blank |
| Names, cities, categories | Untouched, apart from spaces and capital letters |

A column only converts when 90% of its filled cells convert. After the fix, **6 of 6 runs** passed.

### 2. No impossible values, no copies, no blanks (plain Python)

The goal: the clean file has **no blank cells, no duplicate rows and no impossible values**, without the user writing rules. Python works these out from the data before the LLM sees it:

**Impossible values become blanks, then get filled:**

| Column | Range | Example caught |
|---|---|---|
| Named like age | 0 to 120 | age 250, 420 |
| Named like percent (not a change, growth or margin, which can be negative or over 100) | 0 to 100 | |
| Named like rating, score, grade, exam, midterm, quiz (whole words: `upgrade_cost` is not a grade) | The smallest scale (1 to 5, 1 to 10 or 0 to 100) with only a few values outside it | rating 7 or 50 on a 1 to 5 scale, a midterm of 850 |
| Any number column | "No value" codes like -999 or 9999999, when far from the rest | temp -999, price 9,999,999 |

Big but possible numbers (a 2,300 temperature, a $1,250 product) are kept and flagged, because only the user knows if they are mistakes.

A range only applies when just a few values fall outside it. If many do (8, 9 and 10 on what looked like a 1 to 5 scale), the real scale is bigger, so nothing is touched. A real 0 is never called a typo.

**Copies:** the same record entered twice, once with blank cells (Grace Lee twice, once without her age), becomes one row, keeping the fuller one. This only happens when the rows match on an identifying column (a name, email or ID that is almost always unique) and exactly one fuller row matches. Without one, matching rows can be real separate records (two coffees bought by Ann), so both stay. Completely empty rows are removed. The LLM removes exact copies.

**Every blank gets filled.** Python picks the method per column and explains why:

| Column | Method | Why |
|---|---|---|
| Numbers with outliers or lopsided data | Median | One extreme value can't pull it |
| Other numbers | Mean | |
| Dates | The middle date | |
| Categories, up to 15% blank | Mode (most common value) | |
| Categories, over 15% blank | "Unknown" | One common value would be a guess for too many rows (an insurance status, a letter grade) |
| Near-unique text (names, emails), IDs | "Unknown" | Copying another row's name or ID would be wrong |

Python picks the method; the LLM's code computes the value from the data (`df['age'].median()`), it never pastes a number. Filled values are rounded to match the original data, so a filled age is 33, not 33.06. Columns over 40% blank are dropped.

### 3. Validation: the agent checks its own work

After every run, Python checks the clean data. The app shows the result as a checklist right under the cleaning result:

- ✅ No blank cells left
- ✅ No duplicate rows
- ✅ No name, email or ID twice (only checked on columns meant to be unique; first names or a sensor's readings repeat on purpose). Two rows for the same name with different details are kept and listed, since two people can share a name
- ✅ Impossible values fixed (listed)
- ⚠️ Unusual but possible numbers (listed, not changed)
- ✅ The AI's code passed every check

**Checks on the AI's code.** A failure goes back to the LLM with the exact problem, for another try:
- Rows removed beyond the duplicates (including rows that became twins once their blanks were filled)
- Duplicate rows or blank cells left behind
- A column dropped under the 40% limit, or kept over it (this catches the `thresh` bug)
- Existing values changed or erased
- Numbers or dates turned back into text
- Blanks filled with something other than the planned value

**Result on the test file:** the LLM wrote the `thresh` bug in 3 of 3 runs. The checker caught it every time, and the LLM fixed it on the first retry. On a new file it once kept the bug through 3 retries, so the prompt now spells out the exact logic (`data_raw.isna().mean() <= 0.4`). After that: 6 of 6 files passed on the first try.

### 4. A simpler Streamlit app

My first version had many knobs: custom instructions, a rules builder, save/load rules, sample-file pickers. It felt like a settings panel, not a cleaning agent. The point is: upload messy data, get clean data, and understand what happened. So the app is now one flow:

1. **Upload a CSV.** Any CSV, no sample pickers.
2. **See your data:** rows, columns, blank cells, duplicates, blank % per column, a preview.
3. **Click Clean my data.**
4. **Get the clean data:** the same metrics with before/after changes, the table, and a download button.
5. **What the agent did, in plain words:** rows removed, columns dropped, types changed, and how each column's blanks were filled and why.
6. **Validation checklist** right under the result (see above).
7. **Charts and flags:** empty cells and duplicates before vs after (grey = your file, purple = clean data), a "compare two columns" chart (age vs salary as dots, salary by department as averages, with filled values marked), and the unusual values.
8. **The code** in a folded section, for anyone who wants to look under the hood.

The sidebar keeps only the model and the max fix attempts.

Error handling: empty or unreadable files (including non-UTF-8), a missing API key, agent errors, and failed cleaning no longer shows "Done!".

Custom instructions and custom rules still exist in the Python API (below) for developers, but not in the app.

### 5. Robustness fixes found in review

- Broken LLM code (a syntax error, or a missing function) now goes to the retry loop instead of crashing the app
- The log file saves the code that actually ran, including fixes
- CSVs are read as text first, so leading zeros survive
- The separator is detected (commas, semicolons, tabs, pipes)
- The LLM's code can use helper functions

## How it works

```
fix data types (Python)
        ↓
LLM writes the cleaning code
        ↓
run the code  ──crash──→  LLM fixes the code ──┐
        ↓                                       │
round filled numbers (Python)                   │
        ↓                                       │
validate (Python)  ──check fails──→─────────────┘   (up to 3 fix attempts)
        ↓
      done
```

| File | What it does |
|---|---|
| `data_cleaning_agent/data_cleaning_agent.py` | The agent: the LangGraph workflow and the prompts |
| `data_cleaning_agent/utils.py` | Type fixing, fill plan, rounding, running and fixing LLM code |
| `data_cleaning_agent/validation.py` | Built-in checks, unusual-value flags, custom rules (API) |
| `app.py` | Streamlit interface |
| `tests/test_agent.py` | 34 tests, using a fake LLM (free, no API key) |
| `data/sample_data.csv` | Employee sample from the starter |
| `data/messy_test_data.csv` | My test file: $ amounts, mixed dates, a 50% empty column, an impossible age |

## How I tested it

- **Live runs:** each feature was run 3 times on 2 files with gpt-4o-mini, because the LLM writes different code each time.
- **Held-out data:** separate reviewers made 7 messy files I never saw (retail orders, weather stations, a survey, hospital visits, products, grades, sensors), wrote the right answers first, then tested the agent. This found the leading-zero, day/month, invented-category and spelling bugs, which are now fixed.
- **Independent code review** of every change.
- **Automated tests:** `poetry run pytest` (34 tests, free).

## Setup

### Prerequisites

- **Python 3.9 or higher** (3.9.7 is not supported, due to a Streamlit issue)
- **Poetry**
- **An OpenAI API key** (each cleaning run costs a fraction of a cent with gpt-4o-mini)

### Install

1. Install Poetry:

   macOS/Linux:
   ```bash
   curl -sSL https://install.python-poetry.org | python3 -
   ```
   Windows (PowerShell):
   ```powershell
   (Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | py -
   ```

2. Install dependencies:
   ```bash
   poetry install
   ```

3. Add your API key. Copy `.env.example` to `.env` (`cp .env.example .env`, or `copy` on Windows) and set:
   ```
   OPENAI_API_KEY=sk-your-key-here
   ```
   `.env` is ignored by git and Docker, so the key stays on your machine.

### Run the app

```bash
poetry run streamlit run app.py
```

Upload a CSV (try `data/messy_test_data.csv`), then click **Clean my data**.

### Run the tests

```bash
poetry run pytest
```

## Docker

Build and run:

```bash
docker build -t data-cleaning-agent .
docker run -p 8501:8501 --env-file .env data-cleaning-agent
```

Then open http://localhost:8501. The key is passed in when the container starts and is never stored in the image. The container runs as a non-root user and reads the port from `PORT` (default 8501).

## Deploy to Render (optional)

1. Push this repo to GitHub.
2. On Render, create a **Web Service** from the repo. Render detects the `Dockerfile`.
3. Under **Environment**, add `OPENAI_API_KEY`.
4. Deploy. Render sets `PORT`, and the container uses it.

On Render's free plan, the service spins down after 15 minutes without traffic, and the next visit takes about a minute to wake it up ([Render docs](https://render.com/docs/free)).

## Python API

```python
import pandas as pd
from langchain_openai import ChatOpenAI
from data_cleaning_agent import LightweightDataCleaningAgent

agent = LightweightDataCleaningAgent(model=ChatOpenAI(model="gpt-4o-mini", temperature=0))
df = pd.read_csv("your_data.csv", dtype=str)  # text first keeps leading zeros

agent.invoke_agent(
    data_raw=df,
    user_instructions=None,  # optional extra instructions
    validation_rules=[{"column": "age", "type": "range", "min": 18, "max": 70}],
)

cleaned = agent.get_data_cleaned()
agent.get_data_type_changes()     # which columns were converted
agent.get_imputation_plan()       # how each column's blanks were filled, and why
agent.get_validation_report()     # built-in issues and rule results
agent.get_data_cleaner_function() # the code that ran
```

## Known limits and next steps

- **Typos are not fixed.** Capital letters and spaces are unified, but `"Portlnad"` stays. This would be the next feature.
- **Codes keep their exact spelling.** `aB12` and `AB12` stay separate, since they can be different products. Words like `mg` / `MG` are unified.
- **Rare separator mix-ups.** A one-line file with both commas and tabs in its header can be misread.
- **"NA" counts as blank** (pandas' default), so a country column with Namibia would lose it.
- **Big but possible numbers are flagged, not changed.** Removing them is a judgment call that depends on the data.
- **Model-prep steps are out of scope:** one-hot encoding and over/undersampling depend on the model you train, so they belong in a later step, not in cleaning.
- **The LLM's code runs on your machine without a sandbox.** It is shown in the app under "The code the AI wrote", so you can read it before trusting the output. Don't run this on sensitive data or as a public service without isolating it.
- Dates with mixed time zones stay as text.
