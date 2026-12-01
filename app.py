"""Streamlit interface for the Data Cleaning Agent: upload a CSV, get clean data and see what changed."""

import csv
import os
import re

import pandas as pd
import streamlit as st
from dotenv import find_dotenv, load_dotenv

from data_cleaning_agent import LightweightDataCleaningAgent
from data_cleaning_agent.utils import BLANK_MARKERS, fix_data_types, fix_impossible_values, standardize_text
from data_cleaning_agent.validation import PERSONAL, find_outliers, find_possible_duplicate_people

load_dotenv(find_dotenv(usecwd=True))  # the key file in the folder you start the app from

st.set_page_config(page_title="Data Cleaning Agent", page_icon="🧹", layout="wide")

METHOD_WORDS = {
    "median": "the middle value (median)",
    "mean": "the average (mean)",
    "mode": "the most common value (mode)",
    "unknown": 'the text "Unknown"',
    "leave_blank": "left blank",
}


# ---------- helpers ----------

def quality_metrics(df: pd.DataFrame) -> dict:
    return {
        "Rows": len(df),
        "Columns": df.shape[1],
        "Blank cells": int(df.isna().sum().sum()),
        "Duplicate rows": int(df.duplicated().sum()),
    }


def missing_by_column(df: pd.DataFrame) -> pd.Series:
    return (df.isna().mean() * 100).round(1)


def read_text_csv(source, **kwargs):
    """Read every cell as text, so zip codes keep leading zeros. Detects commas, semicolons, tabs or pipes."""
    head = source.read(4096)
    source.seek(0)
    if isinstance(head, bytes):
        head = head.decode(kwargs.get("encoding", "utf-8"), errors="ignore")  # only to find the separator
    try:  # the csv sniffer understands quotes, so "Doe, J";42 is read as 2 columns
        sep = csv.Sniffer().sniff("\n".join(head.splitlines()[:20]), delimiters=",;\t|").delimiter
    except csv.Error:  # one column, or too little text to tell
        first_line = head.splitlines()[0] if head.strip() else ""
        sep = max(",;\t|", key=first_line.count) if first_line else ","
        sep = sep if first_line.count(sep) else ","
    return pd.read_csv(source, dtype=str, sep=sep, na_values=BLANK_MARKERS, **kwargs)


def load_csv(source):
    """Read a CSV and return (DataFrame, error message)."""
    try:
        try:
            df = read_text_csv(source)
        except UnicodeDecodeError:  # Excel on Windows often saves CSVs as latin-1
            source.seek(0)
            df = read_text_csv(source, encoding="latin-1")
    except pd.errors.EmptyDataError:
        return None, "The file is empty."
    except Exception as e:  # broken quotes, not a CSV
        return None, f"Could not read this file as a CSV: {e}"
    if df.empty or df.shape[1] == 0:
        return None, "The file has headers but no rows."
    return df, None


def show_metrics(now: dict, before: dict = None):
    for col, label in zip(st.columns(len(now)), now):
        delta = None if before is None else now[label] - before[label]
        col.metric(label, now[label], delta=delta or None, delta_color="inverse")


def fmt(value) -> str:
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d") if value == value.normalize() else str(value)
    if isinstance(value, float):
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return str(value)


# ---------- sidebar: only the settings that matter ----------

with st.sidebar:
    st.header("⚙️ Settings")
    has_key = bool(os.getenv("OPENAI_API_KEY"))
    if not has_key:
        st.error("No OpenAI key. Add OPENAI_API_KEY to your .env file (see .env.example), then restart.")
    model_name = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], help="gpt-4o-mini is cheaper and works well here.")
    max_retries = st.slider("Max fix attempts", 0, 5, 3,
                            help="If the AI's code crashes or fails a check, it gets this many tries to fix it.")


# ---------- main ----------

st.title("🧹 Data Cleaning Agent")
st.caption("Upload a messy CSV and get a clean one back, with an explanation of every change.")

uploaded = st.file_uploader("Upload a CSV", type=["csv"], on_change=lambda: st.session_state.pop("result", None))
if uploaded is None:
    st.stop()

df_raw, load_error = load_csv(uploaded)
if load_error:
    st.error(load_error)
    st.stop()

st.subheader("📊 Your data")
before = quality_metrics(df_raw)
show_metrics(before)
st.caption("Blank % per column")
st.bar_chart(missing_by_column(df_raw), horizontal=True, height=220)
with st.expander("Your file before cleaning (empty cells show as None)"):
    st.dataframe(df_raw, height=250)

if not has_key:
    st.error("The Clean button is off because no OpenAI key was found. "
             "Add OPENAI_API_KEY to the key file in this folder (see the README), then restart the app.")

if st.button("🧹 Clean my data", type="primary", disabled=not has_key):
    with st.status("Cleaning...", expanded=True) as status:
        try:
            from langchain_openai import ChatOpenAI

            st.write("Fixing types, planning fills, asking the AI for code, checking the result...")
            agent = LightweightDataCleaningAgent(model=ChatOpenAI(model=model_name, temperature=0), log=True)
            agent.invoke_agent(data_raw=df_raw, max_retries=max_retries)
            st.session_state.result = {
                "cleaned": agent.get_data_cleaned(),
                "code": agent.get_data_cleaner_function(),
                "error": agent.response.get("data_cleaner_error"),
                "retries": agent.response.get("retry_count", 0),
                "type_changes": agent.get_data_type_changes(),
                "plan": agent.get_imputation_plan(),
                "issues": agent.get_validation_report()["issues"],
            }
            status.update(label="Finished", state="complete")
        except Exception as e:  # network, bad key, rate limit, unexpected bugs
            st.session_state.result = {"crash": str(e)}
            status.update(label="Failed", state="error")

result = st.session_state.get("result")
if not result:
    st.stop()

# ---------- results ----------

if "crash" in result:
    st.error(f"The agent stopped with an error: {result['crash']}")
    st.info("If this mentions authentication or connection, check your OpenAI key and internet, then try again.")
    st.stop()

df_clean = result["cleaned"]
fails = [i for i in result["issues"] if i["severity"] == "fail"]
if df_clean is None or df_clean.empty:
    st.error(f"Cleaning failed after {result['retries']} fix attempts. No cleaned data was produced.")
    if result["error"]:
        st.code(result["error"], language="text")
    st.stop()
elif fails:
    st.warning(f"Cleaned, but {len(fails)} check(s) still fail after {result['retries']} fix attempts. "
               "See \"Checks\" below before using this data.")
elif [i for i in result["issues"] if i["check"] != "blanks_left"]:
    st.info("Cleaned. Some results could not be fully checked: see \"Checks\" below.")
else:
    st.success("Cleaned, and every check passed."
               + (f" The AI fixed its own code {result['retries']} time(s) to get there." if result["retries"] else ""))

st.subheader("✅ Validation")
st.caption("Python checks the clean data after the AI's code runs. A failed check goes back to the AI to fix.")
real = standardize_text(fix_data_types(df_raw)[0])[0]  # the raw data tidied like the agent does, so it can be compared
blank_left = int(df_clean.isna().sum().sum())
dup_left = int(df_clean.duplicated().sum())
typo_lines = [c for c in result["type_changes"] if ("impossible value" in c or "for 'no value'" in c)
              and c.split(":")[0] in df_clean.columns]
same_person, people_cols = find_possible_duplicate_people(df_clean)
unusual = find_outliers(fix_impossible_values(real)[0][[c for c in df_clean.columns if c in real.columns]])
unusual = [o for o in unusual if not PERSONAL.search(str(o["column"]))]
code_fails = [i for i in result["issues"] if i["severity"] == "fail"]


def check(ok: bool, text: str, warn: bool = False):
    st.markdown(("✅ " if ok else ("⚠️ " if warn else "❌ ")) + text)


check(blank_left == 0, "No blank cells left." if blank_left == 0 else f"{blank_left} blank cells are still in the data.")
check(dup_left == 0, "No duplicate rows." if dup_left == 0 else f"{dup_left} duplicate rows are still in the data.")
check(not same_person, (f"No name, email or ID appears twice (checked: {', '.join(people_cols)})." if people_cols else
      "No name, email or ID column to check for repeated people.") if not same_person else
      "Same name, email or ID on more than one row, with different details. Kept, because two people can share a "
      "name; check these: " + ", ".join(f"**{d['value']}** ({d['rows']} rows)" for d in same_person[:8]), warn=True)
check(True, "Impossible values fixed: " + "; ".join(typo_lines) + "." if typo_lines else
      "No impossible values (like an age over 120, a 1 to 5 rating of 7, or a -999 'no value' code).")
check(not unusual, "No unusual numbers." if not unusual else "Unusual but possible numbers, kept as they are: " + "; ".join(
      f"**{o['column']}** {', '.join(fmt(v) for v in o['examples'])} (usual range {fmt(o['low'])} to {fmt(o['high'])})"
      for o in unusual), warn=True)
check(not code_fails, "The AI's code passed every check: no real values changed, no rows lost, every blank filled as planned."
      if not code_fails else f"The AI's code still fails {len(code_fails)} check(s): see the details below.")
if result["issues"]:
    with st.expander(f"Check details ({len(result['issues'])})"):
        for issue in result["issues"]:
            (st.error if issue["severity"] == "fail" else st.warning)(issue["message"])

st.subheader("✨ Clean data")
show_metrics(quality_metrics(df_clean), before)
st.dataframe(df_clean, height=350)
st.download_button("⬇️ Download clean CSV", df_clean.to_csv(index=False),
                   file_name="cleaned_data.csv", mime="text/csv", type="primary")

st.subheader("🔍 What the agent did")
dropped = [c for c in df_raw.columns if c not in df_clean.columns]
steps = [f"Removed **{len(df_raw) - len(df_clean)}** duplicate rows (exact copies, or copies with some cells blank)."]
steps.append(f"Dropped columns more than 40% empty: **{', '.join(dropped)}**." if dropped
             else "No column was more than 40% empty, so none were dropped.")
def describe_change(line: str) -> str:
    """Turn 'age: text -> number' into a plain sentence. Column names may contain ':'."""
    col = max((c for c in df_raw.columns if line.startswith(f"{c}: ")), key=len, default=None)
    if col is None:
        return line.split(": ", 1)[-1].capitalize() + "."
    what = line[len(col) + 2:]
    if what.startswith("text -> "):
        return f"Changed **{col}** from text to {what[len('text -> '):]}."
    if what.startswith("kept as text"):
        return f"Kept **{col}** as text{what[len('kept as text'):]}."
    return f"**{col}**: {what}."


steps += [describe_change(c) for c in result["type_changes"]
          if not any(c.startswith(f"{d}: ") for d in dropped) and "impossible value" not in c and "for 'no value'" not in c
          and not c.startswith("rows: ")]
for col, p in result["plan"].items():
    if col in dropped:
        continue
    if p["method"] == "leave_blank":
        steps.append(f"Left blanks in **{col}** empty: {p['reason']}.")
    else:
        # Show the value that actually landed in the data (it was rounded to match the column)
        rows = df_raw.index[df_raw[col].isna()].intersection(df_clean.index)
        landed = df_clean.loc[rows, col].dropna()
        if landed.empty:
            steps.append(f"Planned to fill blanks in **{col}** with {METHOD_WORDS[p['method']]}, but they are still blank.")
            continue
        value = landed.iloc[0]
        value = value.item() if hasattr(value, "item") else value
        part = "" if len(landed) == len(rows) else f" ({len(landed)} of {len(rows)}, the rest are still blank)"
        if p["method"] == "unknown":
            steps.append(f"Filled blanks in **{col}** with **Unknown**{part}: {p['reason']}.")
        else:
            words = "the middle date" if isinstance(value, pd.Timestamp) else METHOD_WORDS[p["method"]]
            steps.append(f"Filled blanks in **{col}** with {words}, **{fmt(value)}**{part}: {p['reason']}.")
st.markdown("\n".join(f"- {s}" for s in steps))

st.subheader("📈 Before vs after")
COLORS = ["#9ca3af", "#7c3aed"]  # grey = your file, purple = clean data
st.caption("Grey = your file. Purple = clean data.")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Empty cells per column (%)**")
    st.bar_chart(pd.DataFrame({"1. your file": missing_by_column(df_raw), "2. clean data": missing_by_column(df_clean)}),
                 horizontal=True, stack=False, height=300, color=COLORS)
with c2:
    st.markdown("**Rows, empty cells and duplicate rows**")
    st.bar_chart(pd.DataFrame({"1. your file": before, "2. clean data": quality_metrics(df_clean)}).drop("Columns"),
                 stack=False, height=300, color=COLORS)


def kind(col: pd.Series) -> str:
    if PERSONAL.search(str(col.name)):
        return "skip"  # one per person, nothing to compare
    if pd.api.types.is_bool_dtype(col):
        return "category"
    if pd.api.types.is_numeric_dtype(col) or pd.api.types.is_datetime64_any_dtype(col):
        return "number"
    values = col.dropna()
    if values.nunique() <= 20 and values.nunique() < 0.9 * len(values):
        return "category"
    return "skip"  # names, emails, IDs: every row is different, nothing to compare


st.subheader("🔗 Compare two columns")
kinds = {c: kind(df_clean[c]) for c in df_clean.columns}
usable = [c for c, k in kinds.items() if k != "skip"]
if len(usable) < 2:
    st.caption("This file needs at least two number or category columns to compare.")
else:
    numbers = [c for c in usable if kinds[c] == "number"]
    default_x = numbers[0] if numbers else usable[0]
    default_y = next(c for c in (numbers[1:] + usable) if c != default_x)
    s1, s2 = st.columns(2)
    x = s1.selectbox("Compare", usable, index=usable.index(default_x), key="compare_x")
    y_options = [c for c in usable if c != x]
    y = s2.selectbox("with", y_options, index=y_options.index(default_y) if default_y in y_options else 0,
                     key="compare_y")
    kx, ky = kinds[x], kinds[y]
    if kx == "number" and ky == "number":
        # Mark rows where the agent filled one of the two cells, so you can see where filled values landed
        was_blank = df_raw.loc[df_clean.index, [x, y]].isna().any(axis=1) if set([x, y]) <= set(df_raw.columns) \
            else pd.Series(False, index=df_clean.index)
        points = df_clean[[x, y]].assign(value=was_blank.map({False: "from your file", True: "filled by the agent"}))
        st.scatter_chart(points, x=x, y=y, color="value", height=380)
        st.caption(f"Each dot is one row. The color shows whether {x} and {y} came from your file "
                   "or a blank was filled by the agent.")
    elif "category" in (kx, ky) and "number" in (kx, ky):
        cat, num = (x, y) if kx == "category" else (y, x)
        if pd.api.types.is_datetime64_any_dtype(df_clean[num]):
            st.caption(f"Pick a number column to compare with {cat}.")
        else:
            avg = df_clean.groupby(cat)[num].mean().sort_values(ascending=False).rename(f"average {num}")
            st.bar_chart(avg, horizontal=True, height=320, color=COLORS[1])
            st.caption(f"Average {num} for each {cat}.")
    else:
        table = pd.crosstab(df_clean[y], df_clean[x])
        st.bar_chart(table, horizontal=True, height=320)
        st.caption(f"How many rows have each {y}, split by {x}.")

with st.expander("🐍 The code the AI wrote"):
    st.caption("It runs on your machine, so read it before trusting it.")
    st.code(result["code"] or "", language="python")
