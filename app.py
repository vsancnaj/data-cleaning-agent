"""Streamlit interface for the Data Cleaning Agent."""

import json
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from data_cleaning_agent import LightweightDataCleaningAgent
from data_cleaning_agent.utils import fix_data_types
from data_cleaning_agent.validation import RULE_TYPES

load_dotenv()

st.set_page_config(page_title="Data Cleaning Agent", page_icon="🧹", layout="wide")

SAMPLES = {
    "Sample data (employees)": "data/sample_data.csv",
    "Messy test data ($ amounts, mixed dates, outlier)": "data/messy_test_data.csv",
}
RULE_LABELS = {
    "range": "Number range (min / max)",
    "allowed_values": "Allowed values only",
    "not_blank": "Never blank",
    "unique": "No repeats (unique)",
}


# ---------- helpers ----------

def quality_metrics(df: pd.DataFrame) -> dict:
    cells = df.size or 1
    return {
        "Rows": len(df),
        "Columns": df.shape[1],
        "Blank cells": int(df.isna().sum().sum()),
        "Blank %": round(100 * df.isna().sum().sum() / cells, 1),
        "Duplicate rows": int(df.duplicated().sum()),
    }


def missing_by_column(df: pd.DataFrame) -> pd.Series:
    return (df.isna().mean() * 100).round(1)


def load_csv(source):
    """Read a CSV and return (DataFrame, error message)."""
    try:
        try:
            df = pd.read_csv(source, dtype=str)  # text first, so zip codes keep leading zeros
        except UnicodeDecodeError:  # Excel on Windows often saves CSVs as latin-1
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(source, dtype=str, encoding="latin-1")
    except pd.errors.EmptyDataError:
        return None, "The file is empty."
    except Exception as e:  # bad encoding, broken quotes, not a CSV
        return None, f"Could not read this file as a CSV: {e}"
    if df.empty or df.shape[1] == 0:
        return None, "The file has headers but no rows."
    return df, None


def reset_results():
    st.session_state.pop("result", None)


# ---------- sidebar: settings ----------

st.session_state.setdefault("rules", [])

with st.sidebar:
    st.header("⚙️ Settings")
    has_key = bool(os.getenv("OPENAI_API_KEY"))
    if has_key:
        st.success("OpenAI key found")
    else:
        st.error("No OpenAI key. Add OPENAI_API_KEY to your .env file (see .env.example), then restart.")
    model_name = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], help="gpt-4o-mini is cheaper and fine for this.")
    max_retries = st.slider("Max fix attempts", 0, 5, 3,
                            help="If the code crashes or fails a check, the AI gets this many tries to fix it.")
    user_instructions = st.text_area(
        "Custom instructions (optional)",
        placeholder="e.g. Standardize department names to Title Case",
        help="Extra instructions for the AI. With custom instructions, column checks become warnings.",
    )

    st.divider()
    st.subheader("📏 Your validation rules")
    if st.session_state.rules:
        for i, rule in enumerate(st.session_state.rules):
            c1, c2 = st.columns([5, 1])
            details = {k: v for k, v in rule.items() if k not in ("column", "type")}
            c1.caption(f"**{rule['column']}**: {RULE_LABELS[rule['type']]} {details or ''}")
            if c2.button("✕", key=f"del_rule_{i}", help="Remove this rule"):
                st.session_state.rules.pop(i)
                st.rerun()
        st.download_button("Save rules (rules.json)", json.dumps(st.session_state.rules, indent=2),
                           file_name="rules.json", mime="application/json")
    else:
        st.caption("No rules yet. Add them below the data preview.")
    rules_file = st.file_uploader("Load rules.json", type=["json"], key="rules_upload")
    if rules_file is not None and st.session_state.get("rules_loaded") != rules_file.file_id:
        try:
            loaded = json.load(rules_file)
            assert isinstance(loaded, list) and all(r.get("type") in RULE_TYPES and "column" in r for r in loaded)
            st.session_state.rules = loaded
            st.session_state.rules_loaded = rules_file.file_id
            st.rerun()
        except Exception:
            st.error("That rules file is not valid.")


# ---------- main: load data ----------

st.title("🧹 Data Cleaning Agent")
st.caption("Python fixes types and picks how to fill blanks. The AI writes the cleaning code. "
           "Python checks the result and sends mistakes back to the AI.")

source = st.radio("Data", ["Upload a CSV", *SAMPLES], horizontal=True, on_change=reset_results)
if source == "Upload a CSV":
    uploaded = st.file_uploader("Upload CSV file", type=["csv"], on_change=reset_results)
    if uploaded is None:
        st.stop()
    df_raw, load_error = load_csv(uploaded)
else:
    df_raw, load_error = load_csv(SAMPLES[source])

if load_error:
    st.error(load_error)
    st.stop()

# ---------- before: data quality ----------

st.subheader("📊 Before cleaning")
before = quality_metrics(df_raw)
for col, (label, value) in zip(st.columns(len(before)), before.items()):
    col.metric(label, value)

left, right = st.columns(2)
with left:
    st.caption("Blank % per column")
    st.bar_chart(missing_by_column(df_raw), horizontal=True, height=250)
with right:
    st.caption("Column types as read from the file")
    st.dataframe(pd.DataFrame({"type": df_raw.dtypes.astype(str), "example": df_raw.iloc[0].astype(str)}),
                 height=250)

with st.expander("Preview raw data"):
    st.dataframe(df_raw, height=250)

# ---------- add a rule ----------

df_typed, _ = fix_data_types(df_raw)  # rules see the same types the checks will see

with st.expander("➕ Add a validation rule"):
    r1, r2 = st.columns(2)
    rule_type = r2.selectbox("Rule", RULE_TYPES, format_func=RULE_LABELS.get, key="rule_type")
    if rule_type == "range":
        column_choices = [c for c in df_typed.columns
                          if pd.api.types.is_numeric_dtype(df_typed[c]) and not pd.api.types.is_bool_dtype(df_typed[c])]
    else:
        column_choices = list(df_typed.columns)
    rule_col = r1.selectbox("Column", column_choices, key="rule_col")
    new_rule = {"column": rule_col, "type": rule_type}
    valid = rule_col is not None
    if not valid:
        st.caption("This file has no number columns for a range rule.")
    elif rule_type == "range":
        m1, m2 = st.columns(2)
        new_rule["min"] = m1.number_input("Min", value=float(df_typed[rule_col].min()), key="rule_min")
        new_rule["max"] = m2.number_input("Max", value=float(df_typed[rule_col].max()), key="rule_max")
        if new_rule["min"] > new_rule["max"]:
            st.error("Min must be smaller than max.")
            valid = False
    elif rule_type == "allowed_values":
        options = [v.item() if hasattr(v, "item") else v for v in df_typed[rule_col].dropna().unique()]
        try:
            options = sorted(options)
        except TypeError:  # mixed types cannot be sorted
            pass
        new_rule["values"] = st.multiselect("Allowed values", options, default=options[:20], key="rule_values")
    if st.button("Add rule", disabled=not valid):
        st.session_state.rules.append(new_rule)
        st.rerun()

# ---------- run ----------

settings = json.dumps([source, user_instructions.strip(), st.session_state.rules, model_name, max_retries],
                      default=str, sort_keys=True)

if st.button("🧹 Clean Data", type="primary", disabled=not has_key):
    with st.status("Cleaning...", expanded=True) as status:
        try:
            from langchain_openai import ChatOpenAI

            st.write("Fixing types, planning fills, asking the AI for code, checking the result...")
            agent = LightweightDataCleaningAgent(model=ChatOpenAI(model=model_name, temperature=0), log=True)
            agent.invoke_agent(
                data_raw=df_raw,
                user_instructions=user_instructions.strip() or None,
                validation_rules=st.session_state.rules,
                max_retries=max_retries,
            )
            st.session_state.result = {
                "cleaned": agent.get_data_cleaned(),
                "code": agent.get_data_cleaner_function(),
                "error": agent.response.get("data_cleaner_error"),
                "retries": agent.response.get("retry_count", 0),
                "type_changes": agent.get_data_type_changes(),
                "plan": agent.get_imputation_plan(),
                "report": agent.get_validation_report(),
                "settings": settings,
            }
            status.update(label="Finished", state="complete")
        except Exception as e:  # network, bad key, rate limit, unexpected bugs
            st.session_state.result = {"crash": str(e), "settings": settings}
            status.update(label="Failed", state="error")

result = st.session_state.get("result")
if not result:
    st.stop()

# ---------- after: results ----------

if result.get("settings") != settings:
    st.info("You changed the data, rules or settings since this run. Click Clean Data again to update the results below.")

if "crash" in result:
    st.error(f"The agent stopped with an error: {result['crash']}")
    st.info("If this mentions authentication or connection, check your OpenAI key and internet, then try again.")
    st.stop()

df_clean = result["cleaned"]
fails = [i for i in result["report"]["issues"] if i["severity"] == "fail"]

if df_clean is None or df_clean.empty:
    st.error(f"Cleaning failed after {result['retries']} fix attempts. No cleaned data was produced.")
    if result["error"]:
        st.code(result["error"], language="text")
    st.stop()
elif fails:
    st.warning(f"Cleaned, but {len(fails)} check(s) still fail after {result['retries']} fix attempts. "
               "Review the Checks tab before using this data.")
else:
    st.success("Cleaned and all built-in checks pass."
               + (f" The AI needed {result['retries']} fix attempt(s)." if result["retries"] else ""))

st.subheader("✨ After cleaning")
after = quality_metrics(df_clean)
for col, label in zip(st.columns(len(after)), after):
    delta = after[label] - before[label]
    col.metric(label, after[label], delta=round(delta, 1) if delta else None, delta_color="inverse")

tab_data, tab_changes, tab_checks, tab_charts, tab_code = st.tabs(
    ["Cleaned data", "What changed", "Checks", "Charts", "Code"])

with tab_data:
    st.dataframe(df_clean, height=400)
    st.download_button("Download cleaned CSV", df_clean.to_csv(index=False),
                       file_name="cleaned_data.csv", mime="text/csv")

with tab_changes:
    dropped = [c for c in df_raw.columns if c not in df_clean.columns]
    st.markdown(f"**Rows removed:** {len(df_raw) - len(df_clean)}  \n"
                f"**Columns removed:** {', '.join(dropped) if dropped else 'none'}")
    st.markdown("**Data types fixed (Python):**")
    if result["type_changes"]:
        for change in result["type_changes"]:
            st.markdown(f"- {change}")
    else:
        st.caption("No text columns needed converting.")
    st.markdown("**How blanks were filled (Python picks, the AI applies):**")
    if result["plan"]:
        st.dataframe(pd.DataFrame([
            {"column": c, "method": p["method"],
             "value": "" if p["value"] is None else (f"{p['value']:,.2f}" if isinstance(p["value"], float) else str(p["value"])),
             "why": p["reason"]}
            for c, p in result["plan"].items()
        ]), hide_index=True)
    else:
        st.caption("No blanks to fill.")

with tab_checks:
    st.markdown("**Built-in checks** (a failure is sent back to the AI to fix)")
    issues = result["report"]["issues"]
    if not issues:
        st.success("All built-in checks pass.")
    for issue in issues:
        (st.error if issue["severity"] == "fail" else st.warning)(issue["message"])
    st.markdown("**Your rules** (reported to you, the data is not changed)")
    if not result["report"]["rules"]:
        st.caption("No rules. Add some under the data preview.")
    for r in result["report"]["rules"]:
        (st.success if r["passed"] else st.error)(r["message"])

with tab_charts:
    st.caption("Blank % per column, before vs after")
    st.bar_chart(pd.DataFrame({"before": missing_by_column(df_raw),
                               "after": missing_by_column(df_clean)}), horizontal=True, stack=False)
    numeric = [c for c in df_clean.select_dtypes("number").columns]
    if numeric:
        pick = st.selectbox("Compare a number column", numeric)
        b, a = st.columns(2)
        b.caption("Before")
        if pick in df_typed.columns:
            b.dataframe(df_typed[pick].describe().round(2))
        else:
            b.caption("This column was created during cleaning.")
        a.caption("After")
        a.dataframe(df_clean[pick].describe().round(2))

with tab_code:
    st.caption(f"The code the AI wrote{' (after fixes)' if result['retries'] else ''}. "
               "It runs on your machine, so read it before trusting it.")
    st.code(result["code"] or "", language="python")
    st.download_button("Download code", result["code"] or "", file_name="data_cleaner.py")
