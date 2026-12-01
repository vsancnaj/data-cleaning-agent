# Libraries
from typing import TypedDict
import os
import logging

import pandas as pd

from langchain.prompts import PromptTemplate
from langgraph.types import Checkpointer
from langgraph.graph import StateGraph, END

from .utils import (
    standardize_text,
    fix_impossible_values,
    remove_near_duplicates,
    PythonOutputParser,
    get_dataframe_summary,
    execute_agent_code,
    fix_agent_code,
    fix_data_types,
    choose_imputation,
    format_imputation_plan,
    round_like_original,
)
from .validation import check_cleaning, check_rules

# Setup
logger = logging.getLogger(__name__)
AGENT_NAME = "lightweight_data_cleaning_agent"
LOG_PATH = os.path.join(os.getcwd(), "logs/")


class LightweightDataCleaningAgent:
    """
    LLM-powered agent that generates and executes Python code to clean pandas DataFrames.
    
    Uses an LLM to create data cleaning functions based on user instructions. The agent
    automatically retries with error correction if the generated code fails.
    
    Parameters
    ----------
    model : LLM
        Language model for generating cleaning code (e.g., ChatOpenAI).
    log : bool, default=False
        Whether to save generated code to a file.
    log_path : str, optional
        Directory for log files. Defaults to './logs/' if log=True and not specified.
    file_name : str, default="data_cleaner.py"
        Name of the log file when log=True.
    function_name : str, default="data_cleaner"
        Name of the generated cleaning function.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving agent state.
    
    Attributes
    ----------
    response : dict or None
        Stores the full response after invoke_agent() is called.
    """
    
    def __init__(
        self, 
        model, 
        log=False, 
        log_path=None, 
        file_name="data_cleaner.py", 
        function_name="data_cleaner",
        checkpointer: Checkpointer = None
    ):
        self.model = model
        self.log = log
        self.log_path = log_path
        self.file_name = file_name
        self.function_name = function_name
        self.checkpointer = checkpointer
        self.response = None
        # Build the LangGraph workflow with code generation, execution, and error fixing nodes
        self._compiled_graph = make_lightweight_data_cleaning_agent(
            model=model,
            log=log,
            log_path=log_path,
            file_name=file_name,
            function_name=function_name,
            checkpointer=checkpointer
        )
    
    def invoke_agent(self, data_raw: pd.DataFrame, user_instructions: str=None, validation_rules: list=None, max_retries:int=3, retry_count:int=0, **kwargs):
        """
        Generate and execute data cleaning code on the provided DataFrame.
        
        Parameters
        ----------
        data_raw : pd.DataFrame
            Raw dataset to clean.
        user_instructions : str, optional
            Custom cleaning instructions. If None, applies default cleaning steps:
            removing columns with >40% missing values, imputing missing values,
            and removing duplicates. Data types are always fixed before the LLM
            step and numbers rounded after it, in plain Python (see utils.py).
        validation_rules : list of dict, optional
            Custom rules checked on the cleaned data, e.g.
            {"column": "age", "type": "range", "min": 18, "max": 70}.
            See validation.py for the rule types.
        max_retries : int, default=3
            Maximum number of retry attempts if generated code fails.
        retry_count : int, default=0
            Starting retry count (typically left at 0).
        **kwargs
            Additional arguments passed to the underlying graph invoke method.
        
        Returns
        -------
        None
            Results are stored in self.response and accessed via getter methods.
        """
        response = self._compiled_graph.invoke({
            "user_instructions": user_instructions,
            "data_raw": data_raw.to_dict(),
            "max_retries": max_retries,
            "retry_count": retry_count,
            "validation_rules": validation_rules or [],
        }, **kwargs)
        self.response = response  # Store full workflow response for getter methods
        return None
    
    def get_data_cleaned(self):
        """
        Retrieves the cleaned data stored after running invoke_agent.
        """
        if self.response:
            return pd.DataFrame(self.response.get("data_cleaned"))
        
    def get_data_raw(self):
        """
        Retrieves the raw data.
        """
        if self.response:
            return pd.DataFrame(self.response.get("data_raw"))
    
    def get_data_cleaner_function(self):
        """
        Retrieves the agent's cleaning function code.
        """
        if self.response:
            return self.response.get("data_cleaner_function")

    def get_validation_report(self):
        """
        Retrieves the checks: built-in issues found on the final result, and custom rule results.
        """
        if self.response:
            return {
                "issues": self.response.get("validation_issues", []),
                "rules": self.response.get("rule_results", []),
            }

    def get_imputation_plan(self):
        """
        Retrieves how each column's blanks were filled: method, value and reason.
        """
        if self.response:
            return self.response.get("imputation_plan", {})

    def get_data_type_changes(self):
        """
        Retrieves the plain-English list of columns whose data type was fixed.
        """
        if self.response:
            return self.response.get("data_type_changes", [])


# Agent Factory Function

def make_lightweight_data_cleaning_agent(
    model, 
    log=False, 
    log_path=None, 
    file_name="data_cleaner.py",
    function_name="data_cleaner",
    checkpointer: Checkpointer = None
):
    """
    Factory function that creates a compiled LangGraph workflow for data cleaning.
    
    Builds a state graph with six nodes:
    fix data types (Python) -> generate code (LLM) -> execute -> round numbers (Python) -> validate (Python).
    If the code crashes, or runs but fails a built-in check, the fix node (LLM) gets the
    problem and the code runs again, up to max_retries times.
    
    Parameters
    ----------
    model : LLM
        Language model for generating cleaning code.
    log : bool, default=False
        Whether to save generated code to a file.
    log_path : str, optional
        Directory for log files. Defaults to './logs/' if log=True and not specified.
    file_name : str, default="data_cleaner.py"
        Name of the log file when log=True.
    function_name : str, default="data_cleaner"
        Name of the generated cleaning function.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving workflow state.
    
    Returns
    -------
    CompiledStateGraph
        Compiled LangGraph workflow ready to process cleaning requests.
    """
    # Setup Log Directory
    if log:
        if log_path is None:
            log_path = LOG_PATH
        if not os.path.exists(log_path):
            os.makedirs(log_path)    

    # Define state schema for the workflow graph
    class GraphState(TypedDict):
        user_instructions: str
        data_raw: dict
        data_typed: dict
        data_type_changes: list
        imputation_plan: dict
        data_cleaned: dict
        data_cleaner_function: str
        data_cleaner_function_path: str
        data_cleaner_function_name: str
        data_cleaner_error: str
        max_retries: int
        retry_count: int
        validation_rules: list
        validation_issues: list
        rule_results: list


    def fix_data_types_step(state: GraphState):
        """
        Python step, runs first: turn text that holds numbers or dates into real numbers or dates.
        """
        logger.info("Fixing data types")
        df = pd.DataFrame.from_dict(state.get("data_raw"))
        df_typed, changes = fix_data_types(df)
        df_typed, text_changes = standardize_text(df_typed)  # "er", "ER " -> one spelling
        df_typed, range_changes = fix_impossible_values(df_typed)  # age 250, a 1-5 rating of 50 -> blank
        df_typed, row_changes = remove_near_duplicates(df_typed)  # the same row, once with blanks
        changes += text_changes + range_changes + row_changes
        return {
            "data_typed": df_typed.to_dict(),
            "data_type_changes": changes,
            "imputation_plan": choose_imputation(df_typed),  # Python picks median/mean/mode per column
        }

    def round_numbers_step(state: GraphState):
        """
        Python step, runs last: round numbers to the decimals the original data used.
        """
        logger.info("Rounding numbers")
        cleaned = state.get("data_cleaned")
        if cleaned is None:  # the LLM code failed every retry; nothing to round
            return {}
        df_rounded = round_like_original(
            pd.DataFrame.from_dict(cleaned),
            pd.DataFrame.from_dict(state.get("data_typed")),
        )
        return {"data_cleaned": df_rounded.to_dict()}

    def validate_step(state: GraphState):
        """
        Python step, runs after rounding: check the result.
        A failed built-in check becomes an error, so the retry loop sends it back to the LLM.
        """
        logger.info("Validating cleaned data")
        cleaned = state.get("data_cleaned")
        if cleaned is None:  # the code itself failed; the error is already set. Clear old results.
            return {"validation_issues": [], "rule_results": []}
        before = pd.DataFrame.from_dict(state.get("data_typed"))
        after = pd.DataFrame.from_dict(cleaned)
        issues = check_cleaning(
            before, after,
            strict=not (state.get("user_instructions") or "").strip(),
            imputation_plan=state.get("imputation_plan"),
        )
        rule_results = check_rules(after, state.get("validation_rules"))
        fails = [i["message"] for i in issues if i["severity"] == "fail"]
        error = None
        if fails:
            error = "The code ran, but the result failed these checks:\n- " + "\n- ".join(fails)
            logger.warning(error)
        return {"validation_issues": issues, "rule_results": rule_results, "data_cleaner_error": error}

    def create_data_cleaner_code(state: GraphState):
        """
        Generate the data cleaning code based on user instructions.
        """
        logger.info("Creating data cleaner code")

        df = pd.DataFrame.from_dict(state.get("data_typed"))

        dataset_summary = get_dataframe_summary(df)
        
        # TODO: Expand this prompt with more detailed cleaning instructions
        data_cleaning_prompt = PromptTemplate(
            template="""
            You are a Data Cleaning Agent. Create a {function_name}() function to clean the data.

            Basic Cleaning Steps to implement:
            1. Remove columns with more than 40% missing values.
               Compute it from the data: a column's missing share is its blank cells divided by the number of rows.
               Write it exactly like this: data_cleaned = data_raw.loc[:, data_raw.isna().mean() <= 0.4]
               Do not use dropna(thresh=...): thresh counts FILLED cells, so it keeps columns that are up to 60% empty.
            2. Fill missing values using this plan (the method for each column was chosen for you):
            {imputation_plan}
               Compute every fill value from the data with pandas, before removing duplicates.
               Never type a number or a text value into the code.
               Assign the result back, like df[col] = df[col].fillna(value). Do not use inplace=True on a column.
            3. Remove duplicate rows

            Data types are already fixed before you see the data, and numbers are rounded after your code runs.
            Do not convert or round columns yourself. Do not reset or change the index.

            User Instructions:
            {user_instructions}

            Dataset Summary:
            {all_datasets_summary}

            Return Python code in ```python``` format with a single function:

            def {function_name}(data_raw):
                import pandas as pd
                import numpy as np
                # Your cleaning code here
                return data_cleaned

            Important: Ensure fit_transform() outputs are flattened with .ravel() when assigning to DataFrame columns.
            """,
            input_variables=["user_instructions", "all_datasets_summary", "function_name", "imputation_plan"]
        )

        data_cleaning_agent = data_cleaning_prompt | model | PythonOutputParser()
        
        response = data_cleaning_agent.invoke({
            "user_instructions": state.get("user_instructions") or "Follow the basic cleaning steps.",
            "all_datasets_summary": dataset_summary,
            "function_name": function_name,
            "imputation_plan": format_imputation_plan(state.get("imputation_plan")),
        })
        
        # Simple logging if enabled
        file_path = None
        if log:
            file_path = os.path.join(log_path, file_name)
            with open(file_path, 'w') as f:
                f.write(response)
            logger.info(f"Code saved to: {file_path}")
   
        return {
            "data_cleaner_function": response,
            "data_cleaner_function_path": file_path,
            "data_cleaner_function_name": function_name,
        }
        
    def execute_data_cleaner_code(state):
        """
        Execute the generated cleaning code on the data.
        """
        return execute_agent_code(
            state=state,
            data_key="data_typed",
            result_key="data_cleaned",
            error_key="data_cleaner_error",
            code_snippet_key="data_cleaner_function",
            agent_function_name=state.get("data_cleaner_function_name")
        )
        
    def fix_data_cleaner_code(state: GraphState):
        """
        Fix errors in the generated data cleaning code.
        """
        data_cleaner_prompt = """
        You are a Data Cleaning Agent. Fix the broken {function_name}() function.
        
        Return Python code in ```python``` format with the corrected function definition.
        
        Broken code: 
        {code_snippet}

        Error:
        {error}
        """

        fixed = fix_agent_code(
            state=state,
            code_snippet_key="data_cleaner_function",
            error_key="data_cleaner_error",
            llm=model,
            prompt_template=data_cleaner_prompt,
            function_name=state.get("data_cleaner_function_name"),
        )

        # Overwrite the log so it always shows the code that actually runs
        if log:
            with open(os.path.join(log_path, file_name), 'w') as f:
                f.write(fixed["data_cleaner_function"])
            logger.info("Fixed code saved to log")

        return fixed

    # Build the workflow graph
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("fix_data_types", fix_data_types_step)
    workflow.add_node("create_data_cleaner_code", create_data_cleaner_code)
    workflow.add_node("execute_data_cleaner_code", execute_data_cleaner_code)
    workflow.add_node("fix_data_cleaner_code", fix_data_cleaner_code)
    workflow.add_node("round_numbers", round_numbers_step)
    workflow.add_node("validate", validate_step)

    # Set entry point
    workflow.set_entry_point("fix_data_types")

    # Add edges
    workflow.add_edge("fix_data_types", "create_data_cleaner_code")
    workflow.add_edge("create_data_cleaner_code", "execute_data_cleaner_code")
    workflow.add_edge("fix_data_cleaner_code", "execute_data_cleaner_code")
    
    # Conditional routing: retry with fixes if error occurs and retries remain
    def should_retry(state):
        has_error = state.get("data_cleaner_error") is not None
        can_retry = (
            state.get("retry_count") is not None
            and state.get("max_retries") is not None
            and state["retry_count"] < state["max_retries"]
        )
        return "fix_code" if (has_error and can_retry) else "end"
    
    workflow.add_conditional_edges(
        "execute_data_cleaner_code",
        should_retry,
        {
            "fix_code": "fix_data_cleaner_code",
            "end": "round_numbers",
        },
    )
    workflow.add_edge("round_numbers", "validate")

    # After validation: a failed check goes back to the LLM to fix (if retries remain)
    workflow.add_conditional_edges(
        "validate",
        should_retry,
        {
            "fix_code": "fix_data_cleaner_code",
            "end": END,
        },
    )
    
    # Compile the workflow
    app = workflow.compile(checkpointer=checkpointer, name=AGENT_NAME)
    
    return app
