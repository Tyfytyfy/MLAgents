import json
import subprocess
import tempfile
import os
import traceback
from datetime import datetime
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from states.data_state import MLState, CodeExecutionMessage


def code_executor_agent_node(state: MLState) -> MLState:
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    generated_code = ""
    messages = state.get("messages", [])

    for message in messages:
        if hasattr(message, 'content'):
            if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "code_generation":
                generated_code = message.additional_kwargs.get("generated_code", "")
                break
            elif "code_generation" in str(message.content):
                try:
                    import re
                    json_match = re.search(r'\{.*\}', str(message.content), re.DOTALL)
                    if json_match:
                        content_data = json.loads(json_match.group(0))
                        generated_code = content_data.get("generated_code", "")
                        break
                except:
                    pass
        elif isinstance(message, dict) and message.get("type") == "code_generation":
            generated_code = message.get("generated_code", "")
            break

    if not generated_code:
        error_message = CodeExecutionMessage(
            role="assistant",
            content="Code execution failed: No generated code found",
            type="code_execution",
            execution_status="error",
            model_metrics={},
            execution_logs="",
            error_details="No generated code available for execution",
            saved_model_path=""
        )

        return {
            "data": state["data"],
            "user_objective": state["user_objective"],
            "messages": [error_message],
            "data_analysis": state.get("data_analysis", {}),
            "target_analysis": state.get("target_analysis", {}),
            "feature_engineering": state.get("feature_engineering", {}),
        }

    execution_result = execute_python_code(generated_code, state["data"])

    if execution_result["status"] == "error":
        analysis_prompt = f"""
        Analyze this code execution error:

        Generated Code:
        {generated_code[:1000]}...

        Error Details:
        {execution_result['error']}

        Execution Logs:
        {execution_result['logs']}

        Provide analysis of what went wrong and suggestions for fixes.
        """

        response = llm.invoke([HumanMessage(content=analysis_prompt)])
        error_analysis = response.content

        print("=== CODE EXECUTOR ERROR ANALYSIS ===")
        print(error_analysis)
        print("=== END ERROR ANALYSIS ===")
    else:
        error_analysis = ""

    execution_message = CodeExecutionMessage(
        role="assistant",
        content=f"Code execution {execution_result['status']}: {execution_result.get('summary', '')}",
        type="code_execution",
        execution_status=execution_result["status"],
        model_metrics=execution_result.get("metrics", {}),
        execution_logs=execution_result["logs"],
        error_details=execution_result.get("error", "") + "\n" + error_analysis,
        saved_model_path=execution_result.get("model_path", "")
    )

    print("=== CODE EXECUTOR AGENT RESULTS ===")
    print(f"Status: {execution_result['status']}")
    print(f"Logs: {execution_result['logs']}")
    if execution_result.get('metrics'):
        print(f"Metrics: {execution_result['metrics']}")
    print("=== END CODE EXECUTOR RESULTS ===")

    return {
        "data": state["data"],
        "user_objective": state["user_objective"],
        "messages": [execution_message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "feature_engineering": state.get("feature_engineering", {}),
    }


def execute_python_code(code: str, data: str) -> dict:
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            data_file = os.path.join(temp_dir, "data.csv")
            with open(data_file, "w") as f:
                f.write(data)

            data_file_python = data_file.replace("\\", "/")

            modified_code = code.replace("'iris.csv'", f"'{data_file_python}'")
            modified_code = modified_code.replace('"iris.csv"', f'"{data_file_python}"')
            modified_code = modified_code.replace("'data.csv'", f"'{data_file_python}'")
            modified_code = modified_code.replace('"data.csv"', f'"{data_file_python}"')

            modified_code = modified_code.replace("file_path = 'iris.csv'", f"file_path = '{data_file_python}'")
            modified_code = modified_code.replace('file_path = "iris.csv"', f'file_path = "{data_file_python}"')

            modified_code = modified_code.replace("pd.read_csv('data.csv')", f"pd.read_csv('{data_file_python}')")
            modified_code = modified_code.replace('pd.read_csv("data.csv")', f'pd.read_csv("{data_file_python}")')

            if "pd.read_csv(" not in modified_code:
                data_loading = f"""
import pandas as pd
import numpy as np

data = pd.read_csv('{data_file_python}')

"""
                modified_code = data_loading + modified_code

            code_file = os.path.join(temp_dir, "ml_pipeline.py")
            with open(code_file, "w") as f:
                f.write(modified_code)

            result = subprocess.run(
                ["python", code_file],
                cwd=temp_dir,
                capture_output=True,
                text=True,
                timeout=300
            )

            if result.returncode == 0:
                output = result.stdout
                metrics = extract_metrics_from_output(output)

                return {
                    "status": "success",
                    "logs": output,
                    "metrics": metrics,
                    "summary": "Code executed successfully",
                    "model_path": os.path.join(temp_dir, "model.pkl") if os.path.exists(
                        os.path.join(temp_dir, "model.pkl")) else ""
                }
            else:
                return {
                    "status": "error",
                    "logs": result.stdout,
                    "error": result.stderr,
                    "summary": "Code execution failed"
                }

    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "logs": "",
            "error": "Code execution timed out after 5 minutes",
            "summary": "Execution timeout"
        }
    except Exception as e:
        return {
            "status": "error",
            "logs": "",
            "error": f"Execution error: {str(e)}\n{traceback.format_exc()}",
            "summary": "Execution exception"
        }


def extract_metrics_from_output(output: str) -> dict:
    metrics = {}
    lines = output.split('\n')

    for line in lines:
        line = line.strip()

        if 'accuracy' in line.lower() and ':' in line:
            try:
                parts = line.split(':')
                if len(parts) >= 2:
                    value_str = parts[1].strip()
                    value_str = ''.join(c for c in value_str if c.isdigit() or c == '.')
                    if value_str:
                        metrics['accuracy'] = float(value_str)
            except:
                pass

        elif 'accuracy' in line.lower():
            try:
                import re
                numbers = re.findall(r'\d+\.?\d*', line)
                if numbers:
                    value = float(numbers[0])
                    if value > 1:
                        value = value / 100
                    metrics['accuracy'] = value
            except:
                pass

        elif 'precision' in line.lower() and ':' in line:
            try:
                parts = line.split(':')
                if len(parts) >= 2:
                    value_str = parts[1].strip()
                    value_str = ''.join(c for c in value_str if c.isdigit() or c == '.')
                    if value_str:
                        metrics['precision'] = float(value_str)
            except:
                pass

        elif 'recall' in line.lower() and ':' in line:
            try:
                parts = line.split(':')
                if len(parts) >= 2:
                    value_str = parts[1].strip()
                    value_str = ''.join(c for c in value_str if c.isdigit() or c == '.')
                    if value_str:
                        metrics['recall'] = float(value_str)
            except:
                pass

        elif 'f1' in line.lower() and ':' in line:
            try:
                parts = line.split(':')
                if len(parts) >= 2:
                    value_str = parts[1].strip()
                    value_str = ''.join(c for c in value_str if c.isdigit() or c == '.')
                    if value_str:
                        metrics['f1_score'] = float(value_str)
            except:
                pass

    return metrics