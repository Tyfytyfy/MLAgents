import json
import time
from datetime import datetime

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from states.data_state import MLState, ValidationMessage, SolutionSnapshot

load_dotenv()


def validation_agent_node(state: MLState) -> MLState:
    time.sleep(3)
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    execution_results = get_execution_results_from_messages(state.get("messages", []))
    current_best = state.get("current_best_solution")
    solution_history = state.get("solution_history", [])
    change_focus = state.get("change_focus")

    if not execution_results or execution_results.get("execution_status") != "success":
        error_message = ValidationMessage(
            role="assistant",
            content="Validation failed: No successful execution results found",
            type="validation",
            validation_status="failed",
            model_assessment="Cannot validate model - execution failed or no results found",
            improvement_suggestions=["Fix code execution errors first", "Check message passing between agents"],
            performance_analysis={},
            requirements_met={}
        )

        existing_messages = state.get("messages", [])
        return {
            "data_file_path": state["data_file_path"],
            "data_summary": state["data_summary"],
            "user_objective": state["user_objective"],
            "iteration_count": state.get("iteration_count", 0),
            "max_iterations": state.get("max_iterations", 3),
            "improvement_history": state.get("improvement_history", []),
            "messages": existing_messages + [error_message],
            "data_analysis": state.get("data_analysis", {}),
            "target_analysis": state.get("target_analysis", {}),
            "feature_engineering": state.get("feature_engineering", {}),
            "solution_history": state.get("solution_history", []),
            "current_best_solution": state.get("current_best_solution"),
            "change_focus": state.get("change_focus")
        }

    parsed_requirements = extract_requirements_with_llm(state["user_objective"], llm)
    current_accuracy = execution_results.get("model_metrics", {}).get("accuracy", 0)

    comparison_context = build_performance_comparison_context(current_best, current_accuracy, solution_history,
                                                              change_focus)

    prompt = f"""
    You are an advanced ML model validator with solution tracking capabilities.

    User Objective: {state['user_objective']}
    Extracted Requirements: {parsed_requirements}

    CURRENT EXECUTION RESULTS:
    - Status: {execution_results.get('execution_status', '')}
    - Model Metrics: {execution_results.get('model_metrics', {})}
    - Execution Logs: {execution_results.get('execution_logs', '')}

    PERFORMANCE COMPARISON CONTEXT:
    {comparison_context}

    DATA & MODEL CONTEXT:
    - Problem Type: {state.get('target_analysis', {}).get('problem_type', '')}
    - Dataset Profile: {state.get('data_analysis', {}).get('profile', '')}
    - Feature Engineering: {state.get('feature_engineering', {}).get('plan', '')}
    - Change Focus This Iteration: {change_focus or 'initial_run'}

    VALIDATION CRITERIA:
    1. Compare current performance against best historical performance
    2. Evaluate if the focused change (if any) had positive impact
    3. Check if model meets user requirements
    4. Assess model quality and potential issues
    5. Determine if this solution should become the new best solution

    Your decision logic:
    - "passed": Current model meets requirements AND (is best so far OR shows clear improvement)
    - "needs_improvement": Model works but has clear improvement potential
    - "failed": Model has serious issues or significantly worse than best solution

    Return ONLY valid JSON in this exact format:
    {{
        "validation_status": "passed | failed | needs_improvement",
        "model_assessment": "detailed assessment comparing current vs best solution and evaluating the focused change impact",
        "improvement_suggestions": ["specific suggestion based on comparison with best solution"],
        "performance_analysis": {{
            "current_vs_best": "direct comparison with best solution",
            "change_impact": "assessment of whether the focused change helped",
            "business_fit": "how well model meets business needs",
            "technical_quality": "model quality assessment"
        }},
        "requirements_met": {{
            "accuracy_requirement": true/false,
            "improvement_over_best": true/false,
            "focused_change_effective": true/false,
            "ready_for_production": true/false
        }}
    }}
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    print("=== VALIDATION AGENT RAW RESPONSE ===")
    print(result)
    print("=== END VALIDATION RESPONSE ===")

    if "```json" in result:
        json_str = result.split("```json")[1].split("```")[0].strip()
    else:
        json_str = result

    parsed_result = json.loads(json_str)

    if current_accuracy > 0 and execution_results.get("execution_status") == "success":
        generated_code = ""
        messages = state.get("messages", [])

        for message in reversed(messages):
            msg_data = None
            if hasattr(message, 'additional_kwargs'):
                msg_data = message.additional_kwargs
            elif isinstance(message, dict):
                msg_data = message

            if msg_data and msg_data.get("type") == "code_generation":
                generated_code = msg_data.get("generated_code", "")
                break

        new_snapshot = SolutionSnapshot(
            iteration=state.get("iteration_count", 0),
            accuracy=current_accuracy,
            model_metrics=execution_results.get("model_metrics", {}),
            data_analysis=state.get("data_analysis", {}),
            target_analysis=state.get("target_analysis", {}),
            feature_engineering=state.get("feature_engineering", {}),
            generated_code=generated_code,
            status="success",
            timestamp=datetime.now().isoformat()
        )

        updated_solution_history = state.get("solution_history", []).copy()
        updated_solution_history.append(new_snapshot)

        current_best = state.get("current_best_solution")
        updated_best_solution = current_best

        if not current_best or current_accuracy > current_best.get("accuracy", 0):
            updated_best_solution = new_snapshot
            print(f"=== NEW BEST SOLUTION: {current_accuracy:.2f}% ===")

        print(f"=== VALIDATION SNAPSHOT DEBUG ===")
        print(f"Created snapshot for iteration {state.get('iteration_count', 0)}")
        print(f"Current accuracy: {current_accuracy}")
        print(
            f"Best solution accuracy: {updated_best_solution.get('accuracy', 0) if updated_best_solution else 'None'}")
        print("=== END VALIDATION SNAPSHOT DEBUG ===")
    else:
        updated_solution_history = state.get("solution_history", [])
        updated_best_solution = state.get("current_best_solution")
        print("=== NO SNAPSHOT CREATED: Execution failed or no accuracy ===")

    validation_message = ValidationMessage(
        role="assistant",
        content=f"Model validation {parsed_result['validation_status']}: {parsed_result['model_assessment'][:100]}...",
        type="validation",
        validation_status=parsed_result["validation_status"],
        model_assessment=parsed_result["model_assessment"],
        improvement_suggestions=parsed_result["improvement_suggestions"],
        performance_analysis=parsed_result["performance_analysis"],
        requirements_met=parsed_result["requirements_met"]
    )

    print("=== VALIDATION AGENT RESULTS ===")
    print(f"Status: {parsed_result['validation_status']}")
    print(f"Current vs Best: {parsed_result['performance_analysis'].get('current_vs_best', 'N/A')}")
    print(f"Change Impact: {parsed_result['performance_analysis'].get('change_impact', 'N/A')}")
    print("=== END VALIDATION RESULTS ===")

    existing_messages = state.get("messages", [])
    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": state.get("max_iterations", 3),
        "improvement_history": state.get("improvement_history", []),
        "messages": existing_messages + [validation_message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "feature_engineering": state.get("feature_engineering", {}),
        "solution_history": updated_solution_history,
        "current_best_solution": updated_best_solution,
        "change_focus": state.get("change_focus")
    }


def build_performance_comparison_context(current_best: SolutionSnapshot, current_accuracy: float, solution_history: list,
                                         change_focus: str) -> str:
    if not current_best:
        return f"FIRST SOLUTION: Current accuracy {current_accuracy:.3f} - no previous solutions to compare with."

    best_accuracy = current_best.get("accuracy", 0)
    improvement = current_accuracy - best_accuracy

    context_parts = []
    context_parts.append(f"PERFORMANCE COMPARISON:")
    context_parts.append(
        f"- Best Solution: {best_accuracy:.3f} accuracy (Iteration {current_best.get('iteration', 'N/A')})")
    context_parts.append(f"- Current Result: {current_accuracy:.3f} accuracy")
    context_parts.append(f"- Difference: {improvement:+.3f}")

    if change_focus:
        context_parts.append(f"- Change Focus: {change_focus}")

    if improvement > 0.02:
        context_parts.append("- ASSESSMENT: Significant improvement - this could be the new best solution")
    elif improvement > 0.005:
        context_parts.append("- ASSESSMENT: Marginal improvement - modest progress")
    elif improvement > -0.005:
        context_parts.append("- ASSESSMENT: Similar performance - no clear change")
    elif improvement > -0.02:
        context_parts.append("- ASSESSMENT: Marginal degradation - minor setback")
    else:
        context_parts.append("- ASSESSMENT: Significant degradation - this approach is not working")

    if len(solution_history) > 0:
        context_parts.append(f"\nRECENT PERFORMANCE TREND:")
        for solution in solution_history[-3:]:
            context_parts.append(f"- Iteration {solution['iteration']}: {solution['accuracy']:.3f}")

    return "\n".join(context_parts)


def get_execution_results_from_messages(messages) -> dict:
    for message in reversed(messages):
        msg_data = None

        if hasattr(message, 'additional_kwargs'):
            msg_data = message.additional_kwargs
        elif isinstance(message, dict):
            msg_data = message

        if msg_data and msg_data.get("type") == "code_execution":
            return {
                "execution_status": msg_data.get("execution_status", ""),
                "model_metrics": msg_data.get("model_metrics", {}),
                "execution_logs": msg_data.get("execution_logs", ""),
                "error_details": msg_data.get("error_details", "")
            }

    return {}


def extract_requirements_with_llm(user_objective: str, llm) -> dict:
    requirements_prompt = f"""
    Extract specific ML model requirements from this user objective:

    User Objective: {user_objective}

    Identify and extract any mentioned requirements such as:
    - Minimum accuracy/performance thresholds
    - Maximum training time or speed requirements  
    - Model explainability/interpretability needs
    - Model size or resource constraints
    - Custom metrics (R², MAE, precision, recall, etc.)
    - Business constraints or domain-specific needs

    Return ONLY valid JSON in this exact format:
    {{
        "min_accuracy": 0.7,
        "max_training_time_seconds": 300,
        "explainable": false,
        "model_size_limit_mb": null,
        "custom_metrics": {{
            "min_r2": null,
            "max_mae": null,
            "min_precision": null,
            "min_recall": null
        }},
        "business_constraints": ["constraint1", "constraint2"],
        "other_requirements": ["requirement1", "requirement2"]
    }}

    If no specific requirement is mentioned, use reasonable defaults for the domain.
    Set null for requirements that are not specified.
    """

    try:
        response = llm.invoke([HumanMessage(content=requirements_prompt)])
        result = response.content

        if "```json" in result:
            json_str = result.split("```json")[1].split("```")[0].strip()
        else:
            json_str = result

        return json.loads(json_str)

    except Exception as e:
        print(f"Error extracting requirements: {e}")
        return {
            "min_accuracy": 0.7,
            "max_training_time_seconds": 300,
            "explainable": False,
            "model_size_limit_mb": None,
            "custom_metrics": {},
            "business_constraints": [],
            "other_requirements": []
        }