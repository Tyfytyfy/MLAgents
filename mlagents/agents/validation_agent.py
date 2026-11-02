import json
import time
from datetime import datetime

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from mlagents.codegen.evaluation_template import hide_test, strip_test_lines
from mlagents.llm import get_llm

from mlagents.agents.explanation_agent import get_execution_results_from_messages
from mlagents.agent_utils.validation_agent_utils import create_error_validation_return_state, create_validation_return_state, \
    build_performance_comparison_context
from mlagents.state import MLState, ValidationMessage, SolutionSnapshot
from mlagents.utils.extract_json import extract_requirements_with_llm, extract_json_from_output

load_dotenv()


def validation_agent_node(state: MLState) -> MLState:
    print(state.get('execution_time'))
    print(state.get('total_tokens'))
    time.sleep(3)
    start = time.time()
    llm = None if state.get("validation_mode") == "threshold" else get_llm("validation_agent")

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
        end = time.time()
        return create_error_validation_return_state(state, error_message, None, end - start)

    # Tryb progowy (domyslny w studium): status wynika z progu z objective, bez LLM.
    # Sprawdzone: z calej odpowiedzi walidatora czytany byl wylacznie status, i to z
    # deterministycznym nadpisaniem ponizej progu - reszta tekstu (ok. 600 slow/iteracja,
    # ~15% kosztu) nie trafiala do zadnego agenta.
    threshold_mode = state.get("validation_mode") == "threshold"
    parsed_requirements = {} if threshold_mode else extract_requirements_with_llm(state["user_objective"], llm)

    opt_config = state.get("optimization_config", {})
    primary_metric = opt_config.get("primary_metric", "accuracy")
    metric_direction = opt_config.get("metric_direction", "maximize")
    secondary_metrics = opt_config.get("secondary_metrics", [])

    model_metrics = execution_results.get("model_metrics", {})
    primary_metric_normalized = primary_metric.replace(" ", "_")
    current_value = model_metrics.get(primary_metric, 0) or model_metrics.get(primary_metric_normalized, 0)

    print(f"=== VALIDATION METRICS ===")
    print(f"PRIMARY: {primary_metric} = {current_value:.4f}")
    def normalize_metric_key(m):
        mapping = {"f1": "f1_score", "roc auc": "roc_auc", "auc": "roc_auc"}
        return mapping.get(m, m.replace(" ", "_"))

    if secondary_metrics:
        print(f"SECONDARY:")
        for metric in secondary_metrics:
            val = model_metrics.get(metric, 0) or model_metrics.get(normalize_metric_key(metric), 0)
            print(f"  {metric} = {val:.4f}")
    print("==========================")

    comparison_context = build_performance_comparison_context(current_best, current_value, solution_history,
                                                              change_focus)

    prompt = f"""
    You are an advanced ML model validator with solution tracking capabilities.

    User Objective: {state['user_objective']}
    Extracted Requirements: {parsed_requirements}

    OPTIMIZATION CONFIG:
    - Primary metric being optimized: {primary_metric}
    - Target value: {opt_config.get('target_value') or 'not specified'}
    - Metric direction: {metric_direction}
    - Secondary metrics tracked: {', '.join(secondary_metrics) if secondary_metrics else 'none'}

    CURRENT EXECUTION RESULTS:
    - Status: {execution_results.get('execution_status', '')}
    - Model Metrics: {hide_test(execution_results.get('model_metrics', {}))}
    - Execution Logs: {strip_test_lines(execution_results.get('execution_logs', ''))}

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
    3. Check if model meets user requirements based on PRIMARY METRIC ({primary_metric})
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
            "{primary_metric}_requirement": true/false,
            "improvement_over_best": true/false,
            "focused_change_effective": true/false,
            "ready_for_production": true/false
        }}
    }}
    """

    if threshold_mode:
        response = None
        target = opt_config.get("target_value")
        try:
            target_f = float(target) if target is not None else None
        except (ValueError, TypeError):
            target_f = None
        met = (target_f is not None and
               (current_value >= target_f if metric_direction == "maximize" else current_value <= target_f))
        best_val = (current_best or {}).get("accuracy")
        improved = best_val is None or (current_value > best_val if metric_direction == "maximize"
                                        else current_value < best_val)
        parsed_result = {
            "validation_status": "passed" if met else "needs_improvement",
            "model_assessment": (f"{primary_metric}={current_value:.4f}; target="
                                 f"{target_f if target_f is not None else 'none'}; "
                                 f"best so far={best_val if best_val is not None else 'none'}"),
            "improvement_suggestions": [],
            "performance_analysis": {},
            "requirements_met": {f"{primary_metric}_requirement": bool(met),
                                 "improvement_over_best": bool(improved)},
        }
        print(f"=== VALIDATION (prog, bez LLM): {parsed_result['validation_status']} - {parsed_result['model_assessment']} ===")
    else:
        response = llm.invoke([HumanMessage(content=prompt)])
        result = response.content

        print("=== VALIDATION AGENT RAW RESPONSE ===")
        print(result)
        print("=== END VALIDATION RESPONSE ===")

        parsed_result = extract_json_from_output(result)

    target_value = opt_config.get("target_value")
    if target_value is not None and parsed_result.get("validation_status") == "passed":
        try:
            target_float = float(target_value)
            if metric_direction == "maximize" and current_value < target_float:
                print(f"=== OVERRIDE: LLM said 'passed' but {primary_metric}={current_value:.4f} < target={target_float:.4f} ===")
                parsed_result["validation_status"] = "needs_improvement"
                parsed_result["model_assessment"] = (
                    f"Target not met: {primary_metric}={current_value:.4f} < target={target_float:.4f}. "
                    + parsed_result.get("model_assessment", "")
                )
            elif metric_direction == "minimize" and current_value > target_float:
                print(f"=== OVERRIDE: LLM said 'passed' but {primary_metric}={current_value:.4f} > target={target_float:.4f} ===")
                parsed_result["validation_status"] = "needs_improvement"
                parsed_result["model_assessment"] = (
                    f"Target not met: {primary_metric}={current_value:.4f} > target={target_float:.4f}. "
                    + parsed_result.get("model_assessment", "")
                )
        except (ValueError, TypeError):
            pass

    if current_value > 0 and execution_results.get("execution_status") == "success":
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
            accuracy=current_value,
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

        if not current_best:
            updated_best_solution = new_snapshot
            print(f"=== FIRST BEST {primary_metric.upper()}: {current_value:.4f} ===")
        else:
            best_value = current_best.get("accuracy", 0)

            if metric_direction == "maximize":
                is_new_best = current_value > best_value
            else:
                is_new_best = current_value < best_value

            if is_new_best:
                updated_best_solution = new_snapshot
                print(f"=== NEW BEST {primary_metric.upper()}: {current_value:.4f} (previous: {best_value:.4f}) ===")
            else:
                updated_best_solution = current_best

        print(f"=== VALIDATION SNAPSHOT DEBUG ===")
        print(f"Created snapshot for iteration {state.get('iteration_count', 0)}")
        print(f"Current {primary_metric}: {current_value}")
        print(
            f"Best solution {primary_metric}: {updated_best_solution.get('accuracy', 0) if updated_best_solution else 'None'}")
        print("=== END VALIDATION SNAPSHOT DEBUG ===")
    else:
        updated_solution_history = state.get("solution_history", [])
        updated_best_solution = state.get("current_best_solution")
        print(f"=== NO SNAPSHOT CREATED: Execution failed or no {primary_metric} ===")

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

    end = time.time()
    return create_validation_return_state(state, validation_message, updated_solution_history, updated_best_solution,
                                          response, (end - start))