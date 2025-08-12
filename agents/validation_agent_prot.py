import json
import re
import time

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from states.data_state import MLState, ValidationMessage


def validation_agent_node(state: MLState) -> MLState:
    time.sleep(3)
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    execution_results = get_execution_results_from_messages(state.get("messages", []))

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

        return {
            "data_file_path": state["data_file_path"],
            "data_summary": state["data_summary"],
            "user_objective": state["user_objective"],
            "iteration_count": state.get("iteration_count", 0),
            "max_iterations": state.get("max_iterations", 3),
            "improvement_history": state.get("improvement_history", []),
            "messages": [error_message],
            "data_analysis": state.get("data_analysis", {}),
            "target_analysis": state.get("target_analysis", {}),
            "feature_engineering": state.get("feature_engineering", {}),
        }

    parsed_requirements = extract_requirements_with_llm(state["user_objective"], llm)

    prompt = f"""
    Validate this ML model based on user requirements and execution results:

    User Objective: {state['user_objective']}

    Extracted Requirements: {parsed_requirements}

    Execution Results:
    - Status: {execution_results.get('execution_status', '')}
    - Model Metrics: {execution_results.get('model_metrics', {})}
    - Execution Logs: {execution_results.get('execution_logs', '')}

    Data Analysis Context:
    - Problem Type: {state.get('target_analysis', {}).get('problem_type', '')}
    - Dataset Profile: {state.get('data_analysis', {}).get('profile', '')}
    - Feature Engineering: {state.get('feature_engineering', {}).get('plan', '')}

    Perform comprehensive validation:
    1. Check if model metrics meet the extracted requirements
    2. Analyze if model performance is appropriate for the problem
    3. Evaluate business requirements compliance
    4. Identify potential issues (overfitting, underfitting, etc.)
    5. Provide specific improvement suggestions if needed

    Return ONLY valid JSON in this exact format:
    {{
        "validation_status": "passed | failed | needs_improvement",
        "model_assessment": "detailed assessment of model performance and quality",
        "improvement_suggestions": ["suggestion1", "suggestion2", "suggestion3"],
        "performance_analysis": {{
            "metrics_evaluation": "analysis of accuracy, precision, etc.",
            "business_fit": "how well model meets business needs",
            "technical_quality": "code quality, model selection appropriateness"
        }},
        "requirements_met": {{
            "accuracy_requirement": true/false,
            "speed_requirement": true/false,
            "explainability_requirement": true/false,
            "other_requirements": true/false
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
    print(f"Requirements Met: {parsed_result['requirements_met']}")
    print(f"Assessment: {parsed_result['model_assessment']}")
    print("=== END VALIDATION RESULTS ===")

    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": state.get("max_iterations", 3),
        "improvement_history": state.get("improvement_history", []),
        "messages": [validation_message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "feature_engineering": state.get("feature_engineering", {}),
    }


def get_execution_results_from_messages(messages) -> dict:
    for message in reversed(messages):
        if hasattr(message, 'content'):
            if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "code_execution":
                return {
                    "execution_status": message.additional_kwargs.get("execution_status", ""),
                    "model_metrics": message.additional_kwargs.get("model_metrics", {}),
                    "execution_logs": message.additional_kwargs.get("execution_logs", ""),
                    "error_details": message.additional_kwargs.get("error_details", "")
                }
            elif "code_execution" in str(message.content) or "execution" in str(message.content):
                try:
                    import re
                    json_match = re.search(r'\{.*\}', str(message.content), re.DOTALL)
                    if json_match:
                        content_data = json.loads(json_match.group(0))
                        if content_data.get("type") == "code_execution":
                            return {
                                "execution_status": content_data.get("execution_status", ""),
                                "model_metrics": content_data.get("model_metrics", {}),
                                "execution_logs": content_data.get("execution_logs", ""),
                                "error_details": content_data.get("error_details", "")
                            }
                except:
                    pass
        elif isinstance(message, dict) and message.get("type") == "code_execution":
            return {
                "execution_status": message.get("execution_status", ""),
                "model_metrics": message.get("model_metrics", {}),
                "execution_logs": message.get("execution_logs", ""),
                "error_details": message.get("error_details", "")
            }

    print("=== DEBUG: MESSAGES FOUND ===")
    for i, msg in enumerate(messages):
        if hasattr(msg, 'content'):
            print(f"Message {i}: AIMessage, content preview: {str(msg.content)[:100]}")
            if hasattr(msg, 'additional_kwargs'):
                print(f"  additional_kwargs: {msg.additional_kwargs}")
        else:
            print(f"Message {i}: {type(msg)}, keys: {msg.keys() if isinstance(msg, dict) else 'N/A'}")
    print("=== END DEBUG ===")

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

        print("=== REQUIREMENTS EXTRACTION ===")
        print(result)
        print("=== END REQUIREMENTS ===")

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