from langgraph.constants import END
from langgraph.graph import StateGraph

from agents.code_execution_agent_prot import code_executor_agent_node
from agents.validation_agent_prot import validation_agent_node
from states.data_state import MLState
from agents.data_agent_prot import data_agent_node
from agents.target_agent_prot import target_agent_node
from agents.feature_agent_prot import feature_agent_node
from agents.code_generator_agent_prot import code_generator_agent_node


def create_ml_workflow():
    workflow = StateGraph(MLState)

    # nodes
    workflow.add_node('data_agent', data_agent_node)
    workflow.add_node('target_agent', target_agent_node)
    workflow.add_node('feature_agent', feature_agent_node)
    workflow.add_node('code_generator_agent', code_generator_agent_node)
    workflow.add_node('code_executor_agent', code_executor_agent_node)
    workflow.add_node('validation_agent', validation_agent_node)

    # entry point and edges
    workflow.set_entry_point('data_agent')
    workflow.add_edge('data_agent', 'target_agent')
    workflow.add_edge('target_agent', 'feature_agent')
    workflow.add_edge('feature_agent', 'code_generator_agent')
    workflow.add_edge('code_generator_agent', 'code_executor_agent')
    workflow.add_edge('code_executor_agent', 'validation_agent')
    workflow.add_edge('validation_agent', END)

    return workflow.compile()


def get_analysis_results(final_state: MLState) -> dict:
    return {
        "data_analysis": final_state.get("data_analysis", {}),
        "target_analysis": final_state.get("target_analysis", {}),
        "feature_engineering": final_state.get("feature_engineering", {}),
        "messages": final_state.get("messages", [])
    }


def get_generated_code(final_state: MLState) -> dict:
    messages = final_state.get("messages", [])

    for message in messages:
        if message.get("type") == "code_generation":
            return {
                "generated_code": message.get("generated_code", ""),
                "pipeline_code": message.get("pipeline_code", ""),
                "model_code": message.get("model_code", "")
            }

    return {
        "generated_code": "",
        "pipeline_code": "",
        "model_code": ""
    }


def get_execution_results(final_state: MLState) -> dict:
    messages = final_state.get("messages", [])

    for message in messages:
        if hasattr(message, 'content'):
            if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "code_execution":
                return {
                    "execution_status": message.additional_kwargs.get("execution_status", ""),
                    "model_metrics": message.additional_kwargs.get("model_metrics", {}),
                    "execution_logs": message.additional_kwargs.get("execution_logs", ""),
                    "error_details": message.additional_kwargs.get("error_details", ""),
                    "saved_model_path": message.additional_kwargs.get("saved_model_path", "")
                }
        elif isinstance(message, dict) and message.get("type") == "code_execution":
            return {
                "execution_status": message.get("execution_status", ""),
                "model_metrics": message.get("model_metrics", {}),
                "execution_logs": message.get("execution_logs", ""),
                "error_details": message.get("error_details", ""),
                "saved_model_path": message.get("saved_model_path", "")
            }

    return {
        "execution_status": "",
        "model_metrics": {},
        "execution_logs": "",
        "error_details": "",
        "saved_model_path": ""
    }


def get_validation_results(final_state: MLState) -> dict:
    messages = final_state.get("messages", [])

    for message in messages:
        if hasattr(message, 'content'):
            if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "validation":
                return {
                    "validation_status": message.additional_kwargs.get("validation_status", ""),
                    "model_assessment": message.additional_kwargs.get("model_assessment", ""),
                    "improvement_suggestions": message.additional_kwargs.get("improvement_suggestions", []),
                    "performance_analysis": message.additional_kwargs.get("performance_analysis", {}),
                    "requirements_met": message.additional_kwargs.get("requirements_met", {})
                }
        elif isinstance(message, dict) and message.get("type") == "validation":
            return {
                "validation_status": message.get("validation_status", ""),
                "model_assessment": message.get("model_assessment", ""),
                "improvement_suggestions": message.get("improvement_suggestions", []),
                "performance_analysis": message.get("performance_analysis", {}),
                "requirements_met": message.get("requirements_met", {})
            }

    return {
        "validation_status": "",
        "model_assessment": "",
        "improvement_suggestions": [],
        "performance_analysis": {},
        "requirements_met": {}
    }
