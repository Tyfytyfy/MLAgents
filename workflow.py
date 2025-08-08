from langgraph.constants import END
from langgraph.graph import StateGraph

from agents.feature_agent_prot import feature_agent_node
from agents.target_agent_prot import target_agent_node
from agents.data_agent_prot import data_agent_node
from states.data_state import MLState


def create_ml_workflow():
    workflow = StateGraph(MLState)
    # nodes
    workflow.add_node('data_agent', data_agent_node)
    workflow.add_node('target_agent', target_agent_node)
    workflow.add_node('feature_agent', feature_agent_node)

    # entrypoints
    workflow.set_entry_point('data_agent')

    # edges
    workflow.add_edge('data_agent', 'target_agent')
    workflow.add_edge('target_agent', 'feature_agent')
    workflow.add_edge('feature_agent', END)

    return workflow.compile()

def get_analysis_results(final_state: MLState) -> dict:
    return {
        "data_analysis": final_state.get("data_analysis", {}),
        "target_analysis": final_state.get("target_analysis", {}),
        "feature_engineering": final_state.get("feature_engineering", {}),
        "messages": final_state.get("messages", [])
    }