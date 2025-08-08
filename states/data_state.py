from typing import TypedDict, List, Annotated

from langgraph.graph import add_messages


class DataAnalysisMessage(TypedDict):
    role: str
    content: str
    type: str
    data_profile: str
    columns: List[str]
    data_types: str
    missing_data: str

class TargetAnalysisMessage(TypedDict):
    role: str
    content: str
    type: str
    target_variable: str
    problem_type: str
    target_analysis: str

class FeatureEngineeringMessage(TypedDict):
    role: str
    content: str
    type: str
    feature_plan: str
    preprocessing_steps: List[str]
    encoding_method: str
    scaling_method: str
    features_to_drop: List[str]

class MLState(TypedDict):
    data: str
    messages: Annotated[list, add_messages]
    data_analysis: dict
    target_analysis: dict
    feature_engineering: dict
    user_objective: str
