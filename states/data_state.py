from typing import TypedDict, List


class DataState(TypedDict):
    data: str
    data_profile: str
    columns: List[str]
    data_types: str
    missing_data: str
    target_variable: str
    problem_type: str
    target_analysis: str
    feature_plan: str
    preprocessing_steps: List[str]
    encoding_method: str
    scaling_method: str
    features_to_drop: List[str]
