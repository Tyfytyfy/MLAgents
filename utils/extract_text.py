
def extract_model_type_from_code(code: str) -> str:
    if "RandomForestClassifier" in code:
        return "Random Forest Classifier"
    elif "LogisticRegression" in code:
        return "Logistic Regression"
    elif "DecisionTreeClassifier" in code:
        return "Decision Tree Classifier"
    elif "SVC" in code or "SVM" in code:
        return "Support Vector Machine"
    elif "GradientBoostingClassifier" in code:
        return "Gradient Boosting Classifier"
    elif "LinearRegression" in code:
        return "Linear Regression"
    elif "RandomForestRegressor" in code:
        return "Random Forest Regressor"
    else:
        return "Unknown Model Type"


def get_generated_code_from_messages(messages) -> dict:
    for message in reversed(messages):
        msg_data = None

        if hasattr(message, 'additional_kwargs'):
            msg_data = message.additional_kwargs
        elif isinstance(message, dict):
            msg_data = message

        if msg_data and msg_data.get("type") == "code_generation":
            return {
                "generated_code": msg_data.get("generated_code", ""),
                "pipeline_code": msg_data.get("pipeline_code", ""),
                "model_code": msg_data.get("model_code", "")
            }
    return {"generated_code": "", "pipeline_code": "", "model_code": ""}


def get_validation_results_from_messages(messages) -> dict:
    for message in reversed(messages):
        msg_data = None

        if hasattr(message, 'additional_kwargs'):
            msg_data = message.additional_kwargs
        elif isinstance(message, dict):
            msg_data = message

        if msg_data and msg_data.get("type") == "validation":
            return {
                "validation_status": msg_data.get("validation_status", ""),
                "model_assessment": msg_data.get("model_assessment", ""),
                "performance_analysis": msg_data.get("performance_analysis", {}),
                "requirements_met": msg_data.get("requirements_met", {})
            }
    return {}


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
                "error_details": msg_data.get("error_details", ""),
                "feature_importance": msg_data.get("feature_importance", {})
            }
    return {}


def extract_algorithm_from_code(code: str) -> str:
    if "RandomForestClassifier" in code:
        return "Random Forest"
    elif "LogisticRegression" in code:
        return "Logistic Regression"
    elif "XGBClassifier" in code:
        return "XGBoost"
    elif "SVC" in code:
        return "SVM"
    elif "GradientBoostingClassifier" in code:
        return "Gradient Boosting"
    else:
        return "Unknown"