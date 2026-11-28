import json

from langchain_core.messages import HumanMessage


def extract_json_from_output(result: str):
    """Pierwszy obiekt JSON z odpowiedzi modelu; {} gdy go nie ma.

    Tolerancja (bez ruszania treści stringów, czyli kodu): blok ```json, tekst przed/po obiekcie
    (np. nadmiarowa klamra), dosłowne znaki nowej linii w stringach, komentarze // i /* */ POZA stringami."""
    candidates = []
    if "```json" in result:
        candidates.append(result.split("```json")[1].split("```")[0].strip())
    candidates.append(result)
    try:
        return json.loads(candidates[0])
    except json.JSONDecodeError as e:
        print(f"JSON parsing error: {e}")
        print(f"Raw JSON string: {candidates[0]}")
    for text in candidates:
        for variant in (text, _strip_comments(text)):
            obj = _first_object(variant)
            if obj is not None:
                print("JSON odzyskany tolerancyjnie (pierwszy obiekt, treść stringów nietknięta)")
                return obj
    print("Still failed after cleaning")
    return {}


def _first_object(text: str):
    decoder = json.JSONDecoder(strict=False)
    i = text.find("{")
    while i != -1:
        try:
            obj, _ = decoder.raw_decode(text, i)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        i = text.find("{", i + 1)
    return None


def _strip_comments(text: str) -> str:
    """Usuwa komentarze // i /* */ tylko poza literałami stringów JSON."""
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif c == '"':
            in_str = True
            out.append(c)
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j == -1 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j == -1 else j + 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def clean_json_response(json_str: str) -> str:
    """Pozostawione dla zgodności: usuwa komentarze poza stringami (bez sklejania białych znaków)."""
    return _strip_comments(json_str).strip()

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