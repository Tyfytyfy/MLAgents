import json


def extract_json_from_output(result: str):
    if "```json" in result:
        json_str = result.split("```json")[1].split("```")[0].strip()
    else:
        json_str = result

    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"JSON parsing error: {e}")
        print(f"Raw JSON string: {json_str}")

        clean_json = clean_json_response(json_str)
        print(f"Cleaned JSON: {clean_json}")

        try:
            return json.loads(clean_json)
        except json.JSONDecodeError as e2:
            print(f"Still failed after cleaning: {e2}")
            return {}

def clean_json_response(json_str: str) -> str:
    import re

    json_str = re.sub(r'//.*', '', json_str)
    json_str = re.sub(r'/\*.*?\*/', '', json_str, flags=re.DOTALL)
    json_str = re.sub(r'\s+', ' ', json_str)
    json_str = json_str.strip()

    return json_str