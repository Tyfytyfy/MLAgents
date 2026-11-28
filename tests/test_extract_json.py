"""Parser odpowiedzi JSON: tolerancja śmieci po obiekcie, nienaruszalność treści stringów (kod Pythona)."""
import json

from mlagents.utils.extract_json import extract_json_from_output

CODE = "if a:\n    for c in cols:\n        x = n // 2  # komentarz\n"


def test_valid_json():
    assert extract_json_from_output(json.dumps({"generated_code": CODE})) == {"generated_code": CODE}


def test_trailing_brace_keeps_code():
    out = extract_json_from_output(json.dumps({"generated_code": CODE}) + "}")
    assert out == {"generated_code": CODE}


def test_trailing_text_and_fence():
    raw = "Here you go:\n```json\n" + json.dumps({"generated_code": CODE}) + "\n}\n```\nDone."
    assert extract_json_from_output(raw) == {"generated_code": CODE}


def test_prefix_text_without_fence():
    raw = "Sure! " + json.dumps({"generated_code": CODE}) + " hope it helps"
    assert extract_json_from_output(raw) == {"generated_code": CODE}


def test_literal_newlines_in_string():
    raw = '{"generated_code": "if a:\n    b = 1\n"}'
    assert extract_json_from_output(raw) == {"generated_code": "if a:\n    b = 1\n"}


def test_comments_outside_strings_removed_inside_kept():
    raw = '{\n  // komentarz\n  "generated_code": "x = 7 // 2  # http://a.b"\n}'
    assert extract_json_from_output(raw) == {"generated_code": "x = 7 // 2  # http://a.b"}


def test_garbage_returns_empty():
    assert extract_json_from_output("no json here") == {}
