import json
from src.database.db import run_query_safe, normalize_phone, verify_database


def test_basic_select():
    rows = json.loads(run_query_safe("SELECT COUNT(*) AS n FROM Customer"))
    assert rows[0]["n"] == 59

def test_parameterized_query():
    rows = json.loads(run_query_safe(
        "SELECT CustomerId FROM Customer WHERE CustomerId = :cid", {"cid": 1}))
    assert len(rows) == 1 and rows[0]["CustomerId"] == 1

def test_empty_results_return_empty_list():
    assert run_query_safe(
        "SELECT * FROM Customer WHERE CustomerId = :c", {"c": -1}) == "[]"

def test_output_is_valid_json():
    json.loads(run_query_safe("SELECT * FROM Genre"))

def test_injection_string_is_treated_as_data():
    out = run_query_safe(
        "SELECT * FROM Customer WHERE Email = :e", {"e": "' OR '1'='1"})
    assert out == "[]"

def test_phone_international():
    assert normalize_phone("+1 (555) 123-4567") == "+15551234567"

def test_phone_domestic_digits():
    assert normalize_phone("5551234567") == "5551234567"

def test_phone_with_dashes():
    assert normalize_phone("555-123-4567") == "5551234567"

def test_phone_empty_string():
    assert normalize_phone("") == ""

def test_phone_none():
    assert normalize_phone(None) == ""

def test_phone_plus_prefix_preserved():
    assert normalize_phone("+44 20 7946 0958").startswith("+")

def test_health_check():
    h = verify_database()
    assert h["healthy"] and h["table_count"] > 0