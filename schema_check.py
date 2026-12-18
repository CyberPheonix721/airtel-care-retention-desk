"""Part A, Task 4: validate a subscriber record against a schema.

validate_record(record, schema) returns a list of (field, rule) pairs, one for every rule a field breaks.
It never normalises a value: "One-Year" is a violation of the contract rule, not something to fix.
"""

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = {"", "NA", "null", "None"}   # placeholders that mean "no value"


def is_missing(value):
    """True for None, an empty string or a placeholder such as NA / null / None."""
    return value is None or str(value).strip() in MISSING


def safe_int(value):
    """Convert to int, or return None if the value is not a whole number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != int(number):
        return None
    return int(number)


def safe_float(value):
    """Convert to float, or return None if the value is not a number."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


CONVERTERS = {"int": safe_int, "float": safe_float, "str": lambda v: v}


def validate_record(record, schema):
    """Check one record (a dict of field -> value). Rules run in the order: required, type, min, max, allowed."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)
        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue                                   # a missing value stops further checks on this field
        converted = CONVERTERS[rules["type"]](value)
        if converted is None:
            problems.append((field, "type"))
            continue                                   # cannot compare a value that is not a number
        if "min" in rules and converted < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and converted > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and converted not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems
