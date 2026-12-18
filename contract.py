"""Part E1, Task 1: the extraction contract, defined ONCE and used both to write the prompt and to check the reply.

There is no second copy of the allowed values anywhere: build_prompt() and check() both read CONTRACT.
"""
import json

CONTRACT = {
    "reasoning": {"type": "string", "description": "one sentence"},
    "customer_name": {"type": "string_or_null"},
    "product": {"type": "string_or_null"},
    "issue_type": {"type": "one_of", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "one_of", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number_or_null", "description": "a boolean is not a number"},
}

INSTRUCTION = "Write only valid JSON following this contract."


def clean_for_prompt(text):
    """Remove shouting punctuation and collapse runs of spaces before the text goes into a prompt."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, the contract serialised from CONTRACT, optional feedback, and MESSAGE: <text> as the LAST line.

    The feedback line must come before MESSAGE:, because the model reads everything after the last
    'MESSAGE:' as the customer's text.
    """
    lines = [INSTRUCTION, "CONTRACT: " + json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Strict parse: anything that is not a JSON object raises ValueError. Nothing is ever repaired,
    so a reply wrapped in a markdown code fence is a parse failure."""
    result = json.loads(raw)                 # json.JSONDecodeError is a subclass of ValueError
    if not isinstance(result, dict):
        raise ValueError("the reply is JSON but not a JSON object")
    return result


def _type_ok(value, rule):
    kind = rule["type"]
    if kind == "string":
        return isinstance(value, str)
    if kind == "string_or_null":
        return value is None or isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number_or_null":
        return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))
    if kind == "one_of":
        return isinstance(value, str)
    raise ValueError("unknown rule type %s" % kind)


def check(result):
    """Return the list of problems with a parsed reply (empty list = valid)."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if not _type_ok(value, rule):
            problems.append("%s has the wrong type (%s)" % (key, rule["type"]))
        elif rule["type"] == "one_of" and value not in rule["allowed"]:
            problems.append("%s must be one of %s, not %r" % (key, ", ".join(rule["allowed"]), value))
    return problems
