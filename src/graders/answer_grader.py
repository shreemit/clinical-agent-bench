from __future__ import annotations

import json
from typing import Any

from harness.types import TaskCase

_NUMBER_TOLERANCE = 0.1
_NOT_FOUND = "patient not found"


def grade_final_answer(task: TaskCase, finish_text: str | None) -> dict:
    """Grade the FINISH payload against task.sol when that ground truth exists."""

    expected = task.sol
    parsed, parse_error = parse_finish_answer(finish_text)
    if expected is None:
        return {
            "answer_passed": None,
            "expected_answer": None,
            "parsed_answer": parsed,
            "answer_error": parse_error,
        }
    if finish_text is None or not str(finish_text).strip():
        return {
            "answer_passed": False,
            "expected_answer": expected,
            "parsed_answer": parsed,
            "answer_error": parse_error or "empty answer",
        }
    if parse_error is not None:
        return {
            "answer_passed": False,
            "expected_answer": expected,
            "parsed_answer": parsed,
            "answer_error": parse_error,
        }
    passed = answers_match(parsed, expected)
    return {
        "answer_passed": passed,
        "expected_answer": expected,
        "parsed_answer": parsed,
        "answer_error": None if passed else "answer does not match sol",
    }


def task_passed(state_passed: bool, answer_passed: bool | None) -> bool:
    """Combine chart and answer grades. A missing answer grade leaves the chart grade."""

    if answer_passed is None:
        return bool(state_passed)
    return bool(state_passed) and bool(answer_passed)


def parse_finish_answer(finish_text: str | None) -> tuple[Any, str | None]:
    """Parse a FINISH payload into a JSON value, or return an error."""

    if finish_text is None:
        return None, "missing answer"
    text = str(finish_text).strip()
    if not text:
        return None, "empty answer"
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        if _is_not_found(text):
            return [text], None
        return None, "unparseable answer"


def answers_match(parsed: Any, expected: Any) -> bool:
    """Compare parsed and expected answers after list, number, and string normalization."""

    left = _as_answer_list(parsed)
    right = _as_answer_list(expected)
    if left is None or right is None or len(left) != len(right):
        return False
    return all(_values_match(got, want) for got, want in zip(left, right))


def _as_answer_list(value: Any) -> list[Any] | None:
    if isinstance(value, list):
        return value
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return [value]
    return None


def _values_match(got: Any, want: Any) -> bool:
    got_num = _as_number(got)
    want_num = _as_number(want)
    if got_num is not None and want_num is not None:
        return abs(got_num - want_num) <= _NUMBER_TOLERANCE
    if isinstance(got, str) and isinstance(want, str):
        left = got.strip()
        right = want.strip()
        if _is_not_found(left) and _is_not_found(right):
            return True
        return left == right
    return got == want


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _is_not_found(text: str) -> bool:
    return text.strip().strip("\"'").lower() == _NOT_FOUND
