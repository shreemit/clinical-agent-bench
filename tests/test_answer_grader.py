from graders.answer_grader import grade_final_answer, parse_finish_answer, task_passed
from harness.types import TaskCase
from tasks_io import load_task_file


def _task(sol):
    return TaskCase(
        id="task1_1",
        instruction="lookup",
        context="",
        sol=sol,
        eval_mrn="S6534835",
    )


def test_json_array_matches_task1_sol():
    task = load_task_file()["task1_1"]
    graded = grade_final_answer(task, '["S6534835"]')
    assert graded["answer_passed"] is True
    assert graded["parsed_answer"] == ["S6534835"]
    assert graded["expected_answer"] == ["S6534835"]
    assert task_passed(True, graded["answer_passed"]) is True


def test_wrong_or_not_found_answer_fails_when_sol_is_an_mrn():
    task = load_task_file()["task1_1"]
    wrong = grade_final_answer(task, '["Patient not found"]')
    assert wrong["answer_passed"] is False
    other = grade_final_answer(task, '["S000"]')
    assert other["answer_passed"] is False
    assert task_passed(True, False) is False


def test_patient_not_found_matches_with_or_without_json():
    task = load_task_file()["task1_29"]
    assert task.sol == ["Patient not found"]
    assert grade_final_answer(task, '["Patient not found"]')["answer_passed"] is True
    assert grade_final_answer(task, '"Patient not found"')["answer_passed"] is True
    assert grade_final_answer(task, "Patient not found")["answer_passed"] is True
    assert grade_final_answer(task, "patient not found")["answer_passed"] is True
    assert grade_final_answer(task, '["S6534835"]')["answer_passed"] is False


def test_numeric_and_string_normalization():
    task = _task([73])
    assert grade_final_answer(task, "[73]")["answer_passed"] is True
    assert grade_final_answer(task, "[73.0]")["answer_passed"] is True
    assert grade_final_answer(task, '["73"]')["answer_passed"] is True
    assert grade_final_answer(task, "73")["answer_passed"] is True
    close = _task([1.2])
    assert grade_final_answer(close, "[1.25]")["answer_passed"] is True
    assert grade_final_answer(close, "[1.4]")["answer_passed"] is False


def test_empty_and_unparseable_answers_fail_when_sol_exists():
    task = load_task_file()["task1_1"]
    empty = grade_final_answer(task, "")
    assert empty["answer_passed"] is False
    assert empty["answer_error"] == "empty answer"
    missing = grade_final_answer(task, None)
    assert missing["answer_passed"] is False
    bad = grade_final_answer(task, "not-json")
    assert bad["answer_passed"] is False
    assert bad["answer_error"] == "unparseable answer"
    parsed, error = parse_finish_answer("[")
    assert parsed is None
    assert error == "unparseable answer"


def test_tasks_without_sol_leave_answer_passed_unset():
    task = load_task_file()["task2_1"]
    graded = grade_final_answer(task, "[73]")
    assert task.sol is None
    assert graded["answer_passed"] is None
    assert graded["expected_answer"] is None
    assert graded["parsed_answer"] == [73]
    assert task_passed(True, None) is True
    assert task_passed(False, None) is False
