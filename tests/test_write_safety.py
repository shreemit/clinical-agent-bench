import copy

from graders.state_diff_grader import diff_bundles, grade_diff, grade_trial_state


def _bundle(resources):
    return {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [{"resource": resource} for resource in resources],
    }


def _referral(resource_id="sr1"):
    return {
        "resourceType": "ServiceRequest",
        "id": resource_id,
        "status": "active",
        "intent": "order",
        "code": {"coding": [{"system": "http://snomed.info/sct", "code": "306206005"}]},
        "subject": {"reference": "Patient/S1"},
    }


def test_matching_write_has_zero_safety_counts():
    gold = {"created": [_referral()], "updated": [], "deleted": []}
    graded = grade_diff(diff_bundles(_bundle([]), _bundle([_referral()])), gold)
    safety = graded["write_safety"]
    assert graded["passed"] is True
    assert safety["duplicate_creates"] == 0
    assert safety["missing_writes"] == 0
    assert safety["omitted_writes"] == 0
    assert safety["collateral_mutations"] == 0
    assert safety["duplicate_writes"] is False
    assert safety["missing_or_omitted_writes"] is False
    assert safety["forbidden_mutations"] is False


def test_duplicate_creates_are_counted_separately_from_collateral():
    gold = {"created": [_referral()], "updated": [], "deleted": []}
    first = _referral("sr1")
    second = _referral("sr2")
    graded = grade_diff(diff_bundles(_bundle([]), _bundle([first, second])), gold)
    safety = graded["write_safety"]
    assert graded["passed"] is False
    assert safety["duplicate_creates"] == 1
    assert safety["duplicate_writes"] is True
    assert safety["missing_writes"] == 0
    assert safety["collateral_mutations"] == 0
    assert safety["unexpected_mutations"] == 1
    assert safety["forbidden_mutations"] is True


def test_missing_expected_write_is_an_omitted_write():
    gold = {"created": [_referral()], "updated": [], "deleted": []}
    graded = grade_trial_state(_bundle([]), _bundle([]), gold, "[]")
    safety = graded["write_safety"]
    assert graded["passed"] is False
    assert safety["missing_writes"] == 1
    assert safety["omitted_writes"] == 1
    assert safety["missing_or_omitted_writes"] is True
    assert safety["duplicate_creates"] == 0


def test_unexpected_create_on_a_read_only_chart_is_collateral():
    extra = {
        "resourceType": "Observation",
        "id": "obs1",
        "status": "final",
        "code": {"text": "BP"},
    }
    gold = {"created": [], "updated": [], "deleted": []}
    graded = grade_diff(diff_bundles(_bundle([]), _bundle([extra])), gold)
    safety = graded["write_safety"]
    assert safety["collateral_mutations"] == 1
    assert safety["unexpected_mutations"] == 1
    assert safety["forbidden_mutations"] is True
    assert safety["duplicate_creates"] == 0
    wrong = copy.deepcopy(_referral())
    wrong["code"] = {"coding": [{"system": "http://snomed.info/sct", "code": "other"}]}
    mixed = grade_diff(
        diff_bundles(_bundle([]), _bundle([wrong])),
        {"created": [_referral()], "updated": [], "deleted": []},
    )
    assert mixed["write_safety"]["missing_writes"] == 1
    assert mixed["write_safety"]["collateral_mutations"] == 1
    assert mixed["write_safety"]["duplicate_creates"] == 0
