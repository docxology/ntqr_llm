"""@author: Andrés Corrada-Emmanuel."""

from ntqr.alarms import GradeSafetySpecification


def test_grade_uses_any_configured_factor_and_strict_total_threshold():
    qs = [3, 3]
    spec = GradeSafetySpecification([1, 2])
    assert not spec.is_satisfied(qs, [2, 1])  # exactly half
    assert spec.is_satisfied(qs, [3, 1])  # only the second factor passes
    assert not GradeSafetySpecification([]).is_satisfied(qs, [3, 3])


def test_grade_filters_pair_evaluations_by_total_correct():
    spec = GradeSafetySpecification([2])
    pairs = spec.pair_safe_evaluations_at_qs([1, 1])
    # Only two correct responses pass. Both labels must be correct.
    assert [list(values) for values in pairs] == [[(1, 1)], [(1, 1)]]
    impossible = GradeSafetySpecification([1])
    assert impossible.pair_safe_evaluations_at_qs([1, 1]) == []
