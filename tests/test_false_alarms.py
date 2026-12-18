"""NumPy's false warnings on some Apple chips: found where they are, hidden only there.

See ``robotsim/_false_alarms.py`` for what they are. A machine that gives them
cannot be made here, so the check is handed a product that warns the way that
machine's does, and the rest is tested on whatever machine this is.
"""
import warnings

import numpy as np

import robotsim.geometry  # noqa: F401  (loading any of the arithmetic runs the check)
from robotsim import _false_alarms

GIVEN = ("divide by zero encountered in matmul", "overflow encountered in matmul",
         "invalid value encountered in matmul")


def _as_on_an_m4(a, b):
    """A matrix product on a machine with the fault: right answer, every flag raised."""
    for message in GIVEN:
        warnings.warn(message, RuntimeWarning)
    return np.matmul(a, b)


def test_a_machine_that_reports_errors_for_a_sound_product_is_recognised():
    assert _false_alarms.reports_errors_that_are_not_there(product=_as_on_an_m4) is True


def test_what_was_found_at_the_start_is_what_this_machine_does():
    assert _false_alarms.FOUND is _false_alarms.reports_errors_that_are_not_there()


def test_the_check_leaves_no_warning_behind_and_changes_no_setting():
    before, state = list(warnings.filters), np.geterr()
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        _false_alarms.reports_errors_that_are_not_there(product=_as_on_an_m4)
    assert heard == []
    assert warnings.filters == before and np.geterr() == state


def test_only_the_warnings_about_matrix_products_are_hidden():
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        _false_alarms.quieten()
        for message in GIVEN + ("underflow encountered in matmul",):
            warnings.warn(message, RuntimeWarning)
        assert heard == []
        warnings.warn("invalid value encountered in divide", RuntimeWarning)
        warnings.warn("overflow encountered in multiply", RuntimeWarning)
        warnings.warn("overflow encountered in matmul", UserWarning)
    assert [str(w.message) for w in heard] == ["invalid value encountered in divide",
                                               "overflow encountered in multiply",
                                               "overflow encountered in matmul"]


def test_a_product_that_really_overflows_still_warns_unless_this_machine_cries_wolf():
    huge, ten = np.full((8, 3), 1e308), np.full((3, 3), 10.0)
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        if _false_alarms.FOUND:
            _false_alarms.quieten()
        with np.errstate(over="warn"):
            answer = huge @ ten
    assert np.all(np.isinf(answer))
    said = [str(w.message) for w in heard]
    assert said == [] if _false_alarms.FOUND else "overflow encountered in matmul" in said
