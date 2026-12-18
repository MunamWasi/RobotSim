"""What every test starts from, however the suite was started.

``./run test`` runs pytest with ROBOTSIM_COMMAND=./run in the environment, so
that the hints RobotSim prints name the command the way it was typed. The
tests read hints as the installed command prints them, and a test about the
``./run`` wording sets that itself.

A test also never reads the scenarios a person keeps in ``scenarios/``: one of
their files, or a mistake in one, must not change what a test sees. Each test
gets a folder of its own that does not exist yet.

On an Apple M4 with a NumPy older than 2.3.1, matrix products warn about
errors that did not happen (``robotsim/_false_alarms.py``). RobotSim hides
those warnings when it loads, but pytest sets the warning filters up afresh
for every test, so there the same filter is handed to pytest itself.
"""
import pytest

from robotsim import _false_alarms


def pytest_configure(config):
    if _false_alarms.FOUND:
        config.addinivalue_line("filterwarnings", "ignore:" + _false_alarms.MESSAGE + ":RuntimeWarning")


@pytest.fixture(autouse=True)
def _the_same_start_for_every_test(monkeypatch, tmp_path):
    monkeypatch.delenv("ROBOTSIM_COMMAND", raising=False)
    monkeypatch.setenv("ROBOTSIM_SCENARIOS", str(tmp_path / "nobodys_scenarios"))
