"""RobotSim: a small, hackable 6-axis robot arm simulator built on PyBullet.

The simulator itself (``RobotEnv``), the scenario SDK (``robotsim.sdk``) and
the catalog load on first use, so ``import robotsim`` is cheap and tools
that only read the catalog never start a physics engine.
"""
from importlib import import_module
from typing import Any

__version__ = "0.6.0"


def command(rest: str = "") -> str:
    """A command to show in a hint, the way this program was started: ``robotsim check x`` or ``./run check x``.

    ``./run`` sets ``ROBOTSIM_COMMAND``, so somebody who typed ``./run new`` is
    not told to type ``robotsim check``, which only works with the Python
    environment activated.
    """
    import os
    base = (os.environ.get("ROBOTSIM_COMMAND") or "robotsim").strip() or "robotsim"
    return f"{base} {rest}".strip()


# name -> module it lives in
_EXPORTS = {
    "EnvConfig": "env",
    "RobotEnv": "env",
    "IKResult": "kinematics",
    "KinematicChain": "kinematics",
    "RobotSpec": "robots",
    "register_robot": "robots",
    "Scenario": "scenarios",
    "list_scenarios": "scenarios",
    "register_scenario": "scenarios",
    "RobotDesign": "design",
    "Material": "materials",
    "register_material": "materials",
    "ThingType": "catalog",
    "register_type": "catalog",
}
_MODULES = ("sdk", "build", "catalog", "spec", "goals", "materials", "heads", "design", "autopilot")

__all__ = ["__version__"] + sorted(_EXPORTS) + list(_MODULES)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    elif name in _MODULES:
        value = import_module(f".{name}", __name__)
    else:
        raise AttributeError(f"module 'robotsim' has no attribute '{name}'")
    globals()[name] = value
    return value


def __dir__():
    return sorted(__all__)
