"""Warnings NumPy gives on some Apple chips for arithmetic that is fine.

On an Apple chip with SME (the M4 is one), NumPy older than 2.3.1 reports
"divide by zero", "overflow" and "invalid value" after a matrix product of
ordinary numbers. Apple's Accelerate library switches the processor into a
mode that leaves every floating-point flag raised, and those versions of NumPy
read the raised flags as errors. NumPy 2.3.1 fixed it ("Fix for Accelerate
runtime warnings on M4 hardware" in its release notes), but Python 3.9 and
3.10 cannot install a NumPy that new, and Python 3.9 is the Python a Mac comes
with. There, every RobotSim command printed a page of warnings and a test run
ended with hundreds of them.

This module finds out, once, whether NumPy on this machine reports an error
for a matrix product that has none. Only where it does, those warnings are
hidden, and only the ones about matrix products: on such a machine they come
with every large product, right or wrong, so they say nothing. On every other
machine nothing is changed, and a product that really overflows still warns.
"""
import warnings

import numpy as np

# What NumPy calls the four floating-point errors, as the start of a warning about ``a @ b``.
MESSAGE = r"(divide by zero|overflow|underflow|invalid value) encountered in matmul"


def reports_errors_that_are_not_there(product=np.matmul) -> bool:
    """Whether a matrix product of ones is reported as a floating-point error on this machine.

    The products have the shapes RobotSim itself multiplies (many points by a
    rotation, many points by one direction, and a square one), from a few rows
    to a few thousand, because Accelerate only takes the route that raises the
    flags when a product is large enough.
    """
    points, turn, way = np.ones((4096, 3)), np.eye(3), np.ones(3)
    square = np.ones((96, 96))
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        with np.errstate(divide="warn", over="warn", under="ignore", invalid="warn"):
            for rows in (16, 256, 4096):
                product(points[:rows], turn)
                product(points[:rows], way)
            product(square, square)
    return any(issubclass(w.category, RuntimeWarning) and "matmul" in str(w.message) for w in heard)


def quieten() -> None:
    """Hide the warnings about matrix products, and no other warning."""
    warnings.filterwarnings("ignore", message=MESSAGE, category=RuntimeWarning)


#: True on a machine where NumPy reports errors for matrix products that have none.
FOUND = reports_errors_that_are_not_there()
if FOUND:
    quieten()
