"""Skip tests that need the FORBILD file when it has not been fetched; every other error still fails."""
from __future__ import annotations

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    try:
        return (yield)
    except FileNotFoundError as error:
        _skip_if_forbild_is_missing(error)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except FileNotFoundError as error:
        _skip_if_forbild_is_missing(error)


def _skip_if_forbild_is_missing(error: FileNotFoundError) -> None:
    if "fetch_forbild.py" in str(error):
        pytest.skip(str(error))
    raise error
