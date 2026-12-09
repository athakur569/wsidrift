"""Acceptance suite for the wsidrift 0.1 line (PyPI 0.1.0, PyPI 0.1.1, and main before 0.2).

Self-contained on purpose: it shares no code with the 0.2.0 and 0.3.0 suites, so each version's claims can be
checked on their own. It is skipped against any other version unless WSIDRIFT_ANY_VERSION=1.
"""

import importlib.metadata as md
import os

import pytest

TARGET = "0.1"
VERSION = md.version("wsidrift")


def pytest_report_header(config):
    return f"wsidrift {TARGET} suite, testing installed version {VERSION}"


def pytest_collection_modifyitems(config, items):
    if VERSION.startswith(TARGET) or os.environ.get("WSIDRIFT_ANY_VERSION"):
        return
    skip = pytest.mark.skip(reason=f"belongs to {TARGET}.x; installed {VERSION}")
    here = os.path.dirname(os.path.abspath(__file__))
    for item in items:
        if str(item.fspath).startswith(here):
            item.add_marker(skip)
