"""
Pytest configuration and shared fixtures for tests.

This file contains pytest configuration and fixtures that are available
to all test modules in the tests package.
"""

import pytest
import pandas as pd
import sys
import os

# Add the parent directory to sys.path to import project modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


@pytest.fixture(scope="session")
def sample_data_dir():
    """Return path to test data directory."""
    return os.path.join(os.path.dirname(__file__), "..", "data")


@pytest.fixture(scope="session") 
def project_root():
    """Return path to project root directory."""
    return os.path.join(os.path.dirname(__file__), "..")


# Configure pandas display options for cleaner test output
@pytest.fixture(scope="session", autouse=True)
def configure_pandas():
    """Configure pandas display options for tests."""
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', 50)
