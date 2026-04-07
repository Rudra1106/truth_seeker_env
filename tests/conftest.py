# tests/conftest.py
"""
pytest configuration for Truth-Seeker's Sandbox tests.

Adds the project root to sys.path so that 'models', 'server', 'client'
can be imported directly from tests without installing the package.
"""

import os
import sys

# Insert project root at the front of the path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
