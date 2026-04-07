# truth_seeker_env/__init__.py
"""
Truth-Seeker's Sandbox — Multi-turn Agentic RAG OpenEnv Environment.

A real-world environment where an AI agent must verify, synthesize, and answer
questions by querying internal documentation (READ_DOC) and/or performing web
searches (WEB_SEARCH), across three difficulty tiers: easy → medium → hard.
"""

from .client import TruthSeekerEnv
from .models import TruthSeekerAction, TruthSeekerObservation, TruthSeekerState

__all__ = [
    "TruthSeekerEnv",
    "TruthSeekerAction",
    "TruthSeekerObservation",
    "TruthSeekerState",
]
