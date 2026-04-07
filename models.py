# truth_seeker_env/models.py
"""
Data models for Truth-Seeker's Sandbox.

Uses Pydantic BaseModel extending the openenv-core Action, Observation, and State
interfaces. This enables full OpenEnv spec compliance, typed validation, and
compatibility with the openenv.core.env_server create_app() factory and
openenv.core.env_client EnvClient WebSocket protocol.

Action / Observation / State are openenv-core base classes that provide:
  - Pydantic model_dump(), model_validate()
  - metadata dict for transform pipeline
  - reward float field on Observation (set by transforms)
"""

from __future__ import annotations
from typing import List, Optional

from openenv.core.env_server.interfaces import Action, Observation, State


# ──────────────────────────────────────────────────────────────────────────────
# Action
# ──────────────────────────────────────────────────────────────────────────────

class TruthSeekerAction(Action):
    """
    Multi-turn action the agent can take each step.

    action_type options:
      "READ_DOC"      — Query the Pinecone vector DB / local fallback (Easy + Medium)
      "WEB_SEARCH"    — Query the web search proxy   (Medium + Hard)
      "SUBMIT_ANSWER" — Terminal: submit final answer and end episode
    """
    action_type: str = ""
    query: str = ""                                # Search query (READ_DOC / WEB_SEARCH)
    answer: str = ""                               # Final answer (SUBMIT_ANSWER only)
    reasoning: str = ""                            # Agent's chain-of-thought trace
    citations: List[str] = []                      # Source references for grading


# ──────────────────────────────────────────────────────────────────────────────
# Observation
# ──────────────────────────────────────────────────────────────────────────────

class TruthSeekerObservation(Observation):
    """
    What the agent sees after each action.

    retrieved_context accumulates across steps via a sliding window
    (capped at MAX_CONTEXT_CHARS=4000). Each chunk is labeled with its
    source: [READ_DOC] or [WEB_SEARCH].

    The `reward` field (inherited from Observation) is set by the transform
    pipeline after each step, and `metadata` carries internal signals used
    by transforms (action_type, task_type, chunk_text, is_done, grader_score).
    """
    task_id: str = ""
    task_type: str = ""            # "easy" | "medium" | "hard"
    question: str = ""
    available_tools: List[str] = []
    retrieved_context: str = ""    # Sliding window of retrieved chunks
    step_number: int = 0
    max_steps: int = 10
    instructions: str = ""


# ──────────────────────────────────────────────────────────────────────────────
# State
# ──────────────────────────────────────────────────────────────────────────────

class TruthSeekerState(State):
    """
    Internal environment state — hidden from agent, used by grader and reward calc.

    retrieved_chunks — full history for grading (not truncated).
    context_window  — agent-visible sliding window (truncated at MAX_CONTEXT_CHARS).
    action_details  — rich per-step records {action_type, query} for Hard grader.
    accumulated_step_reward — dense RL training signal (NOT added to terminal score).
    """
    task_id: str = ""
    task_type: str = ""
    question: str = ""
    ground_truth_answer: str = ""
    ground_truth_key_facts: List[str] = []
    ground_truth_sources: List[str] = []
    internal_docs: dict = {}                         # doc_id -> content
    web_results: dict = {}                           # proxy data dict
    step_count: int = 0
    max_steps: int = 10
    action_history: List[str] = []                   # action_type strings
    action_details: List[dict] = []                  # {action_type, query} per step
    retrieved_chunks: List[str] = []                 # full history for grading
    context_window: str = ""                         # truncated agent-visible ctx
    accumulated_step_reward: float = 0.0             # training signal only
    episode_done: bool = False

    class Config:
        # Allow arbitrary types (dicts inside lists etc.)
        arbitrary_types_allowed = True
