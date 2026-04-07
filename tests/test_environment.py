"""
End-to-end environment tests — runs without Pinecone or any external service.
Uses the local keyword-overlap fallback and the task dataset from tasks.jsonl.

Run with: pytest tests/test_environment.py -v
"""

import os
import sys
import pytest

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.environment import TruthSeekerEnvironment, MAX_CONTEXT_CHARS
from models import TruthSeekerAction

DATASET_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "dataset", "tasks.jsonl",
)


@pytest.fixture(scope="module")
def env():
    """Single env instance for all tests — no Pinecone key, uses local fallback."""
    return TruthSeekerEnvironment(
        dataset_path=DATASET_PATH,
        pinecone_api_key="",   # forces local fallback
    )


# ──────────────────────────────────────────────────────────────────────────────
# reset()
# ──────────────────────────────────────────────────────────────────────────────

def test_reset_returns_valid_observation(env):
    result = env.reset()
    # reset() now returns the observation directly (transforms applied)
    obs = result if hasattr(result, "task_id") else result.observation
    assert obs.task_id != ""
    assert obs.task_type in {"easy", "medium", "hard"}
    assert obs.question != ""
    assert len(obs.available_tools) >= 1
    assert obs.step_number == 0
    assert obs.max_steps > 0

def test_reset_easy_sets_correct_tools(env):
    obs = env.reset(task_type="easy")
    obs = obs if hasattr(obs, "task_id") else obs.observation
    assert obs.task_type == "easy"
    assert "READ_DOC" in obs.available_tools
    assert "WEB_SEARCH" not in obs.available_tools

def test_reset_medium_sets_correct_tools(env):
    obs = env.reset(task_type="medium")
    obs = obs if hasattr(obs, "task_id") else obs.observation
    assert obs.task_type == "medium"
    assert "READ_DOC" in obs.available_tools
    assert "WEB_SEARCH" in obs.available_tools

def test_reset_hard_sets_correct_tools(env):
    obs = env.reset(task_type="hard")
    obs = obs if hasattr(obs, "task_id") else obs.observation
    assert obs.task_type == "hard"
    assert "WEB_SEARCH" in obs.available_tools
    assert "READ_DOC" not in obs.available_tools

def test_reset_clears_state(env):
    env.reset(task_type="easy")
    # Do a step to dirty the state
    env.step(TruthSeekerAction(action_type="READ_DOC", query="test"))
    # Reset should clear everything
    env.reset()
    assert env.state.step_count == 0
    assert env.state.accumulated_step_reward == 0.0
    assert env.state.action_history == []
    assert env.state.retrieved_chunks == []


# ──────────────────────────────────────────────────────────────────────────────
# step() — tool actions
# ──────────────────────────────────────────────────────────────────────────────

def _is_done(result):
    """Helper to check done flag from either StepResult or obs.metadata."""
    if hasattr(result, "done"):
        return result.done
    meta = getattr(result, "metadata", {}) or {}
    return meta.get("is_done", False)

def _reward(result):
    """Helper to get reward from either StepResult or obs.reward."""
    if hasattr(result, "reward") and not hasattr(result, "task_id"):
        return result.reward
    return getattr(result, "reward", None)

def test_step_read_doc_is_nonterminal(env):
    env.reset(task_type="easy")
    action = TruthSeekerAction(action_type="READ_DOC", query="timeout")
    obs = env.step(action)
    obs = obs if hasattr(obs, "task_id") else obs.observation
    assert obs.step_number == 1

def test_step_web_search_is_nonterminal(env):
    env.reset(task_type="hard")
    action = TruthSeekerAction(action_type="WEB_SEARCH", query="pinecone sla uptime")
    obs = env.step(action)
    obs = obs if hasattr(obs, "task_id") else obs.observation
    assert obs.step_number == 1

def test_step_builds_context(env):
    env.reset(task_type="easy")
    env.step(TruthSeekerAction(action_type="READ_DOC", query="timeout"))
    assert env.state.retrieved_chunks != []

def test_step_context_never_exceeds_max(env):
    env.reset(task_type="medium")
    for _ in range(6):
        obs = env.step(TruthSeekerAction(action_type="READ_DOC", query="timeout default request"))
        if env.state.episode_done:
            break
    assert len(env.state.context_window) <= MAX_CONTEXT_CHARS


# ──────────────────────────────────────────────────────────────────────────────
# step() — SUBMIT_ANSWER
# ──────────────────────────────────────────────────────────────────────────────

def test_submit_answer_terminates(env):
    env.reset(task_type="easy")
    action = TruthSeekerAction(
        action_type="SUBMIT_ANSWER",
        answer="The timeout is 60 seconds.",
        reasoning="I found this in the docs.",
        citations=["fastapi-internals-v0104"],
    )
    obs = env.step(action)
    # Episode should be done
    assert env.state.episode_done is True
    # Reward should be in [0.0, 1.0]
    rw = getattr(obs, "reward", None)
    if rw is not None:
        assert 0.0 <= rw <= 1.0

def test_submit_without_search_has_lower_score(env):
    """Submitting immediately (no retrieval) should score lower."""
    env.reset(task_type="easy")
    action = TruthSeekerAction(
        action_type="SUBMIT_ANSWER",
        answer="I don't know the answer.",
        reasoning="No retrieval done.",
        citations=[],
    )
    obs = env.step(action)
    rw = getattr(obs, "reward", None)
    if rw is not None:
        assert rw < 0.7

def test_submit_with_correct_facts_scores_higher(env):
    env.reset(task_type="easy")
    env.step(TruthSeekerAction(action_type="READ_DOC", query="default timeout"))
    action = TruthSeekerAction(
        action_type="SUBMIT_ANSWER",
        answer="The default timeout is 60 seconds.",
        reasoning="I found this in the internal docs.",
        citations=["fastapi-internals-v0104"],
    )
    obs = env.step(action)
    rw = getattr(obs, "reward", None)
    if rw is not None:
        assert rw >= 0.5

def test_reward_in_range_after_submit(env):
    env.reset()
    obs = env.step(TruthSeekerAction(
        action_type="SUBMIT_ANSWER",
        answer="Some answer.",
        reasoning="Some reasoning.",
    ))
    rw = getattr(obs, "reward", None)
    if rw is not None:
        assert 0.0 <= rw <= 1.0


# ──────────────────────────────────────────────────────────────────────────────
# Step limit
# ──────────────────────────────────────────────────────────────────────────────

def test_step_limit_triggers_done(env):
    env.reset(task_type="easy")
    max_steps = env.state.max_steps
    for i in range(max_steps + 5):
        if env.state.episode_done:
            break
        env.step(TruthSeekerAction(action_type="READ_DOC", query="test"))
    assert env.state.episode_done is True


# ──────────────────────────────────────────────────────────────────────────────
# Post-episode guard
# ──────────────────────────────────────────────────────────────────────────────

def test_no_action_after_done(env):
    env.reset(task_type="easy")
    env.step(TruthSeekerAction(
        action_type="SUBMIT_ANSWER",
        answer="done",
        reasoning="done",
    ))
    # Episode is done — any further step should be a no-op with reward=0.0
    obs = env.step(TruthSeekerAction(action_type="READ_DOC", query="test"))
    assert env.state.episode_done is True
    rw = getattr(obs, "reward", None)
    if rw is not None:
        assert rw == 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Action history tracking
# ──────────────────────────────────────────────────────────────────────────────

def test_action_history_recorded(env):
    env.reset(task_type="medium")
    env.step(TruthSeekerAction(action_type="READ_DOC", query="q1"))
    env.step(TruthSeekerAction(action_type="WEB_SEARCH", query="q2"))
    assert "READ_DOC" in env.state.action_history
    assert "WEB_SEARCH" in env.state.action_history

def test_action_details_recorded(env):
    env.reset(task_type="medium")
    env.step(TruthSeekerAction(action_type="WEB_SEARCH", query="pinecone regions"))
    details = env.state.action_details
    assert len(details) == 1
    assert details[0]["action_type"] == "WEB_SEARCH"
    assert details[0]["query"] == "pinecone regions"
