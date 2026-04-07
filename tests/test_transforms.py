"""
Tests for the OpenEnv Transform pipeline (transforms.py).

Covers all three transforms:
  1. ToolValidationTransform  — wrong tool penalties per tier
  2. RelevanceRewardTransform — relevant vs irrelevant chunk rewards
  3. FormatGateTransform      — format gate on SUBMIT_ANSWER
  4. CompositeTransform       — full pipeline integration

Run with: pytest tests/test_transforms.py -v
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.transforms import (
    ToolValidationTransform,
    RelevanceRewardTransform,
    FormatGateTransform,
    create_truth_seeker_transform,
)
from models import TruthSeekerObservation


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def make_obs(metadata: dict, reward=None) -> TruthSeekerObservation:
    """Create a minimal TruthSeekerObservation with given metadata."""
    obs = TruthSeekerObservation(
        task_id="test",
        task_type=metadata.get("task_type", "easy"),
        question="What is the default timeout?",
        available_tools=["READ_DOC", "SUBMIT_ANSWER"],
        retrieved_context="",
        step_number=1,
        max_steps=10,
        instructions="Use tools.",
    )
    obs.reward   = reward
    obs.metadata = metadata
    return obs


# ──────────────────────────────────────────────────────────────────────────────
# 1. ToolValidationTransform
# ──────────────────────────────────────────────────────────────────────────────

class TestToolValidationTransform:
    def setup_method(self):
        self.t = ToolValidationTransform()

    def test_correct_tool_easy_no_penalty(self):
        obs = make_obs({"action_type": "READ_DOC", "task_type": "easy"})
        result = self.t(obs)
        # Reward is still None — transform doesn't set it, just leaves it alone
        assert result.reward is None or result.reward >= 0

    def test_wrong_tool_easy_web_search(self):
        obs = make_obs({"action_type": "WEB_SEARCH", "task_type": "easy"})
        result = self.t(obs)
        assert result.reward == self.t.WRONG_TOOL_PENALTY
        assert result.metadata.get("wrong_tool") is True

    def test_wrong_tool_hard_read_doc(self):
        obs = make_obs({"action_type": "READ_DOC", "task_type": "hard"})
        result = self.t(obs)
        assert result.reward == self.t.WRONG_TOOL_PENALTY

    def test_correct_tool_hard_web_search(self):
        obs = make_obs({"action_type": "WEB_SEARCH", "task_type": "hard"})
        result = self.t(obs)
        assert result.metadata.get("wrong_tool") is not True

    def test_correct_tool_medium_both(self):
        for action in ("READ_DOC", "WEB_SEARCH"):
            obs = make_obs({"action_type": action, "task_type": "medium"})
            result = self.t(obs)
            assert result.metadata.get("wrong_tool") is not True

    def test_submit_answer_never_penalized(self):
        obs = make_obs({"action_type": "SUBMIT_ANSWER", "task_type": "easy"})
        result = self.t(obs)
        assert result.metadata.get("wrong_tool") is not True

    def test_reset_skipped(self):
        obs = make_obs({"action_type": "WEB_SEARCH", "task_type": "easy", "is_reset": True})
        result = self.t(obs)
        # No penalty on reset
        assert result.reward is None

    def test_penalty_accumulates_on_existing_reward(self):
        obs = make_obs({"action_type": "WEB_SEARCH", "task_type": "easy"}, reward=0.5)
        result = self.t(obs)
        # 0.5 + (-0.3) = 0.2
        assert abs(result.reward - 0.2) < 0.001


# ──────────────────────────────────────────────────────────────────────────────
# 2. RelevanceRewardTransform
# ──────────────────────────────────────────────────────────────────────────────

class TestRelevanceRewardTransform:
    def setup_method(self):
        self.t = RelevanceRewardTransform()

    def test_relevant_read_doc_reward(self):
        obs = make_obs({
            "action_type": "READ_DOC",
            "task_type":   "easy",
            "chunk_text":  "The default timeout is 60 seconds for all requests.",
            "question":    "What is the default timeout?",
            "key_facts":   ["60 seconds"],
        })
        result = self.t(obs)
        assert result.reward == self.t.RELEVANT_DOC_RETRIEVAL

    def test_irrelevant_read_doc_reward(self):
        obs = make_obs({
            "action_type": "READ_DOC",
            "task_type":   "easy",
            "chunk_text":  "No results found.",
            "question":    "What is the default timeout?",
            "key_facts":   ["60 seconds"],
        })
        result = self.t(obs)
        assert result.reward == self.t.IRRELEVANT_DOC_RETRIEVAL

    def test_relevant_web_search_reward(self):
        obs = make_obs({
            "action_type": "WEB_SEARCH",
            "task_type":   "hard",
            "chunk_text":  "The default timeout is 60 seconds.",
            "question":    "What is the default timeout?",
            "key_facts":   ["60 seconds"],
        })
        result = self.t(obs)
        assert result.reward == self.t.RELEVANT_WEB_SEARCH

    def test_irrelevant_web_search_reward(self):
        obs = make_obs({
            "action_type": "WEB_SEARCH",
            "task_type":   "hard",
            "chunk_text":  "No relevant web results found for this query.",
            "question":    "What is the default timeout?",
            "key_facts":   ["very specific unique phrase xyz123"],
        })
        result = self.t(obs)
        assert result.reward == self.t.IRRELEVANT_WEB_SEARCH

    def test_skips_if_wrong_tool_flagged(self):
        obs = make_obs({
            "action_type": "WEB_SEARCH",
            "task_type":   "easy",
            "chunk_text":  "60 seconds",
            "question":    "timeout?",
            "key_facts":   ["60 seconds"],
            "wrong_tool":  True,   # already penalized
        })
        result = self.t(obs)
        # Reward not modified (None stays None)
        assert result.reward is None

    def test_skips_on_reset(self):
        obs = make_obs({
            "action_type": "READ_DOC",
            "is_reset":    True,
            "chunk_text":  "60 seconds",
            "question":    "timeout?",
            "key_facts":   ["60 seconds"],
        })
        result = self.t(obs)
        assert result.reward is None

    def test_skips_on_submit_answer(self):
        obs = make_obs({
            "action_type": "SUBMIT_ANSWER",
            "task_type":   "easy",
        })
        result = self.t(obs)
        assert result.reward is None

    def test_relevance_by_word_overlap_fallback(self):
        """Even without key_facts, high word overlap with question → relevant."""
        obs = make_obs({
            "action_type": "READ_DOC",
            "task_type":   "easy",
            "chunk_text":  "default timeout request configuration setting option",
            "question":    "What is the default timeout for requests?",
            "key_facts":   [],
        })
        result = self.t(obs)
        assert result.reward == self.t.RELEVANT_DOC_RETRIEVAL


# ──────────────────────────────────────────────────────────────────────────────
# 3. FormatGateTransform
# ──────────────────────────────────────────────────────────────────────────────

class TestFormatGateTransform:
    def setup_method(self):
        self.t = FormatGateTransform()

    def test_good_format_passes_grader_score(self):
        obs = make_obs({
            "action_type":  "SUBMIT_ANSWER",
            "is_done":      True,
            "grader_score": 0.9,
            "answer":       "The timeout is 60 seconds.",
            "reasoning":    "Found this in the FastAPI docs.",
        })
        result = self.t(obs)
        assert abs(result.reward - 0.9) < 0.001

    def test_bad_format_empty_answer_capped(self):
        obs = make_obs({
            "action_type":  "SUBMIT_ANSWER",
            "is_done":      True,
            "grader_score": 0.9,
            "answer":       "",
            "reasoning":    "Some reasoning.",
        })
        result = self.t(obs)
        assert result.reward == self.t.FORMAT_CAP

    def test_bad_format_empty_reasoning_capped(self):
        obs = make_obs({
            "action_type":  "SUBMIT_ANSWER",
            "is_done":      True,
            "grader_score": 0.8,
            "answer":       "Good answer.",
            "reasoning":    "",
        })
        result = self.t(obs)
        assert result.reward == self.t.FORMAT_CAP

    def test_bad_format_whitespace_only_capped(self):
        obs = make_obs({
            "action_type":  "SUBMIT_ANSWER",
            "is_done":      True,
            "grader_score": 0.7,
            "answer":       "   ",
            "reasoning":    "   ",
        })
        result = self.t(obs)
        assert result.reward == self.t.FORMAT_CAP

    def test_low_grader_score_below_cap_passes_unchanged(self):
        """If grader_score < FORMAT_CAP and format is bad, result = grader_score."""
        obs = make_obs({
            "action_type":  "SUBMIT_ANSWER",
            "is_done":      True,
            "grader_score": 0.1,
            "answer":       "",
            "reasoning":    "",
        })
        result = self.t(obs)
        # min(0.1, 0.3) = 0.1
        assert abs(result.reward - 0.1) < 0.001

    def test_non_terminal_step_no_op(self):
        obs = make_obs({
            "action_type": "READ_DOC",
            "is_done":     False,
        })
        result = self.t(obs)
        assert result.reward is None

    def test_reset_no_op(self):
        obs = make_obs({
            "action_type": "SUBMIT_ANSWER",
            "is_done":     True,
            "is_reset":    True,
            "grader_score": 0.9,
            "answer":      "answer",
            "reasoning":   "reasoning",
        })
        result = self.t(obs)
        assert result.reward is None


# ──────────────────────────────────────────────────────────────────────────────
# 4. Full Pipeline (CompositeTransform)
# ──────────────────────────────────────────────────────────────────────────────

class TestFullPipeline:
    def setup_method(self):
        self.pipeline = create_truth_seeker_transform()

    def test_pipeline_correct_read_doc_easy(self):
        obs = make_obs({
            "action_type": "READ_DOC",
            "task_type":   "easy",
            "chunk_text":  "The default timeout is 60 seconds.",
            "question":    "What is the default timeout?",
            "key_facts":   ["60 seconds"],
            "is_done":     False,
            "is_reset":    False,
        })
        result = self.pipeline(obs)
        # ToolValidation: no penalty (correct tool)
        # RelevanceReward: +0.2 (relevant)
        assert abs(result.reward - 0.2) < 0.001

    def test_pipeline_wrong_tool_easy(self):
        obs = make_obs({
            "action_type": "WEB_SEARCH",
            "task_type":   "easy",
            "chunk_text":  "60 seconds",
            "question":    "timeout?",
            "key_facts":   ["60 seconds"],
            "is_done":     False,
            "is_reset":    False,
        })
        result = self.pipeline(obs)
        # ToolValidation: -0.3 penalty (wrong tool)
        # RelevanceReward: skipped (wrong_tool flag set)
        assert abs(result.reward - (-0.3)) < 0.001

    def test_pipeline_terminal_good_format(self):
        obs = make_obs({
            "action_type":  "SUBMIT_ANSWER",
            "task_type":    "easy",
            "is_done":      True,
            "grader_score": 0.85,
            "answer":       "The timeout is 60 seconds.",
            "reasoning":    "Found in docs.",
            "question":     "timeout?",
            "key_facts":    ["60 seconds"],
            "is_reset":     False,
        })
        result = self.pipeline(obs)
        # FormatGateTransform: good format → 0.85 passes
        assert abs(result.reward - 0.85) < 0.001

    def test_pipeline_terminal_bad_format(self):
        obs = make_obs({
            "action_type":  "SUBMIT_ANSWER",
            "task_type":    "easy",
            "is_done":      True,
            "grader_score": 0.85,
            "answer":       "",
            "reasoning":    "",
            "question":     "timeout?",
            "key_facts":    [],
            "is_reset":     False,
        })
        result = self.pipeline(obs)
        # FormatGateTransform: bad format → capped at 0.3
        assert result.reward == pytest.approx(0.3, abs=0.001)

    def test_pipeline_reset_no_reward(self):
        obs = make_obs({
            "action_type": "READ_DOC",
            "task_type":   "easy",
            "is_reset":    True,
        })
        result = self.pipeline(obs)
        assert result.reward is None

    def test_pipeline_all_rewards_in_range(self):
        """Any non-reset observation should produce a reward in a sensible range."""
        scenarios = [
            {"action_type": "READ_DOC",  "task_type": "easy",   "chunk_text": "60 seconds", "question": "timeout?", "key_facts": ["60 seconds"], "is_done": False, "is_reset": False},
            {"action_type": "WEB_SEARCH","task_type": "medium", "chunk_text": "No results.", "question": "timeout?", "key_facts": [], "is_done": False, "is_reset": False},
            {"action_type": "WEB_SEARCH","task_type": "easy",   "chunk_text": "wrong tool",  "question": "timeout?", "key_facts": [], "is_done": False, "is_reset": False},
        ]
        for meta in scenarios:
            obs = make_obs(meta)
            result = self.pipeline(obs)
            if result.reward is not None:
                assert -1.0 <= result.reward <= 1.0, f"reward out of range for {meta}"
