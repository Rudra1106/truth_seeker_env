# truth_seeker_env/server/reward.py
"""
Legacy per-step reward calculator for Truth-Seeker's Sandbox.

NOTE: In the OpenEnv-compliant architecture, reward computation is handled by
the transform pipeline (transforms.py). This module is preserved for:
  1. Backward compatibility with existing tests
  2. Reference implementation for the reward design
  3. normalize() utility used in analysis / logging

The canonical reward flow:
  step() sets observation.metadata → _apply_transform() runs pipeline →
    ToolValidationTransform → RelevanceRewardTransform → FormatGateTransform

Design principles (documented for graders / evaluators):
  1. FORMAT IS A GATE — bad format caps the grader score at 0.3 (FormatGateTransform)
  2. STEP REWARDS ARE TRAINING-SIGNAL ONLY — they guide RL training but are NOT
     added to the submission score (grader score is the submission-facing metric)
  3. TERMINAL REWARD = GRADER SCORE with format gate applied
  4. Hallucination detection is DISABLED for Phase 1

Grading formulas (owned by grader.py):
  Easy   = 0.6 * fact_match + 0.4 * source_match
  Medium = 0.5 * fact_match + 0.2 * source_match + 0.3 * tool_diversity
  Hard   = 0.4 * fact_match + 0.3 * avg_query_quality + 0.3 * citation_density
"""

import re
import logging

logger = logging.getLogger(__name__)


class RewardCalculator:

    # ── Per-step tool-use rewards ──────────────────────────────────────────
    RELEVANT_DOC_RETRIEVAL   =  0.2
    IRRELEVANT_DOC_RETRIEVAL = -0.1
    RELEVANT_WEB_SEARCH      =  0.3
    IRRELEVANT_WEB_SEARCH    = -0.15
    WRONG_TOOL_PENALTY       = -0.3
    UNKNOWN_ACTION_PENALTY   = -0.1

    # ── Timeout penalty ────────────────────────────────────────────────────
    TIMEOUT_PENALTY          = -0.3

    # ── Hallucination: DISABLED for Phase 1 ───────────────────────────────
    HALLUCINATION_PENALTY    =  0.0

    # ── Format gate ────────────────────────────────────────────────────────
    FORMAT_CAP_ON_FAILURE    =  0.3

    # ── Per-step normalization bounds ──────────────────────────────────────
    MAX_POSSIBLE_REWARD =  1.9
    MIN_POSSIBLE_REWARD = -1.8

    # ── Allowed tools per tier ─────────────────────────────────────────────
    _ALLOWED_TOOLS = {
        "easy":   {"READ_DOC", "SUBMIT_ANSWER"},
        "medium": {"READ_DOC", "WEB_SEARCH", "SUBMIT_ANSWER"},
        "hard":   {"WEB_SEARCH", "SUBMIT_ANSWER"},
    }

    # ----------------------------------------------------------------------
    # Per-step reward (legacy — use transforms.py in production)
    # ----------------------------------------------------------------------

    def tool_use_reward(self, action, state, retrieved_chunk: str) -> float:
        """
        Raw per-step reward for READ_DOC or WEB_SEARCH.
        Preserved for unit tests and reference. Production code uses transforms.
        """
        allowed = self._ALLOWED_TOOLS.get(state.task_type, set())

        if action.action_type not in allowed:
            logger.debug(
                f"Wrong tool '{action.action_type}' for task_type='{state.task_type}'"
            )
            return self.WRONG_TOOL_PENALTY

        is_relevant = self._chunk_is_relevant(
            retrieved_chunk, state.question, state.ground_truth_key_facts
        )

        if action.action_type == "READ_DOC":
            return self.RELEVANT_DOC_RETRIEVAL if is_relevant else self.IRRELEVANT_DOC_RETRIEVAL
        elif action.action_type == "WEB_SEARCH":
            return self.RELEVANT_WEB_SEARCH if is_relevant else self.IRRELEVANT_WEB_SEARCH

        return 0.0

    # ----------------------------------------------------------------------
    # Terminal reward (legacy — now handled by FormatGateTransform)
    # ----------------------------------------------------------------------

    def compute_terminal_reward(self, grader_score: float, action) -> float:
        """
        Apply the format gate to the grader score and return the final episode reward.
        Preserved for unit tests. Production code uses FormatGateTransform.
        """
        reward = grader_score
        if not self._check_format(action):
            reward = min(reward, self.FORMAT_CAP_ON_FAILURE)
            logger.debug(
                f"Format gate applied: grader={grader_score:.3f} capped to {self.FORMAT_CAP_ON_FAILURE}"
            )
        logger.debug(f"Terminal reward: grader_score={grader_score:.3f} → final={reward:.3f}")
        return round(reward, 4)

    def timeout_penalty(self) -> float:
        """Raw penalty added when max_steps exceeded."""
        return self.TIMEOUT_PENALTY

    # ----------------------------------------------------------------------
    # Normalization
    # ----------------------------------------------------------------------

    def normalize(self, raw_reward: float) -> float:
        """Normalize a raw per-step reward to [0.0, 1.0]."""
        span = self.MAX_POSSIBLE_REWARD - self.MIN_POSSIBLE_REWARD
        if span == 0:
            return 0.5
        return max(0.0, min(1.0, (raw_reward - self.MIN_POSSIBLE_REWARD) / span))

    # ----------------------------------------------------------------------
    # Private helpers
    # ----------------------------------------------------------------------

    def _chunk_is_relevant(self, chunk: str, question: str, key_facts: list) -> bool:
        if not chunk or chunk.startswith("No "):
            return False
        chunk_lower = chunk.lower()
        for fact in key_facts:
            if fact.lower() in chunk_lower:
                return True
        question_tokens = set(re.findall(r'\b\w+\b', question.lower()))
        chunk_tokens    = set(re.findall(r'\b\w+\b', chunk_lower))
        overlap   = len(question_tokens & chunk_tokens)
        threshold = max(2, len(question_tokens) * 0.3)
        return overlap >= threshold

    def _has_hallucination(self, answer: str, state) -> bool:
        """DISABLED for Phase 1. Always returns False."""
        return False

    def _check_format(self, action) -> bool:
        """Format check: both answer and reasoning must be non-empty strings."""
        return (
            bool(action.answer and action.answer.strip()) and
            bool(action.reasoning and action.reasoning.strip())
        )
