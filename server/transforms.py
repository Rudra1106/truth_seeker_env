# truth_seeker_env/server/transforms.py
"""
OpenEnv Transform pipeline for Truth-Seeker's Sandbox.

Transforms are applied AFTER each step() / reset() call to compute per-step
rewards and enforce environment rules before returning the observation to the
agent. They follow the coding_env pattern using CompositeTransform.

Three transforms compose the Truth-Seeker pipeline:

  1. ToolValidationTransform  — Penalizes using wrong tools for the difficulty tier
  2. RelevanceRewardTransform — Per-step reward for relevant vs. irrelevant retrieval
  3. FormatGateTransform      — On SUBMIT_ANSWER: caps terminal reward if format bad

The transforms read from observation.metadata which is populated by environment.py:
  metadata["action_type"]   — e.g. "READ_DOC", "WEB_SEARCH", "SUBMIT_ANSWER"
  metadata["task_type"]     — "easy" | "medium" | "hard"
  metadata["chunk_text"]    — The retrieved text chunk (for relevance check)
  metadata["question"]      — Current question (for relevance check)
  metadata["key_facts"]     — Ground truth key facts (for relevance check)
  metadata["is_done"]       — True on terminal step
  metadata["grader_score"]  — Raw grader output on SUBMIT_ANSWER step
  metadata["is_reset"]      — True on reset() call (no reward applied)
"""

import re
import logging

from openenv.core.env_server.base_transforms import CompositeTransform
from openenv.core.env_server.interfaces import Transform
from openenv.core.env_server.types import Observation

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Transform 1: ToolValidationTransform
# ──────────────────────────────────────────────────────────────────────────────

class ToolValidationTransform(Transform):
    """
    Penalizes the agent for using a tool not permitted in the current task tier.

    Easy:   READ_DOC only  (WEB_SEARCH → penalty)
    Medium: READ_DOC + WEB_SEARCH
    Hard:   WEB_SEARCH only (READ_DOC → penalty)

    The penalty is ONLY applied to tool-use steps (not SUBMIT_ANSWER or reset).
    """
    WRONG_TOOL_PENALTY = -0.3

    _ALLOWED_TOOLS = {
        "easy":   {"READ_DOC", "SUBMIT_ANSWER"},
        "medium": {"READ_DOC", "WEB_SEARCH", "SUBMIT_ANSWER"},
        "hard":   {"WEB_SEARCH", "SUBMIT_ANSWER"},
    }

    def __call__(self, observation: Observation) -> Observation:
        meta = getattr(observation, "metadata", {}) or {}

        # Skip on reset
        if meta.get("is_reset"):
            return observation

        action_type = meta.get("action_type", "")
        task_type   = meta.get("task_type", "")

        # Only validate tool-use actions (not SUBMIT_ANSWER)
        if action_type in ("READ_DOC", "WEB_SEARCH"):
            allowed = self._ALLOWED_TOOLS.get(task_type, set())
            if action_type not in allowed:
                logger.debug(
                    f"ToolValidationTransform: wrong tool '{action_type}' "
                    f"for task_type='{task_type}' → penalty {self.WRONG_TOOL_PENALTY}"
                )
                if observation.reward is None:
                    observation.reward = self.WRONG_TOOL_PENALTY
                else:
                    observation.reward += self.WRONG_TOOL_PENALTY
                meta["wrong_tool"] = True

        return observation


# ──────────────────────────────────────────────────────────────────────────────
# Transform 2: RelevanceRewardTransform
# ──────────────────────────────────────────────────────────────────────────────

class RelevanceRewardTransform(Transform):
    """
    Per-step reward based on retrieved chunk relevance.

    READ_DOC relevant:      +0.2
    READ_DOC irrelevant:    -0.1
    WEB_SEARCH relevant:    +0.3
    WEB_SEARCH irrelevant:  -0.15

    Relevance = chunk contains a key fact OR has ≥30% word overlap with question.
    Only applied to READ_DOC / WEB_SEARCH steps (not SUBMIT_ANSWER or wrong-tool).
    """
    RELEVANT_DOC_RETRIEVAL   =  0.2
    IRRELEVANT_DOC_RETRIEVAL = -0.1
    RELEVANT_WEB_SEARCH      =  0.3
    IRRELEVANT_WEB_SEARCH    = -0.15

    def __call__(self, observation: Observation) -> Observation:
        meta = getattr(observation, "metadata", {}) or {}

        # Skip on reset, SUBMIT_ANSWER, or already wrong-tool penalized
        if meta.get("is_reset") or meta.get("wrong_tool"):
            return observation

        action_type = meta.get("action_type", "")
        if action_type not in ("READ_DOC", "WEB_SEARCH"):
            return observation

        chunk      = meta.get("chunk_text", "")
        question   = meta.get("question", "")
        key_facts  = meta.get("key_facts", [])

        is_relevant = self._chunk_is_relevant(chunk, question, key_facts)

        if action_type == "READ_DOC":
            delta = self.RELEVANT_DOC_RETRIEVAL if is_relevant else self.IRRELEVANT_DOC_RETRIEVAL
        else:  # WEB_SEARCH
            delta = self.RELEVANT_WEB_SEARCH if is_relevant else self.IRRELEVANT_WEB_SEARCH

        logger.debug(
            f"RelevanceRewardTransform: {action_type} relevant={is_relevant} → {delta:+.2f}"
        )

        if observation.reward is None:
            observation.reward = delta
        else:
            observation.reward += delta

        return observation

    def _chunk_is_relevant(self, chunk: str, question: str, key_facts: list) -> bool:
        """
        A chunk is relevant if:
          (a) it contains at least one key fact (case-insensitive substring match), OR
          (b) it has significant word overlap with the question (≥30% fallback).

        "No " prefix guard short-circuits on "No results found" type strings.
        """
        if not chunk or chunk.startswith("No "):
            return False

        chunk_lower = chunk.lower()

        for fact in key_facts:
            if fact.lower() in chunk_lower:
                return True

        question_tokens = set(re.findall(r'\b\w+\b', question.lower()))
        chunk_tokens    = set(re.findall(r'\b\w+\b', chunk_lower))
        overlap    = len(question_tokens & chunk_tokens)
        threshold  = max(2, len(question_tokens) * 0.3)
        return overlap >= threshold


# ──────────────────────────────────────────────────────────────────────────────
# Transform 3: FormatGateTransform
# ──────────────────────────────────────────────────────────────────────────────

class FormatGateTransform(Transform):
    """
    On SUBMIT_ANSWER: applies the format gate to the grader score.

    FORMAT GATE: If the agent's answer or reasoning is empty/whitespace-only,
    the terminal reward is capped at FORMAT_CAP (0.3), regardless of grader score.

    On non-terminal steps: no-op.
    """
    FORMAT_CAP = 0.3

    def __call__(self, observation: Observation) -> Observation:
        meta = getattr(observation, "metadata", {}) or {}

        if meta.get("is_reset"):
            return observation

        action_type  = meta.get("action_type", "")
        is_done      = meta.get("is_done", False)
        grader_score = meta.get("grader_score")

        # Only act on terminal submit steps
        if action_type != "SUBMIT_ANSWER" or not is_done or grader_score is None:
            return observation

        answer    = meta.get("answer", "")
        reasoning = meta.get("reasoning", "")
        format_ok = (
            bool(answer and answer.strip()) and
            bool(reasoning and reasoning.strip())
        )

        final_reward = grader_score
        if not format_ok:
            final_reward = min(final_reward, self.FORMAT_CAP)
            logger.debug(
                f"FormatGateTransform: bad format → capped grader "
                f"{grader_score:.3f} to {self.FORMAT_CAP}"
            )
        else:
            logger.debug(
                f"FormatGateTransform: format OK → grader {grader_score:.3f} passes"
            )

        observation.reward = round(final_reward, 4)
        return observation


# ──────────────────────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────────────────────

def create_truth_seeker_transform() -> CompositeTransform:
    """
    Build the composite transform pipeline for Truth-Seeker's Sandbox.

    Order matters:
      1. ToolValidationTransform — sets wrong_tool flag first
      2. RelevanceRewardTransform — skips if wrong_tool already penalized
      3. FormatGateTransform — only runs on SUBMIT_ANSWER
    """
    return CompositeTransform([
        ToolValidationTransform(),
        RelevanceRewardTransform(),
        FormatGateTransform(),
    ])
