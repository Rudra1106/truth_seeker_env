# truth_seeker_env/server/environment.py
"""
Core TruthSeekerEnvironment — extends openenv.core.env_server.interfaces.Environment.

Multi-turn episode flow:
  1. reset()             → load task, init state, return initial observation
  2. step(READ_DOC)      → query Pinecone RAG, accumulate context, transform reward
  3. step(WEB_SEARCH)    → query web proxy, accumulate context, transform reward
  4. step(SUBMIT_ANSWER) → grade answer, apply format gate via transform, done=True

Context accumulation:
  - Agent sees a SLIDING WINDOW capped at MAX_CONTEXT_CHARS (FIFO truncation)
  - Full retrieved_chunks list preserved in State for grader evaluation

Transform vs Grader/Reward separation:
  - GraderRouter.grade() produces the 0.0–1.0 submission-facing score
  - Transforms (transforms.py) apply per-step and terminal rewards via OpenEnv pipeline
  - Grader.py and reward.py retained for backwards-compatibility; grader score is
    injected into observation.metadata["grader_score"] for FormatGateTransform
"""

import logging
from typing import Optional

from openenv.core.env_server.interfaces import Environment

from truth_seeker_env.models import TruthSeekerAction, TruthSeekerObservation, TruthSeekerState
from .task_manager import TaskManager
from .rag_retriever import PineconeRAGRetriever
from .web_search import WebSearchProxy
from .grader import GraderRouter
from .transforms import create_truth_seeker_transform

logger = logging.getLogger(__name__)

MAX_CONTEXT_CHARS = 4000
CONTEXT_SEPARATOR = "\n\n--- [Retrieved Chunk] ---\n\n"

_TOOL_INSTRUCTIONS = {
    "easy": (
        "Use READ_DOC to search the internal documentation. "
        "The answer exists in the docs. When ready, call SUBMIT_ANSWER."
    ),
    "medium": (
        "Use READ_DOC to search the internal documentation and WEB_SEARCH "
        "to fill any gaps. Combine both sources and call SUBMIT_ANSWER when ready."
    ),
    "hard": (
        "Documentation has nothing relevant. Use WEB_SEARCH iteratively to "
        "discover the answer from the web. Call SUBMIT_ANSWER when ready."
    ),
}

_AVAILABLE_TOOLS = {
    "easy":   ["READ_DOC", "SUBMIT_ANSWER"],
    "medium": ["READ_DOC", "WEB_SEARCH", "SUBMIT_ANSWER"],
    "hard":   ["WEB_SEARCH", "SUBMIT_ANSWER"],
}


class TruthSeekerEnvironment(Environment):
    """
    Truth-Seeker's Sandbox environment.

    Extends openenv.core.env_server.interfaces.Environment so that
    create_app() can instantiate it correctly.

    Args:
        dataset_path:      Path to tasks.jsonl
        pinecone_api_key:  Pinecone API key (empty → local keyword fallback)
        pinecone_index:    Pinecone index name
        embedding_model:   Sentence-transformer model name
        serper_api_key:    Serper.dev Google Search API key (empty → fallback)
    """

    def __init__(
        self,
        dataset_path: str = "dataset/tasks.jsonl",
        pinecone_api_key: str = "",
        pinecone_index: str = "truth-seeker",
        embedding_model: str = "all-MiniLM-L6-v2",
        serper_api_key: str = "",
    ):
        import os

        # Allow env-var overrides (used inside Docker / HF Spaces)
        self._dataset_path    = os.environ.get("DATASET_PATH",    dataset_path)
        self._pinecone_key    = os.environ.get("PINECONE_API_KEY", pinecone_api_key)
        self._pinecone_index  = os.environ.get("PINECONE_INDEX",   pinecone_index)
        self._embedding_model = os.environ.get("EMBEDDING_MODEL",  embedding_model)
        self._serper_key      = os.environ.get("SERPER_API_KEY",   serper_api_key)

        self.task_manager   = TaskManager(self._dataset_path)
        self.rag_retriever  = PineconeRAGRetriever(
            api_key        = self._pinecone_key,
            index_name     = self._pinecone_index,
            embedding_model= self._embedding_model,
        )
        self.web_search     = WebSearchProxy(serper_api_key=self._serper_key)
        self.grader         = GraderRouter(self.web_search)

        # OpenEnv transform pipeline (provides per-step rewards)
        self.transform      = create_truth_seeker_transform()

        # Internal state — replaced on every reset()
        self._state         = TruthSeekerState()

    # ──────────────────────────────────────────────────────────────────
    # OpenEnv Environment interface
    # ──────────────────────────────────────────────────────────────────

    def reset(self, task_type: Optional[str] = None) -> TruthSeekerObservation:
        """
        Load a new task, initialise state, return initial observation.

        Accepted by create_app() as the reset handler.
        """
        if task_type is not None:
            self.task_manager.set_task_type_filter(task_type)

        task = self.task_manager.get_next_task()

        self._state = TruthSeekerState(
            task_id                 = task["task_id"],
            task_type               = task["task_type"],
            question                = task["question"],
            ground_truth_answer     = task["ground_truth"]["answer"],
            ground_truth_key_facts  = task["ground_truth"].get("key_facts", []),
            ground_truth_sources    = task["ground_truth"].get("sources", []),
            internal_docs           = task.get("internal_docs", {}),
            web_results             = task.get("web_results", {}),
            max_steps               = task.get("max_steps", 10),
            step_count              = 0,
            action_history          = [],
            action_details          = [],
            retrieved_chunks        = [],
            context_window          = "",
            accumulated_step_reward = 0.0,
            episode_done            = False,
        )

        self.rag_retriever.load_episode_docs(task.get("internal_docs", {}))
        self.web_search.load_episode_data(task.get("web_results", {}))

        logger.info(
            f"Episode reset: task_id={task['task_id']} "
            f"type={task['task_type']} max_steps={self._state.max_steps}"
        )

        # Build observation with is_reset flag so transforms skip reward
        obs = self._build_observation()
        obs.metadata = {"is_reset": True}
        return self._apply_transform(obs)

    def step(self, action: TruthSeekerAction) -> TruthSeekerObservation:
        """
        Execute one action, return observation with reward and done in metadata.

        The create_app() factory wraps this to return the proper HTTP response.
        """
        # Safeguard: reject actions after episode end
        if self._state.episode_done:
            logger.warning("step() called after episode is done — ignoring.")
            obs = self._build_observation()
            obs.reward   = 0.0
            obs.metadata = {
                "is_done":     True,
                "action_type": action.action_type,
                "task_type":   self._state.task_type,
            }
            return obs

        self._state.step_count += 1
        self._state.action_history.append(action.action_type)

        # ── Terminal: SUBMIT_ANSWER ────────────────────────────────────
        if action.action_type == "SUBMIT_ANSWER":
            grader_score = self.grader.grade(action, self._state)
            self._state.episode_done = True

            logger.info(
                f"SUBMIT_ANSWER: task={self._state.task_id} "
                f"grader={grader_score:.3f} steps={self._state.step_count}"
            )

            obs = self._build_terminal_observation()
            obs.metadata = {
                "action_type":  "SUBMIT_ANSWER",
                "task_type":    self._state.task_type,
                "is_done":      True,
                "grader_score": grader_score,
                "answer":       action.answer,
                "reasoning":    action.reasoning,
                "question":     self._state.question,
                "key_facts":    self._state.ground_truth_key_facts,
            }
            return self._apply_transform(obs)

        # ── Tool actions ───────────────────────────────────────────────
        elif action.action_type == "READ_DOC":
            new_chunk = self.rag_retriever.search(action.query)
            self._accumulate_context(new_chunk, source="READ_DOC")

        elif action.action_type == "WEB_SEARCH":
            new_chunk = self.web_search.search(action.query)
            self._accumulate_context(new_chunk, source="WEB_SEARCH")

        else:
            logger.warning(f"Unknown action_type: '{action.action_type}'")
            new_chunk = ""

        # Record rich action details for Hard grader query quality scoring
        self._state.action_details.append({
            "action_type": action.action_type,
            "query":       action.query,
        })

        # ── Step limit check ───────────────────────────────────────────
        at_limit = self._state.step_count >= self._state.max_steps
        if at_limit:
            self._state.episode_done = True
            logger.info(
                f"Step limit reached: task={self._state.task_id} "
                f"steps={self._state.step_count}"
            )

        obs = self._build_observation()
        obs.metadata = {
            "action_type": action.action_type,
            "task_type":   self._state.task_type,
            "chunk_text":  new_chunk,
            "question":    self._state.question,
            "key_facts":   self._state.ground_truth_key_facts,
            "is_done":     at_limit,
            "is_reset":    False,
        }
        obs = self._apply_transform(obs)

        # Accumulate step reward for logging (training signal only)
        if obs.reward is not None:
            self._state.accumulated_step_reward += obs.reward

        # Add timeout penalty on top if limit just triggered
        if at_limit:
            timeout_penalty = -0.3
            obs.reward = (obs.reward or 0.0) + timeout_penalty
            self._state.accumulated_step_reward += timeout_penalty

        return obs

    @property
    def state(self) -> TruthSeekerState:
        return self._state

    def set_state(self, state: TruthSeekerState) -> TruthSeekerState:
        self._state = state
        return self._state

    def close(self):
        pass

    # ──────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────

    def _accumulate_context(self, new_chunk: str, source: str):
        """
        Append labeled chunk to full history and rebuild the agent-visible
        sliding window (FIFO, capped at MAX_CONTEXT_CHARS).
        """
        labeled = f"[{source}] {new_chunk}"
        self._state.retrieved_chunks.append(labeled)

        window_parts = []
        total = 0
        for chunk in reversed(self._state.retrieved_chunks):
            if total + len(chunk) > MAX_CONTEXT_CHARS:
                break
            window_parts.insert(0, chunk)
            total += len(chunk)

        self._state.context_window = CONTEXT_SEPARATOR.join(window_parts)

    def _build_observation(self) -> TruthSeekerObservation:
        return TruthSeekerObservation(
            task_id          = self._state.task_id,
            task_type        = self._state.task_type,
            question         = self._state.question,
            available_tools  = _AVAILABLE_TOOLS.get(self._state.task_type, []),
            retrieved_context= self._state.context_window,
            step_number      = self._state.step_count,
            max_steps        = self._state.max_steps,
            instructions     = _TOOL_INSTRUCTIONS.get(
                self._state.task_type,
                "Use available tools and SUBMIT_ANSWER when ready."
            ),
        )

    def _build_terminal_observation(self) -> TruthSeekerObservation:
        obs = self._build_observation()
        obs.available_tools = []
        obs.instructions    = "Episode complete."
        return obs

    def _apply_transform(self, obs: TruthSeekerObservation) -> TruthSeekerObservation:
        """Run the composite transform pipeline."""
        return self.transform(obs)
