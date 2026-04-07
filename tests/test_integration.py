"""
Integration tests for Truth-Seeker's Sandbox.

Tests full episode flows across all 3 task types without any external services.
Uses local keyword-overlap RAG fallback and pre-seeded web results from tasks.jsonl.

Run with: pytest tests/test_integration.py -v
"""

import os
import sys
import yaml
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.environment import TruthSeekerEnvironment
from models import TruthSeekerAction

REPO_ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(REPO_ROOT, "dataset", "tasks.jsonl")
OPENENV_YAML = os.path.join(REPO_ROOT, "openenv.yaml")


@pytest.fixture(scope="module")
def env():
    """Shared environment with no external API keys (full local fallback)."""
    return TruthSeekerEnvironment(
        dataset_path    = DATASET_PATH,
        pinecone_api_key= "",
        serper_api_key  = "",
    )


# ──────────────────────────────────────────────────────────────────────────────
# Helper
# ──────────────────────────────────────────────────────────────────────────────

def _obs(result):
    """Extract observation from either raw obs or StepResult."""
    return result if hasattr(result, "task_id") else result.observation


def run_full_episode(env, task_type: str, max_steps: int = 8) -> dict:
    """
    Run a complete episode using a simple greedy strategy:
      - Step 1: READ_DOC or WEB_SEARCH depending on tier
      - Step 2: (medium only) also WEB_SEARCH
      - Final: SUBMIT_ANSWER with collected context
    Returns: dict with task_type, reward, steps, obs_list
    """
    obs_list = []
    rewards  = []

    raw = env.reset(task_type=task_type)
    obs = _obs(raw)
    obs_list.append(obs)

    # Pick tool based on tier
    tool_map = {
        "easy":   "READ_DOC",
        "medium": "READ_DOC",
        "hard":   "WEB_SEARCH",
    }

    step = 0
    while step < max_steps and not env.state.episode_done:
        step += 1

        # For medium: alternate READ_DOC / WEB_SEARCH
        if obs.task_type == "medium" and step == 2:
            tool = "WEB_SEARCH"
        else:
            tool = tool_map.get(obs.task_type, "WEB_SEARCH")

        # On last allowed step, submit answer
        if step >= max_steps - 1 or step >= obs.max_steps - 1:
            action = TruthSeekerAction(
                action_type = "SUBMIT_ANSWER",
                answer      = f"Based on retrieved context: {env.state.context_window[:200]}",
                reasoning   = "I retrieved relevant context and compiled this answer.",
                citations   = list(env.state.internal_docs.keys())[:2] or ["web-result"],
            )
        else:
            action = TruthSeekerAction(
                action_type = tool,
                query       = obs.question[:80],
            )

        raw = env.step(action)
        obs = _obs(raw)
        rw  = getattr(raw, "reward", None) or getattr(obs, "reward", None) or 0.0
        rewards.append(rw)
        obs_list.append(obs)

        if env.state.episode_done:
            break

    return {
        "task_type": task_type,
        "reward":    rewards[-1] if rewards else 0.0,
        "steps":     step,
        "rewards":   rewards,
        "obs_list":  obs_list,
    }


# ──────────────────────────────────────────────────────────────────────────────
# openenv.yaml validation
# ──────────────────────────────────────────────────────────────────────────────

def test_openenv_yaml_exists():
    assert os.path.exists(OPENENV_YAML), f"openenv.yaml not found at {OPENENV_YAML}"

def test_openenv_yaml_valid_yaml():
    with open(OPENENV_YAML, "r") as f:
        content = yaml.safe_load(f)
    assert isinstance(content, dict), "openenv.yaml must be a valid YAML mapping"

def test_openenv_yaml_required_fields():
    with open(OPENENV_YAML, "r") as f:
        content = yaml.safe_load(f)
    required = ["env_name", "version", "description", "action", "observation", "tasks"]
    for field in required:
        assert field in content, f"openenv.yaml missing required field: '{field}'"

def test_openenv_yaml_has_three_tasks():
    with open(OPENENV_YAML, "r") as f:
        content = yaml.safe_load(f)
    tasks = content.get("tasks", [])
    assert len(tasks) >= 3, f"openenv.yaml must have at least 3 tasks, found {len(tasks)}"

def test_openenv_yaml_task_names():
    with open(OPENENV_YAML, "r") as f:
        content = yaml.safe_load(f)
    task_names = {t["name"] for t in content["tasks"]}
    assert "easy"   in task_names
    assert "medium" in task_names
    assert "hard"   in task_names

def test_openenv_yaml_score_ranges():
    with open(OPENENV_YAML, "r") as f:
        content = yaml.safe_load(f)
    for task in content["tasks"]:
        sr = task.get("score_range", [])
        assert sr == [0.0, 1.0], f"Task '{task['name']}' score_range must be [0.0, 1.0]"


# ──────────────────────────────────────────────────────────────────────────────
# Dataset validation
# ──────────────────────────────────────────────────────────────────────────────

def test_dataset_exists():
    assert os.path.exists(DATASET_PATH), f"tasks.jsonl not found at {DATASET_PATH}"

def test_dataset_has_all_tiers():
    from server.task_manager import TaskManager
    tm = TaskManager(DATASET_PATH)
    for tier in ("easy", "medium", "hard"):
        count = tm.task_count(tier)
        assert count >= 1, f"Dataset must have at least 1 '{tier}' task, found {count}"

def test_dataset_minimum_three_tasks():
    from server.task_manager import TaskManager
    tm = TaskManager(DATASET_PATH)
    assert tm.task_count() >= 3, "Dataset must have at least 3 total tasks"


# ──────────────────────────────────────────────────────────────────────────────
# Full episode flow — easy
# ──────────────────────────────────────────────────────────────────────────────

def test_easy_episode_completes(env):
    result = run_full_episode(env, "easy")
    assert env.state.episode_done is True, "Easy episode should complete"

def test_easy_episode_reward_in_range(env):
    result = run_full_episode(env, "easy")
    assert 0.0 <= result["reward"] <= 1.0, (
        f"Easy reward {result['reward']} out of [0.0, 1.0]"
    )

def test_easy_episode_uses_read_doc(env):
    run_full_episode(env, "easy")
    assert "READ_DOC" in env.state.action_history, "Easy task should use READ_DOC"

def test_easy_episode_context_non_empty(env):
    """After at least one READ_DOC, context window should be populated."""
    run_full_episode(env, "easy")
    assert len(env.state.retrieved_chunks) >= 1


# ──────────────────────────────────────────────────────────────────────────────
# Full episode flow — medium
# ──────────────────────────────────────────────────────────────────────────────

def test_medium_episode_completes(env):
    result = run_full_episode(env, "medium")
    assert env.state.episode_done is True, "Medium episode should complete"

def test_medium_episode_reward_in_range(env):
    result = run_full_episode(env, "medium")
    assert 0.0 <= result["reward"] <= 1.0, (
        f"Medium reward {result['reward']} out of [0.0, 1.0]"
    )

def test_medium_episode_uses_both_tools(env):
    run_full_episode(env, "medium")
    history = env.state.action_history
    assert "READ_DOC" in history,  "Medium task should use READ_DOC"
    assert "WEB_SEARCH" in history, "Medium task should use WEB_SEARCH"


# ──────────────────────────────────────────────────────────────────────────────
# Full episode flow — hard
# ──────────────────────────────────────────────────────────────────────────────

def test_hard_episode_completes(env):
    result = run_full_episode(env, "hard")
    assert env.state.episode_done is True, "Hard episode should complete"

def test_hard_episode_reward_in_range(env):
    result = run_full_episode(env, "hard")
    assert 0.0 <= result["reward"] <= 1.0, (
        f"Hard reward {result['reward']} out of [0.0, 1.0]"
    )

def test_hard_episode_uses_web_search(env):
    run_full_episode(env, "hard")
    assert "WEB_SEARCH" in env.state.action_history, "Hard task should use WEB_SEARCH"

def test_hard_episode_no_read_doc(env):
    """Hard task: READ_DOC should not appear (wrong tool for tier)."""
    run_full_episode(env, "hard")
    # Our integration runner uses WEB_SEARCH for hard; READ_DOC action_history
    # check only if we explicitly test wrong-tool scenario
    # (this test verifies we did NOT accidentally call READ_DOC)
    assert "READ_DOC" not in env.state.action_history, (
        "Hard task should not use READ_DOC "
        "(no internal docs available for hard tasks)"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Grader outputs always in [0.0, 1.0]
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("task_type", ["easy", "medium", "hard"])
def test_grader_score_in_range(env, task_type):
    """Grader must always produce a score in [0.0, 1.0] for any task type."""
    from server.grader import GraderRouter
    from server.web_search import WebSearchProxy

    ws = WebSearchProxy()
    router = GraderRouter(ws)

    env.reset(task_type=task_type)
    ws.load_episode_data(env.state.web_results)

    action = TruthSeekerAction(
        action_type = "SUBMIT_ANSWER",
        answer      = "Test answer containing some key information.",
        reasoning   = "Brief reasoning for submission.",
        citations   = ["doc-1", "https://example.com"],
    )
    score = router.grade(action, env.state)
    assert 0.0 <= score <= 1.0, (
        f"{task_type} grader score {score} out of [0.0, 1.0]"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Multiple resets produce clean state
# ──────────────────────────────────────────────────────────────────────────────

def test_multiple_resets_produce_clean_state(env):
    """Each reset() must give a fresh, clean episode state."""
    for _ in range(3):
        env.reset()
        assert env.state.step_count == 0
        assert env.state.accumulated_step_reward == 0.0
        assert env.state.action_history == []
        assert env.state.retrieved_chunks == []
        assert env.state.episode_done is False


# ──────────────────────────────────────────────────────────────────────────────
# Step limit enforced independently of task type
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("task_type", ["easy", "medium", "hard"])
def test_step_limit_triggers_done(env, task_type):
    env.reset(task_type=task_type)
    tool = "READ_DOC" if task_type == "easy" else "WEB_SEARCH"
    max_steps = env.state.max_steps

    for _ in range(max_steps + 3):
        if env.state.episode_done:
            break
        env.step(TruthSeekerAction(action_type=tool, query="test query"))

    assert env.state.episode_done is True, (
        f"{task_type} episode should terminate after {max_steps} steps"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Inference script structure validation
# ──────────────────────────────────────────────────────────────────────────────

def test_inference_script_exists():
    inference_path = os.path.join(REPO_ROOT, "inference.py")
    assert os.path.exists(inference_path), "inference.py must exist in project root"

def test_inference_script_has_main():
    inference_path = os.path.join(REPO_ROOT, "inference.py")
    with open(inference_path, "r") as f:
        content = f.read()
    assert "async def main" in content, "inference.py must have async def main()"
    assert "asyncio.run(main())" in content, "inference.py must call asyncio.run(main())"

def test_inference_script_has_log_format():
    inference_path = os.path.join(REPO_ROOT, "inference.py")
    with open(inference_path, "r") as f:
        content = f.read()
    assert "[START]" in content, "inference.py must emit [START] log"
    assert "[STEP]"  in content, "inference.py must emit [STEP] log"
    assert "[END]"   in content, "inference.py must emit [END] log"

def test_inference_script_has_required_env_vars():
    inference_path = os.path.join(REPO_ROOT, "inference.py")
    with open(inference_path, "r") as f:
        content = f.read()
    assert "API_BASE_URL" in content, "inference.py must reference API_BASE_URL"
    assert "MODEL_NAME"   in content, "inference.py must reference MODEL_NAME"
    assert "HF_TOKEN"     in content, "inference.py must reference HF_TOKEN"


# ──────────────────────────────────────────────────────────────────────────────
# Dockerfile validation
# ──────────────────────────────────────────────────────────────────────────────

def test_dockerfile_exists():
    df_path = os.path.join(REPO_ROOT, "Dockerfile")
    assert os.path.exists(df_path), "Dockerfile must exist in project root"

def test_dockerfile_exposes_port_8000():
    df_path = os.path.join(REPO_ROOT, "Dockerfile")
    with open(df_path, "r") as f:
        content = f.read()
    assert "EXPOSE 8000" in content, "Dockerfile must EXPOSE 8000"

def test_dockerfile_has_healthcheck():
    df_path = os.path.join(REPO_ROOT, "Dockerfile")
    with open(df_path, "r") as f:
        content = f.read()
    assert "HEALTHCHECK" in content, "Dockerfile must include HEALTHCHECK"
