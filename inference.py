"""
inference.py — Baseline inference script for Truth-Seeker's Sandbox.

Mandatory structured logging format (required by OpenEnv evaluator):
  [START]  — emitted once at the beginning of each episode
  [STEP]   — emitted once per step (action + observation + reward)
  [END]    — emitted once at episode termination

IMPORTANT: Do NOT modify the log format. Field names, ordering, and
bracket syntax must match exactly — any deviation causes incorrect evaluation.

Environment variables (set before running):
  API_BASE_URL   — URL of the running truth_seeker_env server (e.g. http://localhost:8000)
  MODEL_NAME     — OpenAI-compatible model identifier (e.g. meta-llama/Llama-3.1-70B-Instruct)
  HF_TOKEN       — Your Hugging Face / API key (used as OpenAI API key)
  OPENAI_API_KEY — Alternative to HF_TOKEN
  MAX_STEPS      — Max steps per episode (default: 10)
  MAX_EPISODES   — Number of episodes to run (default: 3, one per task type)

Usage:
    API_BASE_URL=http://localhost:8000 \\
    MODEL_NAME=meta-llama/Llama-3.1-70B-Instruct \\
    HF_TOKEN=hf_... \\
    python inference.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from typing import List, Optional

from openai import OpenAI

# ──────────────────────────────────────────────────────────────────────────────
# Configuration — from environment variables (mandatory per hackathon spec)
# ──────────────────────────────────────────────────────────────────────────────

# URL of the running truth_seeker_env server (environment, not LLM)
API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

# LLM provider base URL — defaults to OpenAI. Use HF inference endpoint or
# any OpenAI-compatible API (e.g. https://api-inference.huggingface.co/v1)
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")

MODEL_NAME   = os.environ.get("MODEL_NAME",   "gpt-4o-mini")
API_KEY      = (
    os.environ.get("OPENAI_API_KEY")
    or os.environ.get("HF_TOKEN")
    or "dummy-key-for-local"
)

BENCHMARK          = "truth_seeker_env"
MAX_STEPS          = int(os.environ.get("MAX_STEPS",    "10"))
MAX_EPISODES       = int(os.environ.get("MAX_EPISODES", "3"))
MAX_TOTAL_REWARD   = MAX_STEPS * 0.3          # best-case: all WEB_SEARCH relevant
SUCCESS_SCORE_THRESHOLD = 0.5
TEMPERATURE        = 0.2
MAX_TOKENS         = 1024

logging.basicConfig(
    level  = logging.WARNING,   # suppress INFO noise in stdout
    format = "%(asctime)s %(levelname)s %(message)s",
    stream = sys.stderr,        # structured logs go to stdout only
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Mandatory structured log helpers (EXACT format — do not modify)
# ──────────────────────────────────────────────────────────────────────────────

def log_start(*, task: str, env: str, model: str) -> None:
    """Emit [START] log. Called once at episode beginning."""
    print(
        f"[START] task={task} env={env} model={model}",
        flush=True,
    )


def log_step(
    *,
    step: int,
    action: str,
    reward: Optional[float],
    done: bool,
    error: Optional[str] = None,
) -> None:
    """Emit [STEP] log. Called once per environment step."""
    reward_str = f"{reward:.4f}" if reward is not None else "null"
    error_str  = f" error={error}" if error else ""
    print(
        f"[STEP] step={step} action={action!r} reward={reward_str} done={done}{error_str}",
        flush=True,
    )


def log_end(
    *,
    success: bool,
    steps: int,
    score: float,
    rewards: List[float],
) -> None:
    """Emit [END] log. Called once at episode termination."""
    print(
        f"[END] success={success} steps={steps} score={score:.4f} "
        f"rewards={[round(r, 4) for r in rewards]}",
        flush=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# LLM agent prompt
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a technical documentation researcher.
Answer questions by using the provided tools: READ_DOC, WEB_SEARCH, and SUBMIT_ANSWER.

Always respond with a JSON object in exactly this format:
{
  "action_type": "READ_DOC" | "WEB_SEARCH" | "SUBMIT_ANSWER",
  "query": "<search query if using READ_DOC or WEB_SEARCH, else empty string>",
  "answer": "<complete answer if SUBMIT_ANSWER, else empty string>",
  "reasoning": "<your chain-of-thought reasoning — always non-empty>",
  "citations": ["<source1>", "<source2>"]
}

Rules:
- Use READ_DOC to search internal documentation.
- Use WEB_SEARCH to search the web for current information.
- Only submit SUBMIT_ANSWER when you are confident in your answer.
- Always include non-empty reasoning in every response.
- citations should list document IDs or URLs you used.
- Only use tools listed in available_tools.
"""


def build_user_prompt(
    *,
    question: str,
    available_tools: list,
    instructions: str,
    step: int,
    max_steps: int,
    retrieved_context: str,
    last_reward: float,
    history: List[str],
) -> str:
    """Build user prompt from current observation."""
    history_text = "\n".join(history[-5:]) if history else "(none)"
    ctx_text     = retrieved_context.strip() or "(no context retrieved yet)"
    return (
        f"Question: {question}\n\n"
        f"Available tools: {available_tools}\n"
        f"Instructions: {instructions}\n"
        f"Step: {step}/{max_steps}  Last reward: {last_reward:+.4f}\n\n"
        f"Retrieved context so far:\n{ctx_text}\n\n"
        f"Recent action history:\n{history_text}\n\n"
        "What action will you take next? Respond with a JSON object."
    )


def call_llm(
    client: OpenAI,
    *,
    question: str,
    available_tools: list,
    instructions: str,
    step: int,
    max_steps: int,
    retrieved_context: str,
    last_reward: float,
    history: List[str],
) -> str:
    """Call the LLM and return the raw text response. Falls back to 'submit_empty'."""
    user_prompt = build_user_prompt(
        question          = question,
        available_tools   = available_tools,
        instructions      = instructions,
        step              = step,
        max_steps         = max_steps,
        retrieved_context = retrieved_context,
        last_reward       = last_reward,
        history           = history,
    )
    try:
        completion = client.chat.completions.create(
            model       = MODEL_NAME,
            messages    = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            temperature = TEMPERATURE,
            max_tokens  = MAX_TOKENS,
            stream      = False,
        )
        text = (completion.choices[0].message.content or "").strip()
        return text if text else '{"action_type":"SUBMIT_ANSWER","answer":"No answer.","reasoning":"LLM returned empty response.","query":"","citations":[]}'
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        return '{"action_type":"SUBMIT_ANSWER","answer":"Error calling model.","reasoning":"LLM call failed.","query":"","citations":[]}'


def parse_action(llm_response: str, available_tools: list) -> dict:
    """Parse LLM JSON response into action dict. Falls back gracefully."""
    try:
        text = llm_response.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            lines = text.split("\n")
            inner = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
            text  = "\n".join(inner)

        data        = json.loads(text)
        action_type = data.get("action_type", "SUBMIT_ANSWER")

        # Enforce available tools
        if action_type not in available_tools and available_tools:
            print(
                f"[DEBUG] LLM returned unavailable tool '{action_type}', "
                "defaulting to SUBMIT_ANSWER",
                flush=True,
            )
            action_type = "SUBMIT_ANSWER"

        return {
            "action_type": action_type,
            "query":       data.get("query",     ""),
            "answer":      data.get("answer",    "I could not determine the answer."),
            "reasoning":   data.get("reasoning", "No reasoning provided."),
            "citations":   data.get("citations", []),
        }
    except (json.JSONDecodeError, KeyError) as e:
        print(f"[DEBUG] Failed to parse LLM response: {e}", flush=True)
        return {
            "action_type": "SUBMIT_ANSWER",
            "query":       "",
            "answer":      "Unable to determine the answer due to a parsing error.",
            "reasoning":   "The model response could not be parsed as valid JSON.",
            "citations":   [],
        }


# ──────────────────────────────────────────────────────────────────────────────
# HTTP env wrapper (avoids WebSocket keepalive timeouts with slow local LLMs)
# ──────────────────────────────────────────────────────────────────────────────

import urllib.request

class HttpEnv:
    """
    Lightweight HTTP client for the truth_seeker_env server.

    Uses plain POST /reset and POST /step instead of WebSocket transport,
    which avoids keepalive ping timeouts when the LLM (e.g. Ollama) takes
    longer than the WebSocket idle timeout to respond.
    """

    def __init__(self, base_url: str, timeout: float = 120.0):
        self._base  = base_url.rstrip("/")
        self._timeout = timeout

    def _post(self, path: str, body: dict) -> dict:
        data    = json.dumps(body).encode()
        req     = urllib.request.Request(
            f"{self._base}{path}",
            data    = data,
            headers = {"Content-Type": "application/json"},
            method  = "POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            return json.loads(resp.read().decode())

    def _make_result(self, payload: dict):
        """Parse /reset or /step response into a simple namespace."""
        from types import SimpleNamespace
        obs_data = payload.get("observation", payload)
        obs      = SimpleNamespace(**obs_data)
        return SimpleNamespace(
            observation = obs,
            reward      = payload.get("reward", 0.0),
            done        = bool(payload.get("done", False)),
        )

    async def reset(self, task_type: str = "") -> object:
        # ResetRequest accepts additionalProperties, so task_type can go at top level
        body = {"task_type": task_type} if task_type else {}
        payload = self._post("/reset", body)
        return self._make_result(payload)

    async def step(self, action) -> object:
        # StepRequest requires {"action": {...action fields...}}
        payload = self._post("/step", {
            "action": {
                "action_type": action.action_type,
                "query":       action.query,
                "answer":      action.answer,
                "reasoning":   action.reasoning,
                "citations":   action.citations,
            }
        })
        return self._make_result(payload)

    async def close(self):
        pass  # No persistent connection to clean up


# ──────────────────────────────────────────────────────────────────────────────
# Episode runner (async — matches hackathon sample pattern)
# ──────────────────────────────────────────────────────────────────────────────

async def run_episode(
    env,
    llm: OpenAI,
    *,
    task_type: str,
    task_name: str,
) -> float:
    """
    Run a single episode for one task type.
    Returns the normalised score in [0.0, 1.0].
    """
    from truth_seeker_env.models import TruthSeekerAction

    history:      List[str]   = []
    rewards:      List[float] = []
    steps_taken:  int         = 0
    score:        float       = 0.0
    success:      bool        = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        result      = await env.reset()
        obs         = result.observation
        last_reward = 0.0

        for step in range(1, MAX_STEPS + 1):
            if result.done:
                break

            llm_text = call_llm(
                llm,
                question          = obs.question,
                available_tools   = obs.available_tools,
                instructions      = obs.instructions,
                step              = step,
                max_steps         = obs.max_steps,
                retrieved_context = obs.retrieved_context,
                last_reward       = last_reward,
                history           = history,
            )
            action_dict = parse_action(llm_text, obs.available_tools)

            action = TruthSeekerAction(
                action_type = action_dict["action_type"],
                query       = action_dict["query"],
                answer      = action_dict["answer"],
                reasoning   = action_dict["reasoning"],
                citations   = action_dict["citations"],
            )

            result = await env.step(action)
            obs    = result.observation

            reward   = result.reward or 0.0
            done     = result.done
            error    = None

            rewards.append(reward)
            steps_taken  = step
            last_reward  = reward

            action_str = f"{action.action_type}(query={action.query!r})" if action.query else action.action_type
            log_step(step=step, action=action_str, reward=reward, done=done, error=error)

            history.append(
                f"Step {step}: {action.action_type!r} query={str(action.query)[:40]!r} "
                f"→ reward {reward:+.4f}"
            )

            if done:
                break

        # Normalise score to [0.0, 1.0]
        total = sum(rewards)
        score = total / MAX_TOTAL_REWARD if MAX_TOTAL_REWARD > 0 else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score


# ──────────────────────────────────────────────────────────────────────────────
# Main entrypoint
# ──────────────────────────────────────────────────────────────────────────────

async def main() -> None:
    if API_KEY == "dummy-key-for-local":
        print(
            "[DEBUG] No API key set. "
            "Set OPENAI_API_KEY or HF_TOKEN for LLM calls.",
            flush=True,
        )

    # LLM client → points to OpenAI (or any compatible LLM API via LLM_BASE_URL)
    # e.g. http://localhost:11434/v1 for Ollama, https://api.openai.com/v1 for OpenAI
    llm = OpenAI(base_url=LLM_BASE_URL, api_key=API_KEY)

    # HTTP env client → no persistent WebSocket connection; immune to keepalive timeouts
    # Works against the server started by `python server/app.py` or `docker run`
    env = HttpEnv(base_url=API_BASE_URL, timeout=180.0)

    task_types = ["easy", "medium", "hard"]
    results    = []

    try:
        for i, task_type in enumerate(task_types[:MAX_EPISODES]):
            print(
                f"\n[DEBUG] === Episode {i + 1}/{MAX_EPISODES} — task_type={task_type} ===",
                flush=True,
            )
            try:
                score = await run_episode(
                    env,
                    llm,
                    task_type = task_type,
                    task_name = f"truth_seeker_{task_type}",
                )
                results.append({"task_type": task_type, "score": score})
            except Exception as e:
                print(f"[DEBUG] Episode failed: {e}", flush=True)
                results.append({"task_type": task_type, "score": 0.0, "error": str(e)})

    finally:
        try:
            await env.close()
        except Exception as e:
            print(f"[DEBUG] env.close() error: {e}", flush=True)

    # Summary
    print("\n[DEBUG] === Inference Summary ===", flush=True)
    for r in results:
        print(f"[DEBUG]   {r['task_type']:8s}  score={r['score']:.4f}", flush=True)

    avg = sum(r["score"] for r in results) / len(results) if results else 0.0
    print(f"[DEBUG]   Average score: {avg:.4f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
