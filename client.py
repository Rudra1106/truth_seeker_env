# truth_seeker_env/client.py
"""
TruthSeekerEnv — OpenEnv-compatible client for Truth-Seeker's Sandbox.

Extends openenv.core.env_client.EnvClient which provides:
  - Async interface: await env.reset(), await env.step(action)
  - Sync wrapper:   env.sync().reset(), env.sync().step(action)
  - Docker lifecycle: await TruthSeekerEnv.from_docker_image("image:tag")
  - WebSocket transport (efficient multi-step with low latency)
  - Context manager support: async with TruthSeekerEnv(...) as env: ...

Usage (async):
    env = await TruthSeekerEnv.from_docker_image("truth-seeker-env:latest")
    result = await env.reset()
    result = await env.step(TruthSeekerAction(action_type="READ_DOC", query="..."))
    await env.close()

Usage (sync):
    with TruthSeekerEnv(base_url="http://localhost:8000").sync() as env:
        result = env.reset()
        result = env.step(TruthSeekerAction(action_type="WEB_SEARCH", query="..."))
"""

from __future__ import annotations

from openenv.core.client_types import StepResult
from openenv.core.env_client import EnvClient

from .models import TruthSeekerAction, TruthSeekerObservation, TruthSeekerState


class TruthSeekerEnv(EnvClient[TruthSeekerAction, TruthSeekerObservation, TruthSeekerState]):
    """
    HTTP/WebSocket client for TruthSeekerEnvironment.

    Implements the three abstract hooks required by EnvClient:
      _step_payload()  — serialize TruthSeekerAction for the /step endpoint
      _parse_result()  — deserialize step response into StepResult
      _parse_state()   — deserialize state response into TruthSeekerState
    """

    def _step_payload(self, action: TruthSeekerAction) -> dict:
        """Serialize action as JSON payload for POST /step."""
        return action.model_dump()

    def _parse_result(self, payload: dict) -> StepResult[TruthSeekerObservation]:
        """Deserialize /step or /reset response into StepResult."""
        obs_data = payload.get("observation", payload)
        obs = TruthSeekerObservation(**obs_data)
        return StepResult(
            observation=obs,
            reward=payload.get("reward"),
            done=bool(payload.get("done", False)),
        )

    def _parse_state(self, payload: dict) -> TruthSeekerState:
        """Deserialize /state response into TruthSeekerState."""
        # Filter to known fields to avoid Pydantic validation errors
        # on extra server-side internal fields
        known_fields = TruthSeekerState.model_fields.keys()
        filtered     = {k: v for k, v in payload.items() if k in known_fields}
        return TruthSeekerState(**filtered)
