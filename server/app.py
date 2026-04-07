# truth_seeker_env/server/app.py
"""
FastAPI server entry point for Truth-Seeker's Sandbox.

Uses the openenv-core create_app() factory which automatically provides:
  POST /reset  → { "observation": {...} }
  POST /step   → { "observation": {...}, "reward": float, "done": bool }
  GET  /state  → TruthSeekerState dict
  GET  /health → { "status": "healthy" }
  GET  /web    → Web interface (if ENABLE_WEB_INTERFACE=true)
  WS   /ws     → WebSocket for EnvClient

Concurrency: create_app() handles per-session environment instances for
WebSocket connections, while HTTP endpoints share a single global instance.
"""

from truth_seeker_env.models import TruthSeekerAction, TruthSeekerObservation
from truth_seeker_env.server.environment import TruthSeekerEnvironment
from openenv.core.env_server import create_app

# Create the FastAPI app via SDK factory.
# Pass the class (factory pattern) for WebSocket per-session isolation.
app = create_app(
    TruthSeekerEnvironment,
    TruthSeekerAction,
    TruthSeekerObservation,
    env_name="truth_seeker_env",
)


def main():
    """Entry point registered in pyproject.toml [project.scripts]."""
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":
    main()
