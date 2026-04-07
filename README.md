---
title: Truth-Seeker's Sandbox
emoji: 🔍
colorFrom: indigo
colorTo: purple
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - openenv-0.2.3
  - rag
  - multi-turn
  - agentic
  - information-retrieval
---

# 🔍 Truth-Seeker's Sandbox

> **A real-world multi-turn agentic RAG environment for training and evaluating AI research agents.**

[![OpenEnv](https://img.shields.io/badge/OpenEnv-1.0.0-blue)](https://github.com/meta-pytorch/OpenEnv)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

## Environment Description

Truth-Seeker's Sandbox trains AI agents to perform **multi-source information synthesis** — a core competency for production AI assistants. The agent must answer technical questions by strategically querying:

- **Internal documentation** (`READ_DOC`) — Pinecone vector search over private knowledge bases, with keyword-overlap fallback for offline evaluation
- **Live web search** (`WEB_SEARCH`) — Google Search via Serper.dev API, with pre-cached results for reproducible offline evaluation

Three difficulty tiers progressively challenge the agent's retrieval and reasoning capabilities.

**Why this matters:** Retrieval-Augmented Generation (RAG) is the dominant paradigm for enterprise AI assistants. This environment benchmarks agents on the realistic multi-step research workflow: query → retrieve → synthesize → cite.

---

## Connecting from Code

### Async (recommended)
```python
from truth_seeker_env import TruthSeekerEnv, TruthSeekerAction

import asyncio

async def main():
    # Connect to HF Space
    env = TruthSeekerEnv(base_url="https://rudra-truth-seeker-env.hf.space")

    async with env:
        result = await env.reset()             # or reset(task_type="easy")
        print(result.observation.question)

        result = await env.step(TruthSeekerAction(
            action_type="READ_DOC",
            query="fastapi timeout configuration",
        ))
        print(result.observation.retrieved_context)
        print(result.reward)

asyncio.run(main())
```

### From Docker image
```python
env = await TruthSeekerEnv.from_docker_image("truth-seeker-env:latest")
async with env:
    result = await env.reset()
    # ... run episode ...
```

### Sync wrapper
```python
with TruthSeekerEnv(base_url="http://localhost:8000").sync() as env:
    result = env.reset(task_type="medium")
    result = env.step(TruthSeekerAction(
        action_type="WEB_SEARCH",
        query="pinecone serverless regions"
    ))
```

---

## Action Space

`TruthSeekerAction` — what the agent sends each step:

| Field | Type | Description |
|---|---|---|
| `action_type` | `str` | `"READ_DOC"` \| `"WEB_SEARCH"` \| `"SUBMIT_ANSWER"` |
| `query` | `str` | Search query (READ_DOC / WEB_SEARCH steps) |
| `answer` | `str` | Final answer text (SUBMIT_ANSWER step only) |
| `reasoning` | `str` | Chain-of-thought reasoning (required for format gate) |
| `citations` | `list[str]` | Source doc IDs or URLs cited |

---

## Observation Space

`TruthSeekerObservation` — what the agent receives each step:

| Field | Type | Description |
|---|---|---|
| `task_id` | `str` | Unique task identifier |
| `task_type` | `str` | `"easy"` \| `"medium"` \| `"hard"` |
| `question` | `str` | The research question to answer |
| `available_tools` | `list[str]` | Tools permitted for this task tier |
| `retrieved_context` | `str` | Sliding window of retrieved chunks (≤4000 chars) |
| `step_number` | `int` | Current step index |
| `max_steps` | `int` | Maximum steps before episode ends |
| `instructions` | `str` | Tier-specific guidance for the agent |
| `reward` | `float` | Per-step reward (set by transform pipeline) |

---

## Task Descriptions

### 🟢 Easy — Document Retrieval
- **Objective:** Answer questions using internal documentation only
- **Tools available:** `READ_DOC`, `SUBMIT_ANSWER`
- **Strategy:** Query the internal knowledge base until the answer is found
- **Grader:** `0.6 × fact_match + 0.4 × source_match`
- **Example:** *"What is the default request timeout for the FastAPI HTTP client?"*

### 🟡 Medium — Hybrid Retrieval
- **Objective:** Combine internal docs and web search to answer precisely
- **Tools available:** `READ_DOC`, `WEB_SEARCH`, `SUBMIT_ANSWER`
- **Strategy:** Check internal docs first, use web search to fill gaps
- **Grader:** `0.5 × fact_match + 0.2 × source_match + 0.3 × tool_diversity`
- **Example:** *"What is the max metadata fields per Pinecone vector, and which regions support us-east-1?"*

### 🔴 Hard — Web-Only Research
- **Objective:** Answer without internal docs — web search only
- **Tools available:** `WEB_SEARCH`, `SUBMIT_ANSWER`
- **Strategy:** Issue targeted, specific queries; iterate to narrow down the answer
- **Grader:** `0.4 × fact_match + 0.3 × avg_query_quality + 0.3 × citation_density`
- **Example:** *"What is the SLA uptime guarantee for Pinecone Serverless vs Standard plans?"*

---

## Reward Function

The reward function provides dense per-step signals throughout the episode:

### Per-step rewards (during retrieval)
| Event | Reward |
|---|---|
| Relevant READ_DOC chunk retrieved | `+0.20` |
| Irrelevant READ_DOC chunk | `-0.10` |
| Relevant WEB_SEARCH result | `+0.30` |
| Irrelevant WEB_SEARCH result | `-0.15` |
| Wrong tool for task tier (e.g. WEB_SEARCH on easy) | `-0.30` |
| Step limit exceeded (timeout) | `-0.30` |

### Terminal reward (on SUBMIT_ANSWER)
- **Base score:** Grader output in `[0.0, 1.0]` based on tier-specific formula
- **Format gate:** If `answer` or `reasoning` is empty → score capped at `0.3`

### Relevance definition
A retrieved chunk is **relevant** if:
1. It contains one or more ground-truth key facts (substring match), OR
2. It has ≥30% word overlap with the question (fallback)

---

## Baseline Scores

Scores from the baseline `inference.py` script using a capable LLM:

| Task Type | Expected Score | Notes |
|---|---|---|
| Easy | 0.60 – 0.85 | READ_DOC finds facts directly in docs |
| Medium | 0.50 – 0.75 | Depends on hybrid retrieval strategy |
| Hard | 0.40 – 0.65 | Requires targeted WEB_SEARCH queries |
| **Average** | **0.50 – 0.75** | Varies by model capability |

> Scores are normalised to `[0.0, 1.0]`. A score ≥ 0.5 is considered a success.

---

## Setup & Usage

### Quick Start (Docker)
```bash
# Build
docker build -t truth-seeker-env:latest .

# Run (local fallback mode — no API keys needed)
docker run -p 8000:8000 truth-seeker-env:latest

# Test
curl -X POST http://localhost:8000/reset
curl http://localhost:8000/health
```

### Run with API keys (production mode)
```bash
docker run -p 8000:8000 \
  -e PINECONE_API_KEY=your_pinecone_key \
  -e PINECONE_INDEX=truth-seeker \
  -e SERPER_API_KEY=your_serper_key \
  truth-seeker-env:latest
```

### Run inference script
```bash
# Install dependencies
pip install -e ".[dev]"

# Run the baseline agent
API_BASE_URL=http://localhost:8000 \
MODEL_NAME=gpt-4o-mini \
OPENAI_API_KEY=sk-... \
python inference.py
```

### Environment variables

| Variable | Description | Default |
|---|---|---|
| `API_BASE_URL` | LLM API base URL | `http://localhost:8000` |
| `MODEL_NAME` | Model identifier | `gpt-4o-mini` |
| `HF_TOKEN` | Hugging Face / API key | — |
| `OPENAI_API_KEY` | OpenAI API key (alt to HF_TOKEN) | — |
| `PINECONE_API_KEY` | Pinecone key (empty = local fallback) | `""` |
| `PINECONE_INDEX` | Pinecone index name | `truth-seeker` |
| `SERPER_API_KEY` | Serper.dev key (empty = cached fallback) | `""` |
| `DATASET_PATH` | Path to tasks.jsonl | `dataset/tasks.jsonl` |
| `MAX_STEPS` | Max steps per episode | `10` |
| `MAX_EPISODES` | Episodes to run in inference | `3` |

---

## Running Tests

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest tests/ -v --tb=short

# Run specific suites
pytest tests/test_environment.py tests/test_grader.py tests/test_reward.py -v
pytest tests/test_transforms.py -v
pytest tests/test_web_search_tool.py -v

# Run with coverage
pytest tests/ --cov=. --cov-report=term-missing
```

---

## Project Structure

```
truth_seeker_env/   (root package)
├── README.md                    # This file + HF Space metadata
├── openenv.yaml                 # OpenEnv spec config
├── Dockerfile                   # Container image definition
├── pyproject.toml               # Package config + dependencies
├── requirements.txt             # Pinned requirements
├── inference.py                 # Baseline inference script (root-level, required)
├── __init__.py                  # Package exports
├── models.py                    # Action, Observation, State (Pydantic)
├── client.py                    # TruthSeekerEnv (EnvClient subclass)
├── dataset/
│   └── tasks.jsonl              # 9 tasks: 3 easy, 3 medium, 3 hard
├── server/
│   ├── __init__.py
│   ├── app.py                   # FastAPI app via create_app() factory
│   ├── environment.py           # TruthSeekerEnvironment (extends Environment)
│   ├── transforms.py            # Reward transform pipeline (NEW)
│   ├── grader.py                # Deterministic graders (Easy/Medium/Hard)
│   ├── reward.py                # Legacy reward calculator (preserved)
│   ├── task_manager.py          # Task loading + shuffling
│   ├── rag_retriever.py         # Pinecone + local fallback RAG
│   ├── web_search.py            # Dual-mode web search proxy
│   └── web_search_tool.py       # Serper.dev Google Search integration
└── tests/
    ├── test_environment.py      # Environment reset/step/limit tests
    ├── test_grader.py           # Grader formula tests
    ├── test_reward.py           # Reward calculator tests
    ├── test_transforms.py       # Transform pipeline tests
    ├── test_integration.py      # End-to-end episode tests
    └── test_web_search_tool.py  # Web search tests
```

---

## Architecture

```
Agent
  │
  ▼ HTTP / WebSocket
┌─────────────────────────────────┐
│         FastAPI Server          │
│  (create_app() from openenv-core) │
│                                 │
│  POST /reset  POST /step        │
│  GET  /state  GET  /health      │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│     TruthSeekerEnvironment      │
│   (extends Environment ABC)     │
│                                 │
│  reset() → load task → obs      │
│  step()  → route action         │
│           ├─ READ_DOC → RAG     │
│           ├─ WEB_SEARCH → proxy │
│           └─ SUBMIT → grader    │
│                                 │
│  _apply_transform()             │
│   ├─ ToolValidationTransform    │
│   ├─ RelevanceRewardTransform   │
│   └─ FormatGateTransform        │
└─────────────────────────────────┘
```
