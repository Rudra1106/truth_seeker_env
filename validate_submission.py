#!/usr/bin/env python3
"""
Pre-submission validation script for Truth-Seeker's Sandbox.

Checks all submission requirements from the hackathon spec without
requiring Docker or any external API keys.

Run:  python validate_submission.py
"""

import os
import sys
import json
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
PASS = "✅"
FAIL = "❌"
WARN = "⚠️ "

results = []

def check(name: str, ok: bool, detail: str = ""):
    icon = PASS if ok else FAIL
    msg  = f"  {icon}  {name}"
    if detail:
        msg += f"\n       {detail}"
    print(msg)
    results.append(ok)
    return ok


print("\n══════════════════════════════════════════════")
print("  Truth-Seeker's Sandbox — Submission Checklist")
print("══════════════════════════════════════════════\n")


# ── 1. Required files ──────────────────────────────────────────────────────────
print("【1】 Required Files")

required_files = [
    "openenv.yaml",
    "Dockerfile",
    "README.md",
    "inference.py",
    "__init__.py",
    "models.py",
    "client.py",
    "pyproject.toml",
    "requirements.txt",
    "dataset/tasks.jsonl",
    "server/__init__.py",
    "server/app.py",
    "server/environment.py",
    "server/transforms.py",
    "server/grader.py",
    "server/reward.py",
    "server/task_manager.py",
    "server/rag_retriever.py",
    "server/web_search.py",
    "server/web_search_tool.py",
]

for f in required_files:
    path = os.path.join(ROOT, f)
    check(f, os.path.exists(path), "" if os.path.exists(path) else f"MISSING: {path}")


# ── 2. openenv.yaml validation ────────────────────────────────────────────────
print("\n【2】 openenv.yaml")

yaml_path = os.path.join(ROOT, "openenv.yaml")
try:
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    check("Valid YAML",      isinstance(cfg, dict))
    check("env_name field",  "env_name"     in cfg,   cfg.get("env_name", "MISSING"))
    check("version field",   "version"      in cfg,   cfg.get("version",  "MISSING"))
    check("action field",    "action"       in cfg,   cfg.get("action",   "MISSING"))
    check("observation field","observation" in cfg,   cfg.get("observation", "MISSING"))
    check("hf_space_id field","hf_space_id" in cfg,   cfg.get("hf_space_id", "MISSING"))

    tasks = cfg.get("tasks", [])
    check("≥3 tasks",  len(tasks) >= 3,  f"found {len(tasks)}")
    names = {t.get("name") for t in tasks}
    check("easy task",   "easy"   in names)
    check("medium task", "medium" in names)
    check("hard task",   "hard"   in names)
    for t in tasks:
        check(f"'{t['name']}' score_range=[0.0,1.0]", t.get("score_range") == [0.0, 1.0])
except Exception as e:
    check("openenv.yaml loads", False, str(e))


# ── 3. Dataset validation ─────────────────────────────────────────────────────
print("\n【3】 Dataset (tasks.jsonl)")

ds_path = os.path.join(ROOT, "dataset", "tasks.jsonl")
tasks_by_type = {"easy": [], "medium": [], "hard": []}

try:
    with open(ds_path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            task = json.loads(line)
            tt   = task.get("task_type", "")
            if tt in tasks_by_type:
                tasks_by_type[tt].append(task)

    total = sum(len(v) for v in tasks_by_type.values())
    check(f"≥3 total tasks", total >= 3, f"found {total}")
    for tier, tasks in tasks_by_type.items():
        check(f"≥1 '{tier}' task", len(tasks) >= 1, f"found {len(tasks)}")
        for task in tasks:
            req = {"task_id", "task_type", "question", "ground_truth",
                   "internal_docs", "web_results", "max_steps"}
            missing = req - set(task.keys())
            check(f"  task {task.get('task_id','?')} has required keys",
                  len(missing) == 0, f"missing: {missing}" if missing else "")
except Exception as e:
    check("tasks.jsonl loads", False, str(e))


# ── 4. inference.py validation ────────────────────────────────────────────────
print("\n【4】 inference.py")

inf_path = os.path.join(ROOT, "inference.py")
try:
    with open(inf_path) as f:
        inf = f.read()
    check("[START] log tag",       "[START]"            in inf)
    check("[STEP] log tag",        "[STEP]"             in inf)
    check("[END] log tag",         "[END]"              in inf)
    check("async def main()",      "async def main"     in inf)
    check("asyncio.run(main())",   "asyncio.run(main())" in inf)
    check("API_BASE_URL",          "API_BASE_URL"        in inf)
    check("MODEL_NAME",            "MODEL_NAME"          in inf)
    check("HF_TOKEN",              "HF_TOKEN"            in inf)
    check("from_docker_image",     "from_docker_image"   in inf)
except Exception as e:
    check("inference.py readable", False, str(e))


# ── 5. Dockerfile validation ──────────────────────────────────────────────────
print("\n【5】 Dockerfile")

df_path = os.path.join(ROOT, "Dockerfile")
try:
    with open(df_path) as f:
        df = f.read()
    check("FROM python:3.11",    "FROM python:3.11"  in df)
    check("EXPOSE 8000",         "EXPOSE 8000"        in df)
    check("HEALTHCHECK",         "HEALTHCHECK"        in df)
    check("uvicorn in CMD",      "uvicorn"            in df)
    check("openenv-core install","openenv-core"        in df)
except Exception as e:
    check("Dockerfile readable", False, str(e))


# ── 6. README.md validation ───────────────────────────────────────────────────
print("\n【6】 README.md")

readme_path = os.path.join(ROOT, "README.md")
try:
    with open(readme_path) as f:
        readme = f.read()
    check("HF Space YAML header",    "sdk: docker"      in readme)
    check("app_port: 8000",          "app_port: 8000"   in readme)
    check("openenv tag",             "openenv"           in readme)
    check("Action space section",    "Action Space" in readme  or "action_type" in readme)
    check("Observation space section","Observation Space" in readme or "retrieved_context" in readme)
    check("Setup instructions",      "docker build"     in readme)
    check("Environment variables",   "API_BASE_URL"     in readme)
except Exception as e:
    check("README.md readable", False, str(e))


# ── 7. Package structure ──────────────────────────────────────────────────────
print("\n【7】 Package Structure")

check("__init__.py exports client",     "TruthSeekerEnv"         in open(os.path.join(ROOT, "__init__.py")).read())
check("models.py has TruthSeekerAction","TruthSeekerAction"      in open(os.path.join(ROOT, "models.py")).read())
check("models.py has Pydantic models",  "class TruthSeekerAction(Action)" in open(os.path.join(ROOT, "models.py")).read())
check("server/transforms.py exists",    os.path.exists(os.path.join(ROOT, "server/transforms.py")))
check("server/environment.py extends Environment",
      "class TruthSeekerEnvironment(Environment)" in open(os.path.join(ROOT, "server/environment.py")).read())
check("server/app.py uses create_app()",
      "create_app" in open(os.path.join(ROOT, "server/app.py")).read())
check("client.py extends EnvClient",
      "EnvClient" in open(os.path.join(ROOT, "client.py")).read())


# ── 8. Tests ──────────────────────────────────────────────────────────────────
print("\n【8】 Test Files")

test_files = [
    "tests/test_environment.py",
    "tests/test_grader.py",
    "tests/test_reward.py",
    "tests/test_transforms.py",
    "tests/test_integration.py",
    "tests/test_web_search_tool.py",
    "tests/conftest.py",
]
for tf in test_files:
    check(tf, os.path.exists(os.path.join(ROOT, tf)))


# ── Summary ───────────────────────────────────────────────────────────────────
total   = len(results)
passed  = sum(results)
failed  = total - passed

print(f"\n══════════════════════════════════════════════")
print(f"  Results: {passed}/{total} checks passed")
if failed == 0:
    print(f"  {PASS} Ready for submission!")
else:
    print(f"  {FAIL} {failed} issue(s) must be fixed before submitting.")
print(f"══════════════════════════════════════════════\n")

sys.exit(0 if failed == 0 else 1)
