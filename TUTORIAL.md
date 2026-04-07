# Truth-Seeker's Sandbox: A Beginner's Guide

Welcome to the **Truth-Seeker's Sandbox**! If you are new to Reinforcement Learning (RL), AI Agents, or building environments, this guide is for you. 

This document explains what this project is, how the pieces fit together, and exactly what each code file does in plain English.

---

## 1. What is this project?

In Reinforcement Learning, an **Agent** (like an AI model) learns by interacting with an **Environment** (a simulated world). 
* The environment gives the agent a **task**.
* The agent takes **actions** to try and solve the task.
* The environment returns **observations** (what happened) and a **reward** (how good the action was).

**Truth-Seeker's Sandbox** is a specific environment designed to train agents to do **Research**. 
Instead of a game like Mario, the agent plays a game of "Find the Answer". It has tools it can use:
1. **`READ_DOC`**: Search a private database of documents (like a company wiki).
2. **`WEB_SEARCH`**: Search the public internet.
3. **`SUBMIT_ANSWER`**: Give the final answer when it thinks it has found the truth.

The agent gets higher rewards if it uses the right tools, finds good information, and gives a factually correct answer.

---

## 2. The Core Loop (How it works)

When you run an agent in this environment, it loops through these steps:

1. **Reset**: The agent says "Give me a new task." The server picks a random question (e.g., *"How do I configure a timeout in FastAPI?"*) and sends it to the agent.
2. **Step**: The agent thinks and decides to use a tool. It sends an action like: `Action: READ_DOC, Query: "FastAPI timeout"`.
3. **Observe & Reward**: The server processes this action, searches the internal documents, and sends back the text it found. It also gives a small "step reward" (e.g., `+0.2`) as a pat on the back for using a tool correctly.
4. **Repeat**: The agent reads the new text. If it needs more info, it takes another step.
5. **Submit**: Once the agent has enough context, it takes the `SUBMIT_ANSWER` action.
6. **Grade**: The server's "Grader" evaluates the final answer. Is it factually correct? Did it cite sources? The server calculates a final score (0.0 to 1.0), tells the agent the episode is `done`, and the game ends.

---

## 3. Project Structure

Here is how the codebase is organized:

```text
truth_seeker_env/
├── dataset/
│   └── tasks.jsonl           # The list of questions and expected answers
├── server/
│   ├── app.py                # The web server that listens for agent requests
│   ├── environment.py        # The core game logic and rules
│   ├── rag_retriever.py      # The tool that searches internal documents (Pinecone)
│   ├── web_search.py         # Dual-mode web search proxy (real API + fallback)
│   ├── web_search_tool.py    # Real Google Search via Serper.dev API
│   ├── grader.py             # Evaluates the agent's final answer
│   └── reward.py             # Calculates the scores and penalties
├── models.py                 # The data structures (Action, Observation, State)
├── client.py                 # Helper code for the agent to talk to the server
├── inference.py              # The actual script where the LLM agent plays the game
└── requirements.txt          # Python packages needed to run the project
```

---

## 4. Code Breakdown: What Each File Does

Let's look at the files one by one.

### `models.py` (The Vocabulary)
This file defines the strict data formats (using Python `dataclasses`) so the Agent and the Server speak the exact same language.
* **`TruthSeekerAction`**: What the agent sends to the server. It contains the `action_type` (like `READ_DOC`) and the `query` or `answer`.
* **`TruthSeekerObservation`**: What the server sends back. It contains the `question`, available tools, and the `retrieved_context` (the text the agent has uncovered so far).
* **`TruthSeekerState`**: The secret internal memory of the server. It holds the ground-truth answers to grade the agent later. The agent never sees this!

### `server/app.py` (The Front Door)
This is a **FastAPI** web server. It acts as the receptionist.
When an agent wants to play, it makes HTTP requests to endpoints on this server:
* `POST /reset`: The receptionist tells `environment.py` to start a new game and hands the first observation back to the agent.
* `POST /step`: The receptionist takes the agent's action, hands it to `environment.py`, and returns the result to the agent.

### `server/environment.py` (The Game Master)
This is the brain of the sandbox. It holds the `TruthSeekerEnvironment` class.
* When `reset()` is called, it loads a random task from the dataset.
* When `step()` is called, it acts as a traffic cop. 
  * If the action is `READ_DOC`, it calls `rag_retriever.py`.
  * If the action is `WEB_SEARCH`, it calls `web_search.py`.
  * If the action is `SUBMIT_ANSWER`, it calls `grader.py` and ends the game.
It also appends all the text the agent finds into a "sliding window" so the agent doesn't get overwhelmed with too much text.

### `server/rag_retriever.py`, `server/web_search.py` & `server/web_search_tool.py` (The Tools)
These are the search engines the agent uses to find information.
* **`PineconeRAGRetriever`**: Searches a private vector database (Pinecone). It compares the agent's search query to the secret internal documents and returns the most relevant chunks of text. If no Pinecone key is set, it falls back to a local keyword-overlap search for dev/test.
* **`WebSearchProxy`**: The web search gateway. It operates in **dual mode**:
  * **Real mode** (when `SERPER_API_KEY` is set): Calls the real Google Search API via Serper.dev, returning live web results. This is used in production and on Hugging Face Spaces.
  * **Fallback mode** (no API key): Uses Jaccard keyword-overlap against pre-saved web results in `tasks.jsonl`. This is used for offline development and unit tests.
* **`WebSearchTool`**: The engine behind real mode. It calls the Serper.dev API, fetches search results (and optionally full page content), and formats them into readable text for the agent.

### `server/grader.py` (The Teacher)
When the agent submits its final answer, the Grader reads it. 
It compares the agent's answer against the secret `ground_truth` facts.
* Did the agent mention all the key facts? 
* Did it list the correct sources?
* Did it actually use the search tools, or did it try to guess blindly?
The Grader outputs a raw score from 0.0 (terrible) to 1.0 (perfect).

### `server/reward.py` (The Scorekeeper)
While the Grader looks at the *final answer*, the Reward Calculator looks at the *behavior*.
* **Step Rewards**: Every time the agent uses a tool, it gets a tiny reward (`+0.2`) just to encourage it to explore.
* **Penalties**: If the agent tries to use a fake tool, or takes too many steps (getting stuck in a loop), it gets penalized.
* **Terminal Reward**: When the game ends, it takes the Grader's score (0.0 to 1.0) and says, "Was the agent's action formatted correctly?" If not, it caps the maximum score.

### `client.py` (The Agent's Telephone)
To play the game, the agent needs to send HTTP requests to the FastAPI server. Writing HTTP requests manually is annoying. `client.py` provides a clean `TruthSeekerEnv` Python class. The agent simply calls `env.step(action)` and this client handles sending the data over the network to the server.

### `inference.py` (The Player)
This is where the magic happens. This script contains the actual AI logic.
1. It connects to a local LLM (like Llama 3 running on Ollama).
2. It initializes the `client.py` to talk to our server.
3. It starts a `while not done:` loop.
4. In the loop, it feeds the current `Observation` to the LLM. The LLM is prompted to output a JSON block picking its next action.
5. The script parses the LLM's JSON, sends the action to the server, gets the new observation, and repeats until the LLM submits a final answer.

---

## 5. Typical Flow Example (Medium Difficulty)

Here is exactly what happens when you run `inference.py`:

1. **Agent**: `env.reset(task_type="medium")`
2. **Server**: Checks dataset. Assigns task: "How do I use FastAPI background tasks? Check docs, then web."
3. **Agent**: LLM thinks... *"I need internal docs first."* Sends action: `READ_DOC(query="background tasks")`
4. **Server**: Searches `rag_retriever`. Finds text about background tasks. Computes reward `+0.2`. Returns text.
5. **Agent**: LLM thinks... *"The docs say what it is, but not how to install it. I'll search the web."* Sends action: `WEB_SEARCH(query="fastapi background tasks install")`
6. **Server**: Searches `web_search.py`. Finds simulated web results. Computes reward `+0.2`. Returns text.
7. **Agent**: LLM thinks... *"I have all the info."* Sends action: `SUBMIT_ANSWER(answer="You do X and Y", citations=["internal_doc_1", "web_example_org"])`
8. **Server**: Grader checks the answer. Contains key facts? Yes. Good citations? Yes. Grader score: `0.9`. Game is DONE.
9. **Agent Script**: Logs `[END] final_score=0.9` and exits.

---

## Conclusion
By splitting the project into a Server (the game rules) and a Client (the player), OpenEnv allows reinforcement learning algorithms to train models on real-world iterative research tasks safely and consistently!
