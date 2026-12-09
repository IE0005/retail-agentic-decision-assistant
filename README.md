# Retail Agentic Decision Assistant

An agentic RAG system for retail decision support. A manager asks a question like
*"Does Store 20 need more inventory for Department 5 next month?"* and a LangGraph agent
decides what evidence it needs. It searches a policy knowledge base, queries sales data
with SQL, runs a trained demand-forecasting model and checks for anomalies, then answers
with every number traced to a tool result.

This project is the next stage of two earlier ones:

| Project | What it is |
|---|---|
| [retail-rag-assistant](https://github.com/IE0005/retail-rag-assistant) (tag `v1.0-traditional-rag`) | Traditional RAG written directly on the Anthropic SDK and ChromaDB, no framework |
| [walmart-sales-forecast-agent](https://github.com/IE0005/walmart-sales-forecast-agent) | Random Forest demand forecaster + a hand-written Claude tool-use loop |
| **this repo** | Both combined into one agent, rebuilt on LangChain + LangGraph |

## Versions

Each stage is a git tag, so you can check out and compare any of them.

| Tag | Stage | What was added |
|---|---|---|
| `v2-langchain-rag` | V2 | The V1 RAG pipeline rebuilt with LangChain components and an LCEL chain |
| `v3-langgraph-agent` | V3 | LangGraph agent with five tools: RAG, SQL, forecasting, anomaly detection, sales history |
| `v4-eval-tracing` | V4 | Benchmarks + RAGAS evaluation, a retriever fix the evaluation found, LangSmith tracing |
| `v5-api-docker-azure` | V5 | FastAPI + Pydantic REST API, Docker image, Azure Container Apps deployment |

## Architecture

```mermaid
flowchart TD
    Q[Manager's question] --> A
    subgraph LangGraph state machine
        A[agent: Claude + bound tools] -->|tool calls| T[tools: ToolNode]
        T -->|budget left| A
        T -->|budget used up| F[finalize: answer with evidence so far]
        A -->|no tool calls: enough evidence| E[Answer]
        F --> E
    end
    T --> K[search_knowledge_base<br/>LangChain retriever + ChromaDB]
    T --> S[run_sql_query<br/>read-only SQLite]
    T --> H[query_sales_history]
    T --> P[forecast_demand<br/>Random Forest, R² 0.977]
    T --> D[detect_anomalies<br/>z-score]
```

### V2: RAG with LangChain (`retail_agent/knowledge_base.py`, `retriever.py`, `rag_chain.py`)

| Step | LangChain component | Why |
|---|---|---|
| Chunking | `MarkdownHeaderTextSplitter` on `#`/`##` | Chunks follow document sections, not arbitrary character windows; title and section go into metadata |
| Embeddings | `MiniLMEmbeddings`, a small `Embeddings` adapter over all-MiniLM-L6-v2 (ONNX) | Runs locally on CPU: no PyTorch, no GPU, no embedding API cost |
| Vector store | `langchain_chroma.Chroma`, persisted to `chroma_db/` | Persistent local index with metadata filtering |
| Retrieval | `StoreAwareRetriever(BaseRetriever)` | Embeddings can't tell "Store 20" from "Store 22", so a named store's profile is fetched with a metadata filter and other stores' profiles are dropped |
| Generation | LCEL: `retriever → prompt → ChatAnthropic → StrOutputParser` | Grounded-only prompt with source citations; returns the retrieved docs alongside the answer |

### V3: LangGraph agent (`retail_agent/tools.py`, `agent_graph.py`)

- **Tools** are plain Python functions with LangChain's `@tool` decorator. The function
  signature and docstring become the JSON schema Claude sees (function calling).
- **State** is a `TypedDict` holding the message list (`add_messages` reducer) and a
  `tool_rounds` counter.
- **Nodes**: `agent` (Claude with tools bound), `tools` (LangGraph's `ToolNode`, which runs
  parallel tool calls together) and `finalize`.
- **Conditional edges**: after `agent`, go to `tools` if Claude requested any, otherwise
  end. After `tools`, loop back to `agent` until the tool budget (6 rounds) is used up, then
  force a final answer. The "do I have enough evidence?" decision is Claude's: it stops
  calling tools when it can answer.
- **Errors go back to the model**: a bad store number or SQL error is returned as a tool
  result so Claude can correct itself, instead of crashing the run.
- **SQL safety**: one `SELECT`/`WITH` statement only, a read-only SQLite connection
  (`mode=ro`), a 5-second time limit and a 200-row cap.

### V4: Evaluation and tracing (`evaluation/`, `retail_agent/tracing.py`)

**Benchmarks**
- `evaluation/rag_questions.json`: 31 questions across policy, methodology, anomaly
  detection, holidays, markdowns, store formats, economics and store profiles. Each has
  a reference answer and the documents that contain it. One is deliberately out of scope,
  and one (Store 33) tests whether the assistant notices a contradiction between a store
  profile and the format guide.
- `evaluation/agent_questions.json`: 8 agent tasks with the tools a correct run must use,
  including a non-existent store the agent must report instead of inventing numbers.

**Three evaluation suites**

```bash
pip install -r requirements-eval.txt
python -m evaluation.run_eval retrieval          # free: no API key, no LLM calls
python -m evaluation.run_eval answers --limit 3  # RAGAS with Claude as judge (paid)
python -m evaluation.run_eval agent --limit 3    # agent tool selection (paid)
```

| Suite | Metrics |
|---|---|
| `retrieval` | hit rate@5, MRR, RAGAS ID-based context precision and recall (document level) |
| `answers` | RAGAS faithfulness, answer relevancy, LLM context recall; latency |
| `agent` | pass rate (required tools used, required facts mentioned), tool calls per task, latency |

**What the evaluation found.** The first retrieval run (V3 retriever) missed the right
document on 2 of 30 questions. A question about trusting a "sales trend" returned five
store profiles that mention "trend" and no policy document. The 45 near-identical store
profiles were crowding out the 8 reference documents. V4 searches the two separately:
reference documents always, and a store's profile only when the question names that store.

| Retrieval (30 questions) | V3 retriever | V4 retriever |
|---|---|---|
| Hit rate@5 | 0.967 | **1.000** |
| MRR | 0.950 | **0.983** |
| Context recall (RAGAS, ID-based) | 0.950 | **1.000** |
| Context precision (RAGAS, ID-based) | **0.553** | 0.492 |

Precision dropped because every question now gets five reference chunks. That trade is
deliberate: a missing document can't be recovered by the model, while an extra one can be
ignored. Full per-question results are in `evaluation/results/`. Both fixed cases are now
regression tests.

The `answers` and `agent` suites need an API key and haven't been run yet; their
results will be added to `evaluation/results/` once they are.

**RAGAS with Claude as judge.** RAGAS sets a sampling temperature on its judge model,
which current Claude models reject, so `JudgeChatAnthropic` removes sampling parameters
from each request.

**LangSmith tracing** is switched on with environment variables only:

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=lsv2_...
export LANGSMITH_PROJECT=retail-agentic-decision-assistant
```

Every LLM call, retrieval and tool call is then traced with inputs, outputs, latency and
tokens. Runs are named (`decision-agent`, `rag-answer`) and tagged by source (`app`,
`eval`) and version. When tracing is on, the Streamlit sidebar tells visitors their
questions are logged to the app owner's LangSmith project.

### V5: API, Docker and Azure (`api/`, `Dockerfile`, `deploy/azure/`)

The same `retail_agent` package now has two front ends: the Streamlit app and a FastAPI
service.

| Endpoint | What it does | Uses Claude |
|---|---|---|
| `GET /health` | Status, model, version, whether tracing is on | No |
| `POST /rag/ask` | Knowledge-base answer plus the excerpts it used | Yes |
| `POST /agent/ask` | Agent answer plus every tool call (name, arguments, output); optional `history` | Yes |
| `GET /stores/{store}/departments/{dept}/history` | Recent weekly sales and summary stats | No |
| `GET /stores/{store}/departments/{dept}/forecast` | Random Forest forecast | No |
| `GET /stores/{store}/departments/{dept}/anomalies` | Z-score anomaly check | No |

- **Pydantic validation**: requests are checked before any code runs. A store outside
  1–45, a forecast horizon over 39 weeks, an empty question or an unknown chat role gets a
  `422` naming the bad field. A store/department with no data gets a `404`.
- **Bring-your-own-key**: Claude endpoints read the caller's key from the
  `X-Anthropic-Api-Key` header, falling back to the server's `ANTHROPIC_API_KEY`;
  with neither, `401`.
- **Interactive docs** at `/docs` (OpenAPI).

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --reload       # http://localhost:8000/docs

curl "http://localhost:8000/stores/20/departments/5/forecast?horizon_weeks=4"
curl -X POST http://localhost:8000/agent/ask \
  -H "X-Anthropic-Api-Key: $ANTHROPIC_API_KEY" -H "Content-Type: application/json" \
  -d '{"question": "Does Store 20 need more inventory for Department 5 next month?"}'
```

**Docker.** One image runs either the API (default) or the Streamlit app. The knowledge
base index, SQLite database and embedding model are built into the image, so containers
start ready to serve. It runs as a non-root user and has a health check.

```bash
docker compose up --build    # API on :8000, Streamlit on :8501
```

**Azure Container Apps.** `deploy/azure/deploy.sh` creates a resource group, a container
registry, builds the image in Azure (`az acr build`, so no local Docker needed), and
deploys the API and the Streamlit app as two container apps with HTTPS ingress. They
scale to zero when idle. Both stay bring-your-own-key unless you set
`SERVER_ANTHROPIC_API_KEY`, which is stored as a Container Apps secret.

```bash
az login
az extension add --name containerapp --upgrade
ACR_NAME=<globally-unique-name> bash deploy/azure/deploy.sh
```

## Run locally

Requires Python 3.10+ (developed on 3.12).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Paste an Anthropic API key in the sidebar, or export `ANTHROPIC_API_KEY` before launching.
On first launch the app builds the store profiles, the Chroma index and a SQLite copy of
the sales data (about 30 seconds).

The default model is `claude-opus-5-5`; set `AGENT_MODEL` to use another.

Rebuild the index after changing a knowledge-base document:

```bash
python -m retail_agent.knowledge_base
```

### Tests

```bash
pip install -r requirements-api.txt -r requirements-eval.txt
pytest
```

The tests need no API key. Tool and retriever tests run on the real data. Graph and API
tests replace Claude with a scripted stand-in to check routing, the tool budget, error
handling, multi-turn history, request validation, auth and run tracing.

## Deploy to Streamlit Community Cloud

1. Go to https://share.streamlit.io and click **New app**.
2. Pick this repo, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python 3.12.
4. Deploy. No secrets needed: visitors bring their own API key.

For Docker or Azure, see [V5](#v5-api-docker-and-azure-api-dockerfile-deployazure) above.

## Data

Sales data is the [Walmart Recruiting Store Sales Forecasting](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting)
dataset (45 stores, weekly sales 2010–2012). Store profiles are generated from that data.
Policy and glossary documents are synthesized reference material written for this
project, not real Walmart policy.

## Limitations and next steps

- Retrieval is measured; answer quality and agent behaviour have benchmarks and scripts
  but haven't been scored yet (they need an API key).
- Store-wide RAG questions that name no store ("which store has the biggest holiday
  lift?") get no store profiles; in agent mode the SQL tool answers these.
- The forecast covers the dataset's test period (Nov 2012 – Jul 2013), not today's dates.
- The anomaly check is a simple z-score against a non-holiday baseline.
- The Docker image and Azure script were checked by running the same build and start
  commands in a clean Python 3.12 environment and by dry-running the script; the image
  itself hasn't been built with Docker or deployed to Azure yet.
