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
| *planned* | V4 | Evaluation (RAGAS) and tracing (LangSmith) |
| *planned* | V5 | FastAPI + Pydantic API, Docker, Azure deployment |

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
pip install pytest
pytest
```

The tests need no API key. Tool and retriever tests run on the real data. Graph tests
replace Claude with a scripted stand-in to check routing, the tool budget, error handling
and multi-turn history.

## Deploy to Streamlit Community Cloud

1. Go to https://share.streamlit.io and click **New app**.
2. Pick this repo, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python 3.12.
4. Deploy. No secrets needed: visitors bring their own API key.

## Data

Sales data is the [Walmart Recruiting Store Sales Forecasting](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting)
dataset (45 stores, weekly sales 2010–2012). Store profiles are generated from that data.
Policy and glossary documents are synthesized reference material written for this
project, not real Walmart policy.

## Limitations and next steps

- Answer quality hasn't been measured yet. V4 adds a benchmark of retail questions with
  RAGAS (retrieval relevance, faithfulness) and LangSmith tracing.
- The forecast covers the dataset's test period (Nov 2012 – Jul 2013), not today's dates.
- The anomaly check is a simple z-score against a non-holiday baseline.
