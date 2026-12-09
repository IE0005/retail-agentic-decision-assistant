"""V4: evaluate retrieval, answers and the agent against fixed benchmarks.

    python -m evaluation.run_eval retrieval     # free: no API key, no LLM calls
    python -m evaluation.run_eval answers       # RAGAS LLM-judged metrics (needs ANTHROPIC_API_KEY)
    python -m evaluation.run_eval agent         # agent tool-selection check (needs ANTHROPIC_API_KEY)

Benchmarks:
- evaluation/rag_questions.json: 31 questions with reference answers and the
  knowledge-base documents that contain the answer (one is out of scope).
- evaluation/agent_questions.json: 8 agent tasks with the tools a correct
  run must use.

Results are written to evaluation/results/ as JSON (per question) and
Markdown (summary).

Cost: `answers` makes one RAG call per question plus several judge calls
per question (RAGAS breaks answers into claims and checks each one).
`agent` makes several model calls per task. Try `--limit 3` first.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from statistics import mean

from langchain_anthropic import ChatAnthropic
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    IDBasedContextPrecision,
    IDBasedContextRecall,
    LLMContextRecall,
    ResponseRelevancy,
)

from retail_agent.config import MODEL, get_api_key
from retail_agent.knowledge_base import MiniLMEmbeddings, ensure_knowledge_base_built
from retail_agent.rag_chain import answer_question, get_retriever

HERE = Path(__file__).parent
RESULTS = HERE / "results"
TOP_K = 5


def load(name: str) -> list[dict]:
    return json.loads((HERE / name).read_text())


def unique_sources(docs) -> list[str]:
    """Retrieved chunks -> distinct source documents, in rank order."""
    seen: list[str] = []
    for d in docs:
        if d.metadata["source"] not in seen:
            seen.append(d.metadata["source"])
    return seen


def write_results(name: str, rows: list[dict], summary: dict, notes: str = "") -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    lines = [f"# {name} evaluation", "", notes, "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary.items()]
    (RESULTS / f"{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nPer-question results: {RESULTS / (name + '.json')}")


# --------------------------------------------------------------------------- retrieval


def eval_retrieval(limit: int | None) -> None:
    """Score retrieval against the labelled source documents. Deterministic, free.

    - hit_rate@5: share of questions where at least one correct document is retrieved
    - MRR: 1 / rank of the first correct document (0 if none), averaged
    - RAGAS ID-based context precision: share of retrieved documents that are correct
    - RAGAS ID-based context recall: share of correct documents that were retrieved
    """
    ensure_knowledge_base_built()
    retriever = get_retriever(k=TOP_K)
    questions = [q for q in load("rag_questions.json") if q["reference_sources"]][:limit]

    rows, samples = [], []
    for q in questions:
        retrieved = unique_sources(retriever.invoke(q["question"]))
        wanted = set(q["reference_sources"])
        first_hit = next((i for i, s in enumerate(retrieved, 1) if s in wanted), None)
        rows.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "expected": q["reference_sources"],
                "retrieved": retrieved,
                "hit": first_hit is not None,
                "reciprocal_rank": 1 / first_hit if first_hit else 0.0,
            }
        )
        samples.append(
            SingleTurnSample(
                user_input=q["question"],
                retrieved_context_ids=retrieved,
                reference_context_ids=q["reference_sources"],
            )
        )

    ragas = evaluate(
        EvaluationDataset(samples),
        metrics=[IDBasedContextPrecision(), IDBasedContextRecall()],
        show_progress=False,
    ).to_pandas()
    for row, (_, r) in zip(rows, ragas.iterrows()):
        row["context_precision"] = round(float(r["id_based_context_precision"]), 3)
        row["context_recall"] = round(float(r["id_based_context_recall"]), 3)

    summary = {
        "questions": len(rows),
        "hit_rate@5": round(mean(r["hit"] for r in rows), 3),
        "MRR": round(mean(r["reciprocal_rank"] for r in rows), 3),
        "context_precision (RAGAS, ID-based)": round(mean(r["context_precision"] for r in rows), 3),
        "context_recall (RAGAS, ID-based)": round(mean(r["context_recall"] for r in rows), 3),
    }
    misses = [r["id"] for r in rows if r["context_recall"] < 1]
    write_results(
        "retrieval",
        rows,
        summary,
        f"Top-{TOP_K} chunks, scored at document level. Questions missing at least one "
        f"expected document: {', '.join(misses) or 'none'}.",
    )


# --------------------------------------------------------------------------- answers


class JudgeChatAnthropic(ChatAnthropic):
    """Claude as a RAGAS judge.

    RAGAS sets a sampling `temperature` on the judge model, which current Claude
    models reject. Drop sampling parameters from every request instead.
    """

    def _get_request_payload(self, input_, *, stop=None, **kwargs) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        for key in ("temperature", "top_p", "top_k"):
            payload.pop(key, None)
        return payload


def get_judge() -> LangchainLLMWrapper:
    judge = JudgeChatAnthropic(
        model=os.environ.get("EVAL_JUDGE_MODEL", MODEL),
        max_tokens=16000,
        effort="low",
        api_key=get_api_key(),
    )
    return LangchainLLMWrapper(judge, bypass_temperature=True, bypass_n=True)


def eval_answers(limit: int | None) -> None:
    """Generate answers with the V2 RAG chain, then score them with RAGAS (Claude as judge).

    - faithfulness: share of the answer's claims supported by the retrieved context
    - answer_relevancy: how directly the answer addresses the question
    - context_recall (LLM): share of the reference answer's claims found in the context
    """
    ensure_knowledge_base_built()
    get_api_key()  # fail fast before any work
    questions = load("rag_questions.json")[:limit]

    rows, samples = [], []
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q['question']}")
        start = time.monotonic()
        result = answer_question(q["question"], source="eval")
        rows.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "answer": result.answer,
                "latency_s": round(time.monotonic() - start, 1),
            }
        )
        samples.append(
            SingleTurnSample(
                user_input=q["question"],
                response=result.answer,
                retrieved_contexts=[d.page_content for d in result.docs],
                reference=q["reference"],
            )
        )

    scores = evaluate(
        EvaluationDataset(samples),
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextRecall()],
        llm=get_judge(),
        embeddings=LangchainEmbeddingsWrapper(MiniLMEmbeddings()),
    ).to_pandas()
    metric_cols = [c for c in scores.columns if c in {"faithfulness", "answer_relevancy", "context_recall"}]
    for row, (_, r) in zip(rows, scores.iterrows()):
        for c in metric_cols:
            row[c] = None if r[c] != r[c] else round(float(r[c]), 3)  # NaN -> None

    def avg(col):
        vals = [r[col] for r in rows if r.get(col) is not None]
        return round(mean(vals), 3) if vals else "n/a"

    summary = {"questions": len(rows), **{c: avg(c) for c in metric_cols}}
    summary["median latency (s)"] = sorted(r["latency_s"] for r in rows)[len(rows) // 2]
    write_results("answers", rows, summary, f"Generator and judge: {MODEL}. Embeddings: all-MiniLM-L6-v2.")


# --------------------------------------------------------------------------- agent


def eval_agent(limit: int | None) -> None:
    """Run each agent task and check that the agent used the tools the task needs."""
    from retail_agent.agent_graph import stream_agent

    get_api_key()
    tasks = load("agent_questions.json")[:limit]
    rows = []
    for i, t in enumerate(tasks, 1):
        print(f"[{i}/{len(tasks)}] {t['question']}")
        start = time.monotonic()
        calls, answer = [], ""
        for event in stream_agent(t["question"], source="eval"):
            if event.kind == "tool_call":
                calls.append(event.tool_call.name)
            elif event.kind == "answer":
                answer = event.text
        used = set(calls)
        passed = set(t.get("required_tools", [])) <= used
        if t.get("required_any_of"):
            passed = passed and bool(used & set(t["required_any_of"]))
        for phrase in t.get("answer_must_mention", []):
            passed = passed and phrase.lower() in answer.lower()
        rows.append(
            {
                "id": t["id"],
                "question": t["question"],
                "tools_called": calls,
                "passed": passed,
                "answer": answer,
                "latency_s": round(time.monotonic() - start, 1),
            }
        )

    summary = {
        "tasks": len(rows),
        "pass rate (required tools used)": round(mean(r["passed"] for r in rows), 3),
        "avg tool calls per task": round(mean(len(r["tools_called"]) for r in rows), 1),
        "median latency (s)": sorted(r["latency_s"] for r in rows)[len(rows) // 2],
    }
    write_results("agent", rows, summary, f"Model: {MODEL}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", choices=["retrieval", "answers", "agent"])
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = parser.parse_args()
    {"retrieval": eval_retrieval, "answers": eval_answers, "agent": eval_agent}[args.suite](args.limit)


if __name__ == "__main__":
    asyncio.set_event_loop_policy(None)
    main()
