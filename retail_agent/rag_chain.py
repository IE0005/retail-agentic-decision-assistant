"""V2: the retail RAG pipeline rebuilt as a LangChain (LCEL) chain.

    question
       ├──> StoreAwareRetriever ──> format_docs ──┐
       └──────────────────────────────────────────┴──> prompt ──> ChatAnthropic ──> text

`build_rag_chain` returns both the answer and the retrieved documents, so
the UI can show what the answer was based on.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

from .config import get_llm
from .knowledge_base import get_vector_store
from .retriever import StoreAwareRetriever
from .tracing import run_config

SYSTEM_PROMPT = """You are a retail operations knowledge assistant. Answer using ONLY the
knowledge base excerpts in the user's message, never general knowledge.

- Cite the source document for each fact as (Source: <filename>).
- If the excerpts don't contain enough information, say so plainly instead of guessing.
- If excerpts conflict, point out the conflict rather than silently picking one.
- Keep answers concise and direct."""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Knowledge base excerpts:\n\n{context}\n\n---\n\nQuestion: {question}"),
    ]
)


def format_docs(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(
        f"[Excerpt {i} — Source: {d.metadata['source']}]\n{d.page_content}"
        for i, d in enumerate(docs, 1)
    )


def get_retriever(k: int = 5) -> StoreAwareRetriever:
    return StoreAwareRetriever(vector_store=get_vector_store(), k=k)


def build_rag_chain(api_key: str | None = None, k: int = 5):
    """question (str) -> {"question", "docs", "answer"}"""
    answer_chain = (
        RunnablePassthrough.assign(context=RunnableLambda(lambda x: format_docs(x["docs"])))
        | PROMPT
        | get_llm(api_key, effort="low")
        | StrOutputParser()
    )
    return RunnableParallel(
        question=RunnablePassthrough(), docs=get_retriever(k)
    ).assign(answer=answer_chain)


@dataclass
class RagAnswer:
    answer: str
    docs: list = field(default_factory=list)


def answer_question(question: str, api_key: str | None = None, source: str = "app") -> RagAnswer:
    result = build_rag_chain(api_key).invoke(question, config=run_config("rag-answer", source))
    return RagAnswer(answer=result["answer"], docs=result["docs"])
