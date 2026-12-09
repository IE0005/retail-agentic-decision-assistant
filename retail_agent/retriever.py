"""A LangChain retriever that adds metadata filtering for store questions.

Dense embeddings can't tell "Store 20" from "Store 22": the numbers embed
almost identically, so plain similarity search for a Store 20 question
fills its top-k with other stores' profiles. When the question names a
store, this retriever pulls that store's profile with a metadata filter
and drops other stores' profiles from the similarity results.
"""
from __future__ import annotations

import re

from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

STORE_PATTERN = re.compile(r"\bstore\s*#?\s*(\d{1,2})\b", re.IGNORECASE)
CHUNKS_PER_STORE_PROFILE = 4  # intro + 3 "##" sections


def _with_score(doc: Document, score: float) -> Document:
    doc.metadata = {**doc.metadata, "distance": round(float(score), 4)}
    return doc


class StoreAwareRetriever(BaseRetriever):
    vector_store: Chroma
    k: int = 5

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        similar = [
            _with_score(d, s)
            for d, s in self.vector_store.similarity_search_with_score(query, k=self.k)
        ]

        store_ids = sorted({int(n) for n in STORE_PATTERN.findall(query)})
        if not store_ids:
            return similar

        wanted = {f"store_profiles/store_{n:02d}.md" for n in store_ids}
        store_docs: list[Document] = []
        for source in sorted(wanted):
            store_docs.extend(
                _with_score(d, s)
                for d, s in self.vector_store.similarity_search_with_score(
                    query, k=CHUNKS_PER_STORE_PROFILE, filter={"source": source}
                )
            )

        general = [
            d
            for d in similar
            if not d.metadata["source"].startswith("store_profiles/")
            or d.metadata["source"] in wanted
        ]
        seen = {(d.metadata["source"], d.metadata["section"]) for d in store_docs}
        return store_docs + [
            d for d in general if (d.metadata["source"], d.metadata["section"]) not in seen
        ]
