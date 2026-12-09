"""A LangChain retriever that searches reference docs and store profiles separately.

The knowledge base has two kinds of documents: 8 reference documents
(policies, methodology, glossaries) and 45 near-identical store profiles.
Searched together, the profiles crowd out the reference docs: a question
about trusting a "sales trend" matched five profiles that mention "trend"
and missed the replenishment policy entirely (see evaluation/results/).

So retrieval runs in two lanes:
- reference lane: top-k over reference documents only, always.
- store lane: when the question names a store ("Store 20"), that store's
  profile is fetched with a metadata filter. Dense embeddings can't tell
  "Store 20" from "Store 22", so similarity search alone would return the
  wrong store's profile.

Questions that don't name a store get no profiles; store-wide comparisons
("which store sells the most?") are what the agent's SQL tool is for.
"""
from __future__ import annotations

import re
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from .config import DOCS_DIR

STORE_PATTERN = re.compile(r"\bstores?\s*#?\s*(\d{1,2})\b", re.IGNORECASE)
EXTRA_STORE_PATTERN = re.compile(r"\b(?:and|&|vs\.?|versus|,)\s*#?\s*(\d{1,2})\b", re.IGNORECASE)
CHUNKS_PER_STORE_PROFILE = 4  # intro + 3 "##" sections


@lru_cache(maxsize=1)
def reference_sources() -> list[str]:
    return sorted(
        str(p.relative_to(DOCS_DIR))
        for p in DOCS_DIR.rglob("*.md")
        if not p.relative_to(DOCS_DIR).parts[0] == "store_profiles"
    )


def stores_named(query: str) -> list[int]:
    """Store numbers in a question: "Store 4 and Store 5", "Stores 4 and 5", "store #12"."""
    ids = {int(n) for n in STORE_PATTERN.findall(query)}
    if ids:
        ids |= {int(n) for n in EXTRA_STORE_PATTERN.findall(query)}
    return sorted(n for n in ids if 1 <= n <= 45)


def _with_score(doc: Document, score: float) -> Document:
    doc.metadata = {**doc.metadata, "distance": round(float(score), 4)}
    return doc


class StoreAwareRetriever(BaseRetriever):
    vector_store: Chroma
    k: int = 5

    def _search(self, query: str, k: int, sources: list[str]) -> list[Document]:
        where = {"source": sources[0]} if len(sources) == 1 else {"source": {"$in": sources}}
        return [
            _with_score(d, s)
            for d, s in self.vector_store.similarity_search_with_score(query, k=k, filter=where)
        ]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        store_docs: list[Document] = []
        for n in stores_named(query):
            store_docs += self._search(
                query, CHUNKS_PER_STORE_PROFILE, [f"store_profiles/store_{n:02d}.md"]
            )
        return store_docs + self._search(query, self.k, reference_sources())
