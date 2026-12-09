"""V2 ingestion: load the markdown knowledge base, chunk it, embed it, store it.

This is the LangChain version of retail-rag-assistant's ingest.py. The
design choices are the same (section-aware chunks, local MiniLM embeddings,
persistent Chroma), but each step is now a standard LangChain component:

    markdown files --MarkdownHeaderTextSplitter--> Documents
                   --MiniLMEmbeddings-->           vectors
                   --langchain_chroma.Chroma-->    chroma_db/
"""
from __future__ import annotations

import subprocess
import sys

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

from .config import CHROMA_DIR, COLLECTION_NAME, DOCS_DIR, ROOT, STORE_PROFILES_DIR

try:
    import fcntl  # Mac/Linux only, which includes Streamlit Community Cloud
except ImportError:
    fcntl = None


class MiniLMEmbeddings(Embeddings):
    """all-MiniLM-L6-v2 run locally through ONNX Runtime.

    LangChain's vector stores expect an `Embeddings` object with
    embed_documents/embed_query. This adapter wraps the same ONNX MiniLM
    model Chroma uses by default, so there is no PyTorch dependency, no
    GPU, and no embedding API cost.
    """

    def __init__(self):
        self._model = ONNXMiniLM_L6_V2()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "title"), ("##", "section")],
    strip_headers=True,
)


def load_documents() -> list[Document]:
    """Split every knowledge-base file along its ## sections.

    Each chunk keeps the document title in its text, because a retrieved
    chunk arrives without the rest of its document around it.
    """
    docs: list[Document] = []
    for path in sorted(DOCS_DIR.rglob("*.md")):
        source = str(path.relative_to(DOCS_DIR))
        for chunk in _splitter.split_text(path.read_text()):
            title = chunk.metadata.get("title", source)
            section = chunk.metadata.get("section", "(intro)")
            docs.append(
                Document(
                    page_content=f"# {title}\n\n## {section}\n\n{chunk.page_content}",
                    metadata={"source": source, "title": title, "section": section},
                )
            )
    return docs


def build_vector_store() -> Chroma:
    """(Re)build the persistent Chroma index from scratch.

    Resets the collection through Chroma rather than deleting chroma_db/ on
    disk: Chroma keeps one client per path open in-process, and deleting its
    files underneath it leaves that client writing to a missing database.
    """
    docs = load_documents()
    store = get_vector_store()
    store.reset_collection()
    store.add_documents(docs, ids=[f"{d.metadata['source']}::{i}" for i, d in enumerate(docs)])
    print(f"Indexed {len(docs)} chunks from {len({d.metadata['source'] for d in docs})} documents")
    return store


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=MiniLMEmbeddings(),
        persist_directory=str(CHROMA_DIR),
    )


def ensure_knowledge_base_built() -> None:
    """Build store profiles and the index on a cold start, once.

    Streamlit Community Cloud only installs requirements and runs the main
    file, so the app has to bootstrap its own index. The file lock stops
    concurrent sessions from building at the same time.
    """
    lock_path = ROOT / ".kb_build.lock"
    with open(lock_path, "w") as lock_file:
        if fcntl is not None:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
        if not any(STORE_PROFILES_DIR.glob("*.md")):
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "build_store_profiles.py")], check=True
            )
        try:
            empty = get_vector_store()._collection.count() == 0
        except Exception:
            empty = True
        if empty:
            build_vector_store()


if __name__ == "__main__":
    build_vector_store()
