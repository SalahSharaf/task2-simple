"""Query and retrieval functions."""
from typing import List, Tuple
from langchain_chroma import Chroma
from langchain.schema import Document
import config
from ingest import get_embedding_function


def load_index() -> Chroma:
    """Load persisted vector index from disk."""
    embed_fn = get_embedding_function()

    vectordb = Chroma(
        persist_directory=str(config.CHROMA_DB_PATH),
        embedding_function=embed_fn,
        collection_name="clinical_documents",
    )
    return vectordb


def retrieve(vectordb: Chroma,
            query: str,
            k: int = None) -> List[Tuple[Document, float]]:
    """Retrieve top-k most relevant documents for a query."""
    if k is None:
        k = config.DEFAULT_TOP_K

    results = vectordb.similarity_search_with_relevance_scores(query, k=k)
    return results
