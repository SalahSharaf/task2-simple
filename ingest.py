"""Document ingestion and indexing."""
import os
from pathlib import Path
from typing import List

try:
    from pypdf import PdfReader
except ImportError:
    from PyPDF2 import PdfReader

try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings
import config
from tqdm import tqdm


def get_embedding_function():
    """Get embedding function using local model."""
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": False}
    )


def load_pdfs(data_dir: Path) -> List[Document]:
    """Load all PDF files from directory and extract pages as documents."""
    documents = []
    data_dir = Path(data_dir)

    if not data_dir.exists():
        print(f"Data directory {data_dir} does not exist. Creating it...")
        data_dir.mkdir(parents=True, exist_ok=True)
        print("Please add PDF files to the data directory.")
        return documents

    pdf_files = list(data_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {data_dir}")
        return documents

    for pdf_path in pdf_files:
        print(f"Loading {pdf_path.name} ...")
        reader = PdfReader(str(pdf_path))

        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if text.strip():
                doc = Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page_number": page_num,
                        "total_pages": len(reader.pages),
                    }
                )
                documents.append(doc)

        print(f"  -> {len(reader.pages)} pages loaded")

    return documents


def chunk_documents(documents: List[Document],
                   chunk_size: int = None,
                   chunk_overlap: int = None) -> List[Document]:
    """Split documents into chunks."""
    if chunk_size is None:
        chunk_size = config.CHUNK_SIZE
    if chunk_overlap is None:
        chunk_overlap = config.CHUNK_OVERLAP

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size * 4,
        chunk_overlap=chunk_overlap * 4,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)
    return chunks


def build_index(chunks: List[Document], persist: bool = True) -> Chroma:
    """Build vector index from chunks."""
    print(f"\nEmbedding {len(chunks)} chunks using '{config.EMBEDDING_PROVIDER}' provider ...")

    embed_fn = get_embedding_function()

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embed_fn,
        persist_directory=str(config.CHROMA_DB_PATH),
        collection_name="clinical_documents",
    )

    if persist:
        vectordb.persist()

    print(f"Done. Index saved to {config.CHROMA_DB_PATH}/")
    return vectordb


def rebuild_index() -> Chroma:
    """Full pipeline: load PDFs, chunk, and build index."""
    pages = load_pdfs(config.DATA_DIR)
    chunks = chunk_documents(pages)
    vectordb = build_index(chunks)
    print(f"\nIndex ready: {len(chunks)} chunks from {len(pages)} pages.")
    return vectordb, pages, chunks
