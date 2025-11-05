from __future__ import annotations

import hashlib
import os
from typing import List, Optional, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma


def _hash_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def get_persist_dir(base_dir: str, video_id: str, salt: Optional[str] = None) -> str:
    key = _hash_key(video_id + (salt or ""))
    persist_dir = os.path.join(base_dir, key)
    os.makedirs(persist_dir, exist_ok=True)
    return persist_dir


def build_vectorstore(
    documents: List[Document],
    embedding,
    persist_directory: str,
    collection_name: Optional[str] = None,
) -> Tuple[Chroma, any]:
    """Create or update a Chroma vectorstore from documents and return (store, retriever)."""
    collection = collection_name or "youtube_rag"
    
    # Check if collection exists, if not create with documents
    try:
        vs = Chroma(
            collection_name=collection,
            embedding_function=embedding,
            persist_directory=persist_directory,
        )
        # Try to get existing count
        try:
            existing = vs._collection.count()
            if existing > 0 and documents:
                # Collection exists with data, add new documents
                vs.add_documents(documents)
        except Exception:
            # Collection might not exist yet, add documents
            if documents:
                vs.add_documents(documents)
    except Exception as e:
        # If connection fails, try creating fresh
        if "tenant" in str(e).lower() or "connect" in str(e).lower():
            # Create new Chroma instance, which will initialize tenant/database
            vs = Chroma.from_documents(
                documents=documents if documents else [Document(page_content="init", metadata={})],
                embedding=embedding,
                collection_name=collection,
                persist_directory=persist_directory,
            )
            # Remove init document if we used it
            if not documents:
                try:
                    vs._collection.delete(where={"metadata": {}})
                except Exception:
                    pass
        else:
            raise

    try:
        vs.persist()
    except Exception:
        # Some Chroma versions don't have persist or auto-persist
        pass

    retriever = vs.as_retriever(search_kwargs={"k": 6})
    return vs, retriever
