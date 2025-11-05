from __future__ import annotations

from typing import List, Literal, Optional

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)


ChunkMethod = Literal["recursive", "token"]


def chunk_text(
    text: str,
    method: ChunkMethod = "recursive",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    separators: Optional[list[str]] = None,
    tokenizer: Optional[str] = None,
    source: Optional[str] = None,
) -> List[Document]:
    """Split text into semantically coherent chunks and return LangChain Documents.

    - method="recursive": RecursiveCharacterTextSplitter with custom separators
    - method="token": TokenTextSplitter by token count (requires tiktoken for OpenAI or defaults)

    Each Document will include metadata: {chunk_id, source, start_idx, end_idx}
    """
    if not text:
        return []

    separators = separators or ["\n\n", "\n", ". ", "? ", "! ", ", ", " "]

    if method == "token":
        splitter = TokenTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoding_name=tokenizer or "cl100k_base",
        )
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
        )

    raw_chunks = splitter.split_text(text)

    # Compute character spans by incremental search to enhance citations
    docs: List[Document] = []
    cursor = 0
    for i, chunk in enumerate(raw_chunks):
        # find chunk in text starting from cursor (best-effort)
        start = text.find(chunk, cursor)
        if start == -1:
            start = max(0, cursor)
        end = start + len(chunk)
        cursor = end

        docs.append(
            Document(
                page_content=chunk,
                metadata={
                    "chunk_id": i,
                    "source": source,
                    "start_idx": start,
                    "end_idx": end,
                },
            )
        )

    return docs
