from __future__ import annotations

from typing import Optional

from langchain_community.embeddings import HuggingFaceEmbeddings


def get_hf_embeddings(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> HuggingFaceEmbeddings:
    """Return a LangChain-compatible HuggingFaceEmbeddings instance.

    model_name examples:
      - sentence-transformers/all-MiniLM-L6-v2 (fast, small)
      - sentence-transformers/all-mpnet-base-v2 (higher quality, slower)
    device: "cpu" or "cuda" (auto-detect if None)
    cache_dir: optional path to Hugging Face cache repo folder (e.g., ...\hub\models--sentence-transformers--all-MiniLM-L6-v2)
    """
    model_kwargs = {}
    if device:
        model_kwargs["device"] = device
    # Don't pass cache_folder via model_kwargs to avoid conflict
    # LangChain's HuggingFaceEmbeddings has its own cache_folder parameter
    encode_kwargs = {"normalize_embeddings": True}
    
    kwargs = {
        "model_name": model_name,
        "model_kwargs": model_kwargs,
        "encode_kwargs": encode_kwargs,
    }
    if cache_dir:
        kwargs["cache_folder"] = cache_dir
    
    return HuggingFaceEmbeddings(**kwargs)
