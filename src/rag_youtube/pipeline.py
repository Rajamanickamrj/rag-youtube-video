from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

from .transcript import fetch_transcript, extract_video_id
from .chunking import chunk_text
from .embeddings import get_hf_embeddings
from .vectorstore import build_vectorstore, get_persist_dir
from .llm import get_local_hf_llm, get_llama_cpp_llm


@dataclass
class RAGConfig:
    chunk_method: str = "recursive"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_cache_dir: Optional[str] = None
    # LLM backend selection
    llm_backend: str = "transformers"  # or "llama_cpp"
    llm_model: str = "google/flan-t5-small"  # transformers model name
    # llama.cpp specific
    llama_model_path: Optional[str] = None
    llama_n_ctx: int = 4096
    llama_n_threads: Optional[int] = None
    llama_n_gpu_layers: int = 0
    # generation params
    temperature: float = 0.1
    max_new_tokens: int = 512
    top_k: int = 6
    include_context: bool = False
    persist_base_dir: str = ".chroma"


def index_video(url: str, cfg: RAGConfig):
    text, items = fetch_transcript(url)
    video_id = extract_video_id(url)
    docs = chunk_text(
        text,
        method=cfg.chunk_method,  # type: ignore[arg-type]
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        source=video_id,
    )

    emb = get_hf_embeddings(cfg.embedding_model, cache_dir=cfg.embedding_cache_dir)

    persist_dir = get_persist_dir(os.path.abspath(cfg.persist_base_dir), video_id, salt=f"{cfg.chunk_method}-{cfg.chunk_size}-{cfg.chunk_overlap}-{cfg.embedding_model}")
    vs, retriever = build_vectorstore(docs, emb, persist_dir)
    return {
        "video_id": video_id,
        "text": text,
        "docs": docs,
        "retriever": retriever,
        "persist_dir": persist_dir,
        "items": items,
    }


def _make_summary_prompt() -> PromptTemplate:
    template = (
        "You are a helpful assistant. Summarize the following content from a YouTube video "
        "concisely for a general audience. Focus on key points, structure, and any actionable takeaways.\n\n"
        "Context:\n{context}\n\n"
        "Write a cohesive summary in 5-8 sentences."
    )
    return PromptTemplate.from_template(template)


def summarize_with_retrieval(
    question: str,
    retriever,
    llm,
    top_k: int = 6,
) -> Tuple[str, List[Document]]:
    docs: List[Document] = retriever.invoke(question)[:top_k]
    ctx = "\n\n".join([d.page_content for d in docs])
    prompt = _make_summary_prompt()
    final_prompt = prompt.format(context=ctx)
    summary = llm.invoke(final_prompt)
    if isinstance(summary, str):
        out = summary
    else:
        # langchain LLMs may return different types; enforce string
        out = str(summary)
    return out, docs


def summarize_video(url: str, cfg: Optional[RAGConfig] = None) -> Dict:
    cfg = cfg or RAGConfig()
    state = index_video(url, cfg)
    retriever = state["retriever"]

    if cfg.llm_backend == "llama_cpp":
        if cfg.llama_model_path:
            model_path = cfg.llama_model_path
            if os.path.isdir(model_path):
                model_path = _auto_find_gguf(model_hint="phi3", base_dir=model_path)
        else:
            model_path = _auto_find_gguf(model_hint="phi3", base_dir=os.path.expanduser("~/.cache/huggingface"))
        llm = get_llama_cpp_llm(
            model_path=model_path,
            n_ctx=cfg.llama_n_ctx,
            n_threads=cfg.llama_n_threads,
            n_gpu_layers=cfg.llama_n_gpu_layers,
            temperature=cfg.temperature,
            max_tokens=cfg.max_new_tokens,
        )
    else:
        llm = get_local_hf_llm(cfg.llm_model, max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature)
    question = "Provide a comprehensive summary of the video."
    summary, docs = summarize_with_retrieval(question, retriever, llm, top_k=cfg.top_k)

    result = {
        "video_id": state["video_id"],
        "summary": summary,
        "retriever": retriever,
    }
    if cfg.include_context:
        result["context_docs"] = [
            {
                "chunk_id": d.metadata.get("chunk_id"),
                "content": d.page_content,
                "start_idx": d.metadata.get("start_idx"),
                "end_idx": d.metadata.get("end_idx"),
            }
            for d in docs
        ]
    return result


def answer_question(url: str, question: str, cfg: Optional[RAGConfig] = None) -> Dict:
    cfg = cfg or RAGConfig()
    state = index_video(url, cfg)
    retriever = state["retriever"]
    if cfg.llm_backend == "llama_cpp":
        if cfg.llama_model_path:
            model_path = cfg.llama_model_path
            if os.path.isdir(model_path):
                model_path = _auto_find_gguf(model_hint="phi3", base_dir=model_path)
        else:
            model_path = _auto_find_gguf(model_hint="phi3", base_dir=os.path.expanduser("~/.cache/huggingface"))
        llm = get_llama_cpp_llm(
            model_path=model_path,
            n_ctx=cfg.llama_n_ctx,
            n_threads=cfg.llama_n_threads,
            n_gpu_layers=cfg.llama_n_gpu_layers,
            temperature=cfg.temperature,
            max_tokens=cfg.max_new_tokens,
        )
    else:
        llm = get_local_hf_llm(cfg.llm_model, max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature)

    # Build a QA prompt that stays grounded in retrieved context
    qa_template = (
        "You are a helpful assistant answering questions about a YouTube video based only on the provided context.\n"
        "If the answer is not contained in the context, say you don't know.\n\n"
        "Question: {question}\n\nContext:\n{context}\n\nAnswer concisely."
    )
    prompt = PromptTemplate.from_template(qa_template)

    docs: List[Document] = retriever.invoke(question)[: cfg.top_k]
    ctx = "\n\n".join([d.page_content for d in docs])
    final_prompt = prompt.format(question=question, context=ctx)
    answer = llm.invoke(final_prompt)
    return {
        "answer": str(answer),
        "context_docs": [
            {
                "chunk_id": d.metadata.get("chunk_id"),
                "content": d.page_content,
                "start_idx": d.metadata.get("start_idx"),
                "end_idx": d.metadata.get("end_idx"),
            }
            for d in docs
        ],
    }


def _auto_find_gguf(model_hint: str, base_dir: Optional[str] = None) -> str:
    """Best-effort search for a GGUF file containing model_hint under base_dir.

    Defaults base_dir to the user's huggingface cache. On Windows, also checks
    C:\\Users\\<user>\\.cache\\huggingface if provided elsewhere.
    """
    candidates: List[str] = []
    search_dirs = []
    if base_dir:
        search_dirs.append(base_dir)
    # Windows path from user request
    user_home = os.path.expanduser("~")
    search_dirs.append(os.path.join(user_home, ".cache", "huggingface"))
    # Also include the path from the user request explicitly
    search_dirs.append(r"C:\\Users\\manic\\.cache\\huggingface")

    # Prioritize known HF hub repo folders if present
    prioritized = [
        os.path.join(r"C:\\Users\\manic\\.cache\\huggingface", "hub", "models--microsoft--Phi-3-mini-4k-instruct-gguf"),
        os.path.join(user_home, ".cache", "huggingface", "hub", "models--microsoft--Phi-3-mini-4k-instruct-gguf"),
    ]
    for p in prioritized:
        if os.path.isdir(p):
            search_dirs.insert(0, p)

    for root_dir in search_dirs:
        if not os.path.isdir(root_dir):
            continue
        for root, _dirs, files in os.walk(root_dir):
            for f in files:
                fname_lower = f.lower()
                # Match phi3, phi-3, or microsoft/phi variants
                if fname_lower.endswith(".gguf") and ("phi" in fname_lower or "instruct" in fname_lower):
                    candidates.append(os.path.join(root, f))
    if not candidates:
        raise FileNotFoundError(
            f"No GGUF model containing '{model_hint}' found under: {search_dirs}. "
            f"Please set RAGConfig.llama_model_path to your phi3 gguf file."
        )
    # Prefer Q4 variants if present
    q4 = [c for c in candidates if "q4" in os.path.basename(c).lower()]
    return q4[0] if q4 else candidates[0]
