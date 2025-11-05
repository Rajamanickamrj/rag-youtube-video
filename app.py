from __future__ import annotations

import os
import time
from dataclasses import asdict
from typing import Dict, List

import streamlit as st

from src.rag_youtube.pipeline import RAGConfig, index_video, summarize_video, answer_question

st.set_page_config(page_title="YouTube RAG Summarizer", page_icon="🎬", layout="wide")


def get_cfg_from_sidebar() -> RAGConfig:
    st.sidebar.header("Configuration")
    chunk_method = st.sidebar.selectbox("Chunking method", ["recursive", "token"], index=0)
    # Ensure default aligns with step/min to avoid UI slider warnings
    chunk_size = st.sidebar.slider("Chunk size", 256, 2048, 1024, 64)
    chunk_overlap = st.sidebar.slider("Chunk overlap", 0, 800, 200, 20)
    embedding_model = st.sidebar.text_input("Embedding model", "sentence-transformers/all-MiniLM-L6-v2")
    embedding_cache_dir = st.sidebar.text_input(
        "Embedding cache dir (optional)",
        value=r"C:\\Users\\manic\\.cache\\huggingface\\hub\\models--sentence-transformers--all-MiniLM-L6-v2",
        help="Point to your HF cache repo folder if you want to pin a specific local copy.",
    )

    st.sidebar.markdown("---")
    llm_backend = st.sidebar.selectbox("LLM backend", ["transformers", "llama_cpp"], index=1)
    temperature = st.sidebar.slider("Temperature", 0.0, 1.5, 0.1, 0.05)
    max_new_tokens = st.sidebar.slider("Max new tokens", 64, 2048, 512, 32)

    llm_model = "google/flan-t5-small"
    llama_model_path = None
    llama_n_ctx = 4096
    llama_n_threads = None
    llama_n_gpu_layers = 0

    if llm_backend == "transformers":
        llm_model = st.sidebar.text_input("Transformers model", "google/flan-t5-small")
    else:
        llama_model_path = st.sidebar.text_input(
            "GGUF model path",
            value=r"C:\\Users\\manic\\.cache\\huggingface\\hub\\models--microsoft--Phi-3-mini-4k-instruct-gguf",
            help="Full path to a .gguf file (Phi-3 Q4), or a directory to auto-discover.",
        )
        llama_n_ctx = st.sidebar.slider("llama.cpp context (n_ctx)", 1024, 8192, 4096, 256)
        llama_n_gpu_layers = st.sidebar.number_input("llama.cpp n_gpu_layers", min_value=0, max_value=128, value=0)
        llama_n_threads = st.sidebar.number_input("llama.cpp n_threads (0=auto)", min_value=0, max_value=256, value=0)
        if llama_n_threads == 0:
            llama_n_threads = None

    st.sidebar.markdown("---")
    top_k = st.sidebar.slider("Top-K retrieve", 1, 12, 6, 1)
    include_context = st.sidebar.checkbox("Show retrieved chunks", value=True)
    persist_base_dir = st.sidebar.text_input("Chroma persist dir", ".chroma")

    # Guard: overlap should be less than chunk size
    _chunk_overlap = min(chunk_overlap, max(0, chunk_size - 1))

    return RAGConfig(
        chunk_method=chunk_method,
        chunk_size=chunk_size,
        chunk_overlap=_chunk_overlap,
        embedding_model=embedding_model,
        embedding_cache_dir=embedding_cache_dir if embedding_cache_dir.strip() else None,
        llm_backend=llm_backend,
        llm_model=llm_model,
        llama_model_path=llama_model_path,
        llama_n_ctx=llama_n_ctx,
        llama_n_threads=llama_n_threads,
        llama_n_gpu_layers=llama_n_gpu_layers,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        top_k=top_k,
        include_context=include_context,
        persist_base_dir=persist_base_dir,
    )


def main():
    st.title("🎬 YouTube RAG Summarizer")
    st.write("Summarize and chat about a YouTube video using a local Hugging Face LLM.")

    if "history" not in st.session_state:
        st.session_state.history = []  # list[dict(role, content)]
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "active_video" not in st.session_state:
        st.session_state.active_video = None

    cfg = get_cfg_from_sidebar()

    url = st.text_input("YouTube URL or ID", placeholder="https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    col1, col2 = st.columns([1, 1])
    with col1:
        summarize_btn = st.button("Summarize Video", type="primary", disabled=not url)
    with col2:
        index_btn = st.button("Index Only (build vectorstore)", disabled=not url)

    if summarize_btn and url:
        with st.spinner("Fetching transcript, chunking, embedding, and summarizing..."):
            try:
                t0 = time.time()
                result = summarize_video(url, cfg)
                st.session_state.active_video = url
                if result.get("retriever") is not None:
                    st.session_state.retriever = result["retriever"]
                st.success(f"Summary ready in {time.time() - t0:.1f}s")
                st.subheader("Summary")
                st.write(result["summary"]) 
                if cfg.include_context:
                    with st.expander("Retrieved Chunks"):
                        for i, c in enumerate(result.get("context_docs", [])):
                            st.markdown(f"**Chunk {c.get('chunk_id', i)}:**")
                            st.write(c["content"]) 
            except Exception as e:
                st.error(f"Failed: {e}")

    if index_btn and url:
        with st.spinner("Indexing (this may take a bit on first run)..."):
            try:
                state = index_video(url, cfg)
                st.session_state.retriever = state["retriever"]
                st.session_state.active_video = url
                st.success("Index built and cached in Chroma.")
            except Exception as e:
                st.error(f"Failed: {e}")

    st.markdown("---")
    st.header("Chat about the video")
    if st.session_state.active_video is None:
        st.info("Enter a URL and click 'Index Only' or 'Summarize Video' first.")
        return

    question = st.text_input("Your question")
    ask = st.button("Ask")

    if ask and question:
        with st.spinner("Retrieving and generating answer..."):
            try:
                # Reuse retriever if available; otherwise index on-demand
                if st.session_state.retriever is None:
                    state = index_video(st.session_state.active_video, cfg)
                    st.session_state.retriever = state["retriever"]
                result = answer_question(st.session_state.active_video, question, cfg)
                st.session_state.history.append({"role": "user", "content": question})
                st.session_state.history.append({"role": "assistant", "content": result["answer"]})
                if cfg.include_context:
                    with st.expander("Citations for last answer"):
                        for i, c in enumerate(result.get("context_docs", [])):
                            st.markdown(f"**Chunk {c.get('chunk_id', i)}:**")
                            st.write(c["content"]) 
            except Exception as e:
                st.error(f"Failed: {e}")

    # Display chat history
    for msg in st.session_state.history:
        if msg["role"] == "user":
            st.chat_message("user").write(msg["content"])  # type: ignore[attr-defined]
        else:
            st.chat_message("assistant").write(msg["content"])  # type: ignore[attr-defined]


if __name__ == "__main__":
    main()
