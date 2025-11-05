from __future__ import annotations

from typing import Optional

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
from langchain_community.llms import HuggingFacePipeline, LlamaCpp


DEFAULT_LLM_MODEL = "google/flan-t5-small"


def get_local_hf_llm(
    model_name: str = DEFAULT_LLM_MODEL,
    device: Optional[int] = None,
    max_new_tokens: int = 512,
    temperature: float = 0.1,
) -> HuggingFacePipeline:
    """Create a local HuggingFace LLM wrapped for LangChain.

    device: -1 for CPU, 0+ for CUDA GPU. If None, transformers picks automatically.
    """
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    gen_pipe = pipeline(
        task="text2text-generation",
        model=mdl,
        tokenizer=tok,
        device=device if device is not None else -1,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    return HuggingFacePipeline(pipeline=gen_pipe)


def get_llama_cpp_llm(
    model_path: str,
    n_ctx: int = 4096,
    n_threads: Optional[int] = None,
    n_gpu_layers: int = 0,
    temperature: float = 0.1,
    max_tokens: int = 512,
) -> LlamaCpp:
    """Create a llama.cpp-backed LLM for GGUF models (e.g., Phi-3 Q4).

    - model_path: absolute path to .gguf file
    - n_ctx: context window size
    - n_threads: CPU threads (None -> auto)
    - n_gpu_layers: >0 to offload layers to GPU (requires GPU build)
    - temperature: sampling temperature
    - max_tokens: max new tokens to generate
    """
    llm = LlamaCpp(
        model_path=model_path,
        n_ctx=n_ctx,
        n_threads=n_threads,
        n_gpu_layers=n_gpu_layers,
        temperature=temperature,
        max_tokens=max_tokens,
        verbose=False,
    )
    return llm
