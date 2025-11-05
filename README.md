# YouTube RAG Summarizer

Retrieval-Augmented Generation (RAG) pipeline to summarize YouTube videos and chat over their content using local LLMs.

## Features
- **Transcript Fetching**: Robust multi-fallback system
  - Primary: youtube-transcript-api (supports list_transcripts, get_transcript, get_transcripts)
  - Fallback: yt-dlp for subtitle download and WebVTT parsing
  - Handles rate limits, missing subtitles, and translation attempts
- **Semantic Chunking**: LangChain text splitters (recursive or token-based, configurable size/overlap)
- **Embeddings**: Hugging Face sentence-transformers with local cache support
  - Default: sentence-transformers/all-MiniLM-L6-v2
- **Vector Store**: ChromaDB with persistent local storage
- **LLM Backend**: Dual support
  - **Transformers**: Local HuggingFace models (e.g., google/flan-t5-small)
  - **llama.cpp**: GGUF models (e.g., Phi-3 Q4) for better quality and CPU/GPU inference
- **Streamlit UI**: Interactive interface with
  - Summary generation with optional retrieved chunk citations
  - Chat with history for Q&A over video content
  - Sidebar configuration for all parameters

## Quick Start (Windows PowerShell)

**Prerequisites**: Python 3.10+ recommended.

```powershell
# Navigate to project folder
cd c:\MyFiles\IDEWorksSpace\PyCharm\rag-youtube-video

# (Optional) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

The app will open at http://localhost:8501 (or the next available port).

### First-time Setup
1. Paste a YouTube URL in the text input
2. Configure settings in the sidebar (see Configuration section below)
3. Click "Summarize Video" to fetch transcript, build index, and generate summary
4. Use "Chat about the video" to ask follow-up questions

**Note**: First run downloads models (embeddings + LLM) which may take a few minutes.

## Configuration

All settings are in the Streamlit sidebar:

### Chunking
- **Method**: recursive (default) or token-based
- **Chunk size**: 256-2048 tokens (default: 1024)
- **Chunk overlap**: 0-800 tokens (default: 200)

### Embeddings
- **Model**: sentence-transformers/all-MiniLM-L6-v2 (default, fast)
  - Alternative: sentence-transformers/all-mpnet-base-v2 (higher quality, slower)
- **Cache dir**: Point to local HuggingFace cache to avoid re-downloads
  - Example: `C:\Users\<user>\.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2`

### LLM Backend
**Transformers** (HuggingFace models):
- Model: google/flan-t5-small (default), google/flan-t5-base, etc.
- Runs via transformers pipeline

**llama.cpp** (GGUF models - recommended for better quality):
- **GGUF model path**: Full path to .gguf file or parent directory for auto-discovery
  - Example: `C:\Users\<user>\.cache\huggingface\hub\models--microsoft--Phi-3-mini-4k-instruct-gguf`
  - Auto-discovery finds files containing "phi" or "instruct" and prefers Q4 quantization
- **n_ctx**: Context window size (1024-8192, default: 4096)
- **n_threads**: CPU threads (0=auto)
- **n_gpu_layers**: GPU offloading (requires GPU build of llama-cpp-python; 0=CPU only)

### Generation
- **Temperature**: 0.0-1.5 (default: 0.1) - lower = more focused, higher = more creative
- **Max new tokens**: 64-2048 (default: 512)

### Retrieval
- **Top-K**: Number of chunks to retrieve (1-12, default: 6)
- **Show retrieved chunks**: Display citations with chunk IDs and content

### Storage
- **Chroma persist dir**: Local directory for vector DB (default: `.chroma`)

## How It Works

1. **Transcript Fetching**
   - Tries youtube-transcript-api methods (list_transcripts → get_transcript → get_transcripts)
   - Falls back to yt-dlp subtitle download if API methods unavailable
   - Parses WebVTT format into timestamped transcript items

2. **Semantic Chunking**
   - Splits transcript into overlapping chunks using LangChain splitters
   - Preserves context with configurable overlap
   - Tracks character positions for citation mapping

3. **Embedding & Indexing**
   - Generates vector embeddings using sentence-transformers
   - Stores in ChromaDB with persistent local storage
   - Collection named by video ID + config hash (different configs = separate indexes)

4. **Retrieval & Generation**
   - User query retrieves top-K most relevant chunks
   - Chunks are concatenated as context for LLM prompt
   - LLM generates summary or answer grounded in retrieved context
   - Optional: displays retrieved chunks as citations

5. **Chat History**
   - Maintains conversation history in Streamlit session state
   - Each Q&A pair stored and displayed in chat interface

## Performance Tips

- **First run**: Models download automatically (embeddings ~90MB, LLM varies)
- **CPU inference**: Works for small models (flan-t5-small) but slow
- **GPU acceleration**: 
  - Install CUDA-enabled PyTorch for transformers models
  - Use GPU build of llama-cpp-python and set n_gpu_layers > 0 for GGUF models
- **Model quality**: Phi-3 Q4 GGUF gives better results than flan-t5-small with acceptable speed on CPU
- **Transcript caching**: Once fetched, transcripts are reused for the same video
- **Vector store caching**: ChromaDB persists to disk; reindexing only needed if chunking/embedding config changes

## Troubleshooting

### Transcript Errors
**"HTTP Error 429: Too Many Requests"**
- YouTube is rate-limiting your IP
- Wait 10-15 minutes before retrying
- Try a different video or less popular content
- Check if subtitles are available by playing the video on YouTube directly

**"Could not fetch transcript"**
- Video may not have captions/subtitles enabled
- Try "Index Only" mode which may work for some protected videos
- Ensure internet connection is stable

### Installation Issues
**PyTorch/torch installation fails**
- Windows: Install CPU version first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`
- For GPU: See [PyTorch installation docs](https://pytorch.org/get-started/locally/)

**llama-cpp-python build errors**
- Default install is CPU-only (no GPU support)
- For GPU: Install prebuilt wheel from [releases](https://github.com/abetlen/llama-cpp-python/releases)
- Or build from source with CUDA/Metal support

### Runtime Errors
**"Could not connect to tenant default_tenant"** (ChromaDB)
- Fixed in current version; update to latest code
- Clear `.chroma` directory if persists: `rm -r .chroma`

**"'VectorStoreRetriever' object has no attribute 'get_relevant_documents'"**
- Fixed in current version; uses `invoke()` method for LangChain 0.2+

**"got multiple values for keyword argument 'cache_folder'"**
- Fixed in current version; embeddings cache properly configured

**"No GGUF model found"**
- Check file exists: `Get-ChildItem -Path "C:\Users\<you>\.cache\huggingface" -Filter "*.gguf" -Recurse`
- Set full path to .gguf file in UI instead of directory
- Auto-discovery looks for files containing "phi" or "instruct"

### Model/Cache Location
**Windows default**: `C:\Users\<username>\.cache\huggingface\hub\`
- Embeddings: `models--sentence-transformers--all-MiniLM-L6-v2`
- GGUF: `models--microsoft--Phi-3-mini-4k-instruct-gguf`

## Using Phi-3 Q4 GGUF (Recommended)

Phi-3 provides significantly better quality than flan-t5-small with reasonable CPU performance.

### Setup
1. **Download model** (if not already cached):
   - Via HuggingFace CLI: `huggingface-cli download microsoft/Phi-3-mini-4k-instruct-gguf Phi-3-mini-4k-instruct-q4.gguf`
   - Or download manually from [HuggingFace](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf)

2. **Configure in UI**:
   - Set **LLM backend** to "llama.cpp"
   - Set **GGUF model path** to:
     - Full file path: `C:\Users\<you>\.cache\huggingface\hub\models--microsoft--Phi-3-mini-4k-instruct-gguf\Phi-3-mini-4k-instruct-q4.gguf`
     - Or parent directory for auto-discovery: `C:\Users\<you>\.cache\huggingface\hub\models--microsoft--Phi-3-mini-4k-instruct-gguf`
   - Adjust **n_ctx** (4096 default, increase for longer contexts)
   - Set **n_threads** to your CPU core count (or 0 for auto)
   - Set **n_gpu_layers** to 0 for CPU, or >0 if you have GPU build

3. **Performance tuning**:
   - Q4 quantization is a good balance (speed vs quality)
   - Increase n_threads for faster generation on multi-core CPUs
   - Lower temperature (0.1-0.3) for more factual summaries
   - Increase max_new_tokens (512-1024) for longer responses

### Alternative GGUF Models
- **Llama 3.2**: Better reasoning, larger context window
- **Mistral**: Fast and high quality
- **Gemma**: Google's efficient models
- All should work if placed in HuggingFace cache or specified via full path

## Project Structure
```
.
├── app.py                         # Streamlit UI with sidebar config
├── requirements.txt               # Python dependencies
├── test_transcript.py             # Transcript fetch diagnostic script
├── README.md
├── .gitignore
├── src/
│   └── rag_youtube/
│       ├── __init__.py
│       ├── transcript.py          # Multi-fallback transcript fetcher
│       ├── chunking.py            # LangChain text splitters
│       ├── embeddings.py          # HuggingFace embeddings with cache
│       ├── vectorstore.py         # ChromaDB initialization & persistence
│       ├── llm.py                 # Dual backend: transformers + llama.cpp
│       └── pipeline.py            # Orchestration: index, summarize, Q&A
└── .chroma/                       # ChromaDB persistence (auto-created)
```

## Dependencies
```
langchain>=0.2.11
langchain-community>=0.2.11
langchain-text-splitters>=0.2.2
chromadb>=0.5.5
youtube-transcript-api>=0.6.2
yt-dlp>=2025.1.1              # Transcript fallback
sentence-transformers>=2.7.0
transformers>=4.44.2
accelerate>=0.34.2
torch>=2.3.0
streamlit>=1.38.0
tiktoken>=0.7.0
pydantic>=2.9.2
python-dotenv>=1.0.1
llama-cpp-python>=0.2.90      # GGUF model support
```

## Example Use Cases

1. **Research & Note-taking**: Quickly summarize lectures, tutorials, or talks
2. **Content Analysis**: Extract key points from long-form interviews or podcasts
3. **Learning**: Ask specific questions about educational content without rewatching
4. **Accessibility**: Generate text summaries for videos with poor/missing captions
5. **Content Creation**: Get structured summaries and citations for video essays

## Known Limitations

- **Transcript availability**: Not all videos have captions; transcription quality varies
- **Rate limits**: YouTube may throttle requests; yt-dlp fallback helps but has limits too
- **LLM hallucination**: Summaries are grounded in retrieved chunks but not perfect
- **Context window**: Very long videos may exceed LLM context (chunk wisely or summarize in stages)
- **CPU inference**: Can be slow for large models; GPU recommended for production use

## Future Enhancements

- [ ] Add transcript caching layer to disk for repeated access
- [ ] Support for OpenAI/Anthropic API backends
- [ ] Multi-video summarization (playlist support)
- [ ] Export summaries to PDF/Markdown
- [ ] Timestamp-based citations linking back to video
- [ ] Better chunk overlap strategies (semantic boundaries)
- [ ] Parallel batch processing for multiple videos

## Contributing

Issues and pull requests welcome! Areas for improvement:
- Better rate limit handling and retry logic
- Support for additional subtitle formats (SRT, TTML)
- UI/UX enhancements (progress bars, better error messages)
- Performance optimizations (batch embeddings, async I/O)

## License
This project is provided as-is for educational and research purposes.
