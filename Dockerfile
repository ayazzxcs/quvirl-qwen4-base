# ============================================================================
# Quvirl Qwen4-35B-A3B-FP8 Base Runtime Image (PUBLIC — NO APP SOURCE CODE)
# Base: official vllm/vllm-openai:qwen4 (CUDA 13.2, SM120 Blackwell support)
# Models packed into /models/* by scripts/pack_models_to_ghcr.py:
#   - Qwen/Qwen4-35B-A3B-FP8            -> /models/Qwen4-35B-A3B-FP8
#   - openai/whisper-large-v3-turbo     -> /models/whisper-large-v3-turbo
#   - facebook/wav2vec2-base-960h       -> /models/wav2vec2-base-960h
# ============================================================================

FROM vllm/vllm-openai:qwen4

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_XET=1 \
    VLLM_USE_RUST_FRONTEND=1 \
    MODELS_DIR="/models" \
    MULTIMODAL_MODEL="Qwen/Qwen4-35B-A3B-FP8" \
    INTELLIGENCE_MODEL="Qwen/Qwen4-35B-A3B-FP8" \
    SPEECH_MODEL="openai/whisper-large-v3-turbo" \
    CTC_ALIGN_MODEL="facebook/wav2vec2-base-960h" \
    VLLM_PORT="8001" \
    VLLM_GPU_MEM_UTIL="0.78" \
    VLLM_ALLOWED_MEDIA_PATH="/tmp" \
    VIDEO_CHUNK_FPS="1.0" \
    VIDEO_CHUNK_MAX_WIDTH="640" \
    VIDEO_CHUNK_WORKERS="4" \
    PORT="8080"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install runtime Python dependencies WITHOUT downgrading vLLM / Torch / Transformers
RUN set -eux; \
    PY=$(command -v python3 || command -v python); \
    echo "Using Python: $PY ($($PY --version))"; \
    $PY -c "import vllm, torch, transformers; print('Base stack:', vllm.__version__, torch.__version__, transformers.__version__)"; \
    $PY -c "import importlib.metadata as m, pathlib; pin=['torch','torchvision','torchaudio','vllm','transformers','tokenizers','numpy','flashinfer-python','xformers']; dists={d.metadata.get('Name','').lower(): d.version for d in m.distributions() if d.metadata.get('Name')}; out=[f'{p}=={dists[p]}' for p in pin if p in dists]; pathlib.Path('/tmp/vllm-constraints.txt').write_text('\n'.join(out)+'\n'); print('Pinned constraints:\n'+'\n'.join(out))"; \
    if command -v uv >/dev/null 2>&1; then \
        uv pip install --system --no-cache -c /tmp/vllm-constraints.txt \
            soundfile python-dotenv aiofiles httpx requests pillow yt-dlp \
            imageio-ffmpeg scenedetect opencv-python-headless qwen-vl-utils \
            tiktoken accelerate gradio; \
    else \
        $PY -m pip install --no-cache-dir -c /tmp/vllm-constraints.txt \
            soundfile python-dotenv aiofiles httpx requests pillow yt-dlp \
            imageio-ffmpeg scenedetect opencv-python-headless qwen-vl-utils \
            tiktoken accelerate gradio; \
    fi; \
    rm -f /tmp/vllm-constraints.txt; \
    $PY -c "import vllm, torch, transformers, fastapi, uvicorn, gradio, soundfile, cv2; print('Verified post-install OK:', vllm.__version__, torch.__version__, transformers.__version__)"

RUN mkdir -p /models /app/data /app/temp /app/output

ENTRYPOINT []
EXPOSE 8080
CMD ["python3", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
