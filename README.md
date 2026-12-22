# quvirl-qwen4-base

Public container base image containing runtime dependencies and pre-baked open-source model weights ONLY (no proprietary application code):

- Base: `vllm/vllm-openai:qwen4` (CUDA 13.2, SM120 Blackwell)
- `/models/Qwen4-35B-A3B-FP8` (`Qwen/Qwen4-35B-A3B-FP8`)
- `/models/whisper-large-v3-turbo` (`openai/whisper-large-v3-turbo`)
- `/models/wav2vec2-base-960h` (`facebook/wav2vec2-base-960h`)
