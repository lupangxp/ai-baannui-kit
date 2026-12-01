# FLUX.2 Klein 4B model server for the Kit (Linux + NVIDIA). Built by ./install.sh --image; started by modelctl.
FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
# CUDA 12.8 PyTorch build (RTX 50-series needs cu128; older cards run it too)
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
COPY image/requirements.txt ./
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 -r requirements.txt
COPY image/model_server.py image/flux2_memory.py ./
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
    FLUX2_VARIANT=4b FLUX2_RESIDENT=cache FLUX2_MODEL=/models/flux2-klein-4b FLUX2_LORAS=/loras \
    FLUX2_VRAM_GB=14 FLUX2_WORKSPACE_GB=2
CMD ["uvicorn", "model_server:app", "--host", "127.0.0.1", "--port", "8093"]
