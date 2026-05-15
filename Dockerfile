# TensorRT-LLM inference + sentence-transformers embedding server
#
# Base image: NVIDIA Triton Server with TRT-LLM Python backend pre-installed.
# Provides the `trtllm-serve` CLI and full TRT-LLM Python API.
#
# NGC catalogue: https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tritonserver
# FOR DGX SPARK BASE_IMAGE=nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc13
ARG BASE_IMAGE=nvcr.io/nvidia/tritonserver:25.01-trtllm-python-py3
FROM ${BASE_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends jq curl \
    && pip install --no-cache-dir \
        huggingface-hub \
        sentence-transformers \
    && rm -rf /var/lib/apt/lists/*

COPY llm_entrypoint.sh /app/llm_entrypoint.sh
COPY tensorrt_embedding_server.py /app/tensorrt_embedding_server.py
RUN chmod +x /app/llm_entrypoint.sh

ENTRYPOINT ["/bin/sh", "/app/llm_entrypoint.sh"]
