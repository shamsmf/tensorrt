#!/bin/sh
set -e

# Resolve effective backend — mirrors factory._resolve_backend() in Python:
#   ENVIRONMENT=DEV  + no LLM_BACKEND         → ollama
#   ENVIRONMENT=DEV  + LLM_BACKEND=llamacpp   → llamacpp (CPU, N_GPU_LAYERS=0)
#   ENVIRONMENT=PROD + no LLM_BACKEND         → vllm (default)
#   ENVIRONMENT=PROD + LLM_BACKEND=vllm       → vllm
#   ENVIRONMENT=PROD + LLM_BACKEND=llamacpp   → llamacpp (GPU, N_GPU_LAYERS=-1)
#   ENVIRONMENT=PROD + LLM_BACKEND=tensorrt   → tensorrt
_backend=$(echo "${LLM_BACKEND:-}" | tr '[:upper:]' '[:lower:]')
if [ "$ENVIRONMENT" != "PROD" ] && [ "$_backend" != "llamacpp" ]; then
  EFFECTIVE_BACKEND="ollama"
else
  EFFECTIVE_BACKEND="${_backend:-vllm}"
fi

# ── llama.cpp ──────────────────────────────────────────────────────────────────
if [ "$EFFECTIVE_BACKEND" = "llamacpp" ]; then
  echo "=================== Starting llama.cpp Servers ======================"

  CHECK_INTERVAL=15
  PIDS=""

  SERVICE_COUNT=$(echo "$LLAMACPP_SERVICES" | jq length)
  echo "Found $SERVICE_COUNT services in LLAMACPP_SERVICES"

  i=0
  while [ "$i" -lt "$SERVICE_COUNT" ]; do

    SERVICE=$(echo "$LLAMACPP_SERVICES" | jq -c ".[$i]")

    PORT=$(echo "$SERVICE" | jq -r '.PORT')
    MODEL_NAME=$(echo "$SERVICE" | jq -r '.LLAMACPP_MODEL_NAME')
    MODEL_PATH=$(echo "$SERVICE" | jq -r '.LLAMACPP_MODEL_PATH')
    N_CTX=$(echo "$SERVICE" | jq -r '.N_CTX // 4096')
    _default_gpu_layers=0
    [ "$ENVIRONMENT" = "PROD" ] && _default_gpu_layers=-1
    N_GPU_LAYERS=$(echo "$SERVICE" | jq -r ".N_GPU_LAYERS // $_default_gpu_layers")
    PARALLEL=$(echo "$SERVICE" | jq -r '.PARALLEL // 4')
    STARTUP_TIMEOUT=$(echo "$SERVICE" | jq -r '.STARTUP_TIMEOUT // 300')
    TYPE=$(echo "$SERVICE" | jq -r '.TYPE // "inference"')
    POOLING=$(echo "$SERVICE" | jq -r '.POOLING // "cls"')
    BATCH_SIZE=$(echo "$SERVICE" | jq -r ".BATCH_SIZE // .N_BATCH // $N_CTX")
    UBATCH_SIZE=$(echo "$SERVICE" | jq -r ".UBATCH_SIZE // .N_UBATCH // .BATCH_SIZE // .N_BATCH // $N_CTX")
    SERVER_CTX="$N_CTX"
    if [ "$TYPE" = "embedding" ]; then
      SERVER_CTX=$((N_CTX * PARALLEL))
    fi

    HF_REPO=$(echo "$SERVICE" | jq -r '.HF_REPO // empty')
    HF_FILE=$(basename "$MODEL_PATH")

    echo "--------------------------------------------------"
    echo "Starting service $i"
    echo "Model:        $MODEL_NAME"
    echo "Model path:   $MODEL_PATH"
    echo "Port:         $PORT"
    echo "n_gpu_layers: $N_GPU_LAYERS  ctx: $SERVER_CTX  parallel: $PARALLEL"
    echo "Type:         $TYPE"
    if [ "$TYPE" = "embedding" ]; then
      echo "embedding ctx per slot: $N_CTX"
    fi
    echo "--------------------------------------------------"

    # Pull model from HuggingFace if not already present
    if [ ! -f "$MODEL_PATH" ]; then
      if [ -z "$HF_REPO" ]; then
        echo "ERROR: '$MODEL_PATH' not found and HF_REPO not set for service $i"
        exit 1
      fi
      echo "Downloading $HF_FILE from $HF_REPO ..."
      mkdir -p "$(dirname "$MODEL_PATH")"
      hf download "$HF_REPO" "$HF_FILE" \
        --local-dir "$(dirname "$MODEL_PATH")" \
        ${HUGGING_FACE_HUB_TOKEN:+--token "$HUGGING_FACE_HUB_TOKEN"}
      echo "Download complete: $MODEL_PATH"
    else
      echo "Model already present: $MODEL_PATH (skipping download)"
    fi

    # --flash-attn requires a GPU; skip when running CPU-only (N_GPU_LAYERS=0)
    FLASH_ATTN_FLAG=""
    if [ "$N_GPU_LAYERS" != "0" ]; then
      FLASH_ATTN_FLAG="--flash-attn on"
    fi

    # Dedicated embedding models must opt into llama-server embedding mode.
    EMBEDDING_FLAGS=""
    if [ "$TYPE" = "embedding" ]; then
      EMBEDDING_FLAGS="--embeddings --pooling $POOLING --batch-size $BATCH_SIZE --ubatch-size $UBATCH_SIZE"
    fi

    # shellcheck disable=SC2086
    llama-server \
      --model        "$MODEL_PATH" \
      --host         "0.0.0.0" \
      --port         "$PORT" \
      --ctx-size     "$SERVER_CTX" \
      --n-gpu-layers "$N_GPU_LAYERS" \
      --parallel     "$PARALLEL" \
      $FLASH_ATTN_FLAG \
      $EMBEDDING_FLAGS \
      --cont-batching \
      --cache-type-k q8_0 \
      --cache-type-v q8_0 \
      --mmap \
      &

    PID=$!
    PIDS="$PIDS $PID"

    echo "Waiting for $MODEL_NAME on port $PORT..."

    START_TIME=$(date +%s)
    while true; do
      STATUS=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:$PORT/health" || true)
      if [ "$STATUS" = "200" ]; then
        echo "llama.cpp '$MODEL_NAME' ready on port $PORT"
        break
      fi
      ELAPSED=$(( $(date +%s) - START_TIME ))
      if [ "$ELAPSED" -ge "$STARTUP_TIMEOUT" ]; then
        echo "ERROR: '$MODEL_NAME' failed to start within ${STARTUP_TIMEOUT}s"
        exit 1
      fi
      echo "Waiting for $MODEL_NAME... (HTTP $STATUS, ${ELAPSED}s elapsed)"
      sleep "$CHECK_INTERVAL"
    done

    i=$((i + 1))
  done

  echo "=================== All llama.cpp services started =================="
  # shellcheck disable=SC2086
  wait $PIDS
  exit $?
fi

# ── vLLM ───────────────────────────────────────────────────────────────────────
if [ "$EFFECTIVE_BACKEND" = "vllm" ]; then
  echo "[vLLM MODE] Starting vLLM services..."
  exec python3 -u - <<'PYEOF'
import json
import os
import subprocess
import sys
import time
import urllib.request


def log(msg):
    print(msg, flush=True)


services_raw = os.environ.get("VLLM_SERVICES", "[]")
try:
    services = json.loads(services_raw)
except json.JSONDecodeError as e:
    log(f"[ERROR] Failed to parse VLLM_SERVICES: {e}")
    sys.exit(1)

if not services:
    log("[ERROR] VLLM_SERVICES is empty. Nothing to start.")
    sys.exit(1)

api_key = os.environ.get("VLLM_API_KEY")

# --- Start each vLLM process ---
processes = []
for service in services:
    model = service["VLLM_MODEL_NAME"]
    port = str(service["PORT"])
    dtype = service.get("DTYPE", "float16")
    gpu_mem = str(service.get("GPU_MEMORY_UTILIZATION", 0.90))
    max_model_len = service.get("MAX_MODEL_LEN")
    max_num_seqs = service.get("MAX_NUM_SEQS")
    tensor_parallel = str(service.get("TENSOR_PARALLEL_SIZE", 1))
    service_type = service.get("TYPE", "inference")

    cmd = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--port", port,
        "--dtype", dtype,
        "--gpu-memory-utilization", gpu_mem,
        "--tensor-parallel-size", tensor_parallel,
    ]
    if max_model_len:
        cmd += ["--max-model-len", str(max_model_len)]
    if max_num_seqs:
        cmd += ["--max-num-seqs", str(max_num_seqs)]
    if service_type == "embedding":
        cmd += ["--runner", "pooling"]
    if api_key:
        cmd += ["--api-key", api_key]

    log(f"[vLLM MODE] Starting [{service_type}] {model} on port {port} ...")
    proc = subprocess.Popen(cmd)
    processes.append((proc, service))

# --- Health-check each service ---
all_ready = True
for proc, service in processes:
    model = service["VLLM_MODEL_NAME"]
    port = service["PORT"]
    base_url = service["VLLM_BASE_URL"].rstrip("/")
    health_url = f"{base_url}/health"
    timeout = service.get("STARTUP_TIMEOUT", 600)
    deadline = time.time() + timeout

    log(f"[vLLM MODE] Waiting for {model} on port {port} (timeout={timeout}s) ...")
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            log(f"[ERROR] {model} process exited prematurely (code={proc.returncode}).")
            break
        try:
            with urllib.request.urlopen(health_url, timeout=5) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(5)

    if ready:
        log(f"[vLLM MODE] {model} on port {port} is ready.")
    else:
        log(f"[ERROR] {model} on port {port} did not become ready within {timeout}s.")
        all_ready = False

if not all_ready:
    log("[ERROR] One or more vLLM services failed to start. Exiting.")
    for proc, _ in processes:
        proc.terminate()
    sys.exit(1)

log("[vLLM MODE] All vLLM services are ready.")

for proc, service in processes:
    code = proc.wait()
    log(f"[vLLM MODE] {service['VLLM_MODEL_NAME']} exited with code {code}.")

sys.exit(1)
PYEOF
fi

# ── TensorRT-LLM ──────────────────────────────────────────────────────────────
if [ "$EFFECTIVE_BACKEND" = "tensorrt" ]; then
  echo "[TRT-LLM MODE] Starting TensorRT-LLM services..."
  exec python3 -u - <<'PYEOF'
import json
import os
import subprocess
import sys
import time
import urllib.request


def log(msg):
    print(msg, flush=True)


services_raw = os.environ.get("TENSORRT_SERVICES", "[]")
try:
    services = json.loads(services_raw)
except json.JSONDecodeError as e:
    log(f"[ERROR] Failed to parse TENSORRT_SERVICES: {e}")
    sys.exit(1)

if not services:
    log("[ERROR] TENSORRT_SERVICES is empty. Nothing to start.")
    sys.exit(1)

# Detect GPU SM version for informational logging (engine cache is managed by trtllm-serve).
try:
    sm_raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0].replace(".", "")
    log(f"[TRT-LLM MODE] Detected GPU compute capability: sm_{sm_raw}")
except Exception:
    log("[TRT-LLM MODE] Could not detect GPU compute capability (nvidia-smi unavailable).")

# Probe which optional flags this version of trtllm-serve actually supports.
_help_result = subprocess.run(
    ["trtllm-serve", "--help"], capture_output=True, text=True
)
_trtllm_help = _help_result.stdout + _help_result.stderr

def _flag_supported(flag: str) -> bool:
    return flag in _trtllm_help

log(f"[TRT-LLM MODE] trtllm-serve flag probe complete.")

processes = []

for service in services:
    service_type = service.get("TYPE", "inference")
    model = service["HF_REPO"]
    port = str(service["PORT"])

    if service_type == "inference":
        tp_size           = str(service.get("TP_SIZE", 1))
        pp_size           = str(service.get("PP_SIZE", 1))
        kv_cache_fraction = str(service.get("KV_CACHE_FRACTION", 0.9))
        max_seq_len       = service.get("MAX_SEQ_LEN")
        max_num_tokens    = service.get("MAX_NUM_TOKENS")
        max_batch_size    = service.get("MAX_BATCH_SIZE")
        dtype             = service.get("DTYPE")
        quantization      = service.get("QUANTIZATION")

        cmd = [
            "trtllm-serve", model,
            "--host", "0.0.0.0",
            "--port", port,
            "--tp_size", tp_size,
        ]

        # Optional flags — only added when supported by the installed version
        if _flag_supported("--pp_size"):
            cmd += ["--pp_size", pp_size]
        else:
            log(f"[TRT-LLM MODE] --pp_size not supported in this version, skipping.")

        if _flag_supported("--kv_cache_free_gpu_memory_fraction"):
            cmd += ["--kv_cache_free_gpu_memory_fraction", kv_cache_fraction]

        if max_seq_len and _flag_supported("--max_seq_len"):
            cmd += ["--max_seq_len", str(max_seq_len)]
        elif max_seq_len:
            log(f"[TRT-LLM MODE] --max_seq_len not supported in this version, skipping.")

        if max_num_tokens and _flag_supported("--max_num_tokens"):
            cmd += ["--max_num_tokens", str(max_num_tokens)]

        if max_batch_size and _flag_supported("--max_batch_size"):
            cmd += ["--max_batch_size", str(max_batch_size)]
        elif max_batch_size:
            log(f"[TRT-LLM MODE] --max_batch_size not supported in this version, skipping.")

        if dtype and _flag_supported("--dtype"):
            cmd += ["--dtype", dtype]
        elif dtype:
            log(f"[TRT-LLM MODE] --dtype not supported in this version, skipping (value={dtype}).")

        if quantization and quantization.lower() != "none" and _flag_supported("--quantization"):
            cmd += ["--quantization", quantization]
        elif quantization and quantization.lower() != "none":
            log(f"[TRT-LLM MODE] --quantization not supported in this version, skipping (value={quantization}).")

        log(f"[TRT-LLM MODE] Starting [inference] {model} on port {port} ...")
        log(f"[TRT-LLM MODE]   cmd: {' '.join(cmd)}")
        log(f"[TRT-LLM MODE] Note: first run compiles TRT engine — this may take 15-60 minutes.")

    elif service_type == "embedding":
        cmd = ["python3", "/app/tensorrt_embedding_server.py", model, port]
        log(f"[TRT-LLM MODE] Starting [embedding] {model} on port {port} ...")

    else:
        log(f"[ERROR] Unknown service TYPE '{service_type}' for model {model}. Skipping.")
        continue

    proc = subprocess.Popen(cmd)
    processes.append((proc, service))

# Health-check each service.
all_ready = True
for proc, service in processes:
    model = service["HF_REPO"]
    port = service["PORT"]
    health_url = f"http://localhost:{port}/health"
    timeout = service.get("STARTUP_TIMEOUT", 3600)
    deadline = time.time() + timeout

    log(f"[TRT-LLM MODE] Waiting for {model} on port {port} (timeout={timeout}s) ...")
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            log(f"[ERROR] {model} process exited prematurely (code={proc.returncode}).")
            break
        try:
            with urllib.request.urlopen(health_url, timeout=5) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(10)

    if ready:
        log(f"[TRT-LLM MODE] {model} on port {port} is ready.")
    else:
        log(f"[ERROR] {model} on port {port} did not become ready within {timeout}s.")
        all_ready = False

if not all_ready:
    log("[ERROR] One or more TensorRT-LLM services failed to start. Exiting.")
    for proc, _ in processes:
        proc.terminate()
    sys.exit(1)

log("[TRT-LLM MODE] All TensorRT-LLM services are ready.")

for proc, service in processes:
    code = proc.wait()
    log(f"[TRT-LLM MODE] {service['HF_REPO']} exited with code {code}.")

sys.exit(1)
PYEOF
fi

# ── Ollama (DEV) ───────────────────────────────────────────────────────────────
echo "[Ollama MODE] Starting Ollama engine..."

ollama serve &

until curl -s http://localhost:11434/api/tags >/dev/null 2>&1; do
  echo "Waiting for Ollama to be ready..."
  sleep 1
done

echo "Ollama is ready. Pulling models from OLLAMA_SERVICES..."

MODEL_COUNT=$(echo "$OLLAMA_SERVICES" | jq length)
i=0
while [ "$i" -lt "$MODEL_COUNT" ]; do
  MODEL=$(echo "$OLLAMA_SERVICES" | jq -r ".[$i].OLLAMA_MODEL_NAME")
  if [ -n "$MODEL" ] && [ "$MODEL" != "null" ]; then
    echo "Pulling model: $MODEL"
    ollama pull "$MODEL"
  fi
  i=$((i + 1))
done

echo "All models pulled. Ready."
wait
