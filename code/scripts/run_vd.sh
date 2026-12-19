set -uo pipefail

ROOT="${ROOT:-$PWD}"
VENV="${VENV:-$ROOT/.venv}"
MODEL_ROOT="${MODEL_ROOT:-$ROOT/models}"
LOGDIR="${LOGDIR:-$ROOT/logs}"
PORT0="${PORT0:-8010}"
HOSTTAG="${HOSTTAG:-$(hostname)}"
DB_DIR="${DB_DIR:-$ROOT/results}"
REST="['cfg_dot','dfg_dot','ast_dot','graphcode_cfg','graphcode_dfg','graphcode_ast','cfg_dbc','dfg_dbc','ast_dbc','cfg_dbc_dot','dfg_dbc_dot','ast_dbc_dot','cfg_DBP-light','dfg_DBP-light','ast_DBP-light','cfg_DBP-light-dot','dfg_DBP-light-dot','ast_DBP-light-dot','cfg_DBP-medium','dfg_DBP-medium','ast_DBP-medium','cfg_DBP-medium-dot','dfg_DBP-medium-dot','ast_DBP-medium-dot','cfg_DBP-heavy','dfg_DBP-heavy','ast_DBP-heavy','cfg_DBP-heavy-dot','dfg_DBP-heavy-dot','ast_DBP-heavy-dot']"
TABLEI="['code','cfg','dfg','ast']"
CORE="['code','cfg','dfg','ast','cfg+ast','ast+dfg','dfg+cfg','cfg+ast+dfg']"
FIG3="['cfg+ast','ast+dfg','dfg+cfg','cfg+ast+dfg']"
E4="['cfg_nl','cfg_shuffled','dfg_shuffled','ast_shuffled']"

mkdir -p "$LOGDIR" "$DB_DIR" 2>/dev/null || true

serve() {
  local model="$1" tp="$2" reps="$3" window="$4" util="${5:-0.90}" i j
  local -a groups=()
  if [ -n "${GPUS:-}" ]; then
    read -r -a groups <<< "$GPUS"
    reps=${#groups[@]}
    tp=$(awk -F, '{print NF}' <<< "${groups[0]}")
  else
    for ((i = 0; i < reps; i++)); do
      local g=""
      for ((j = 0; j < tp; j++)); do g+="${g:+,}$(( ${GPU_OFFSET:-0} + i * tp + j ))"; done
      groups+=("$g")
    done
  fi
  for ((i = 0; i < reps; i++)); do
    local port=$((PORT0 + i)) gpus="${groups[$i]}"
    echo "replica $i: GPUs=$gpus port=$port model=$(basename "$model")"
    PATH="$VENV/bin:$PATH" CUDA_VISIBLE_DEVICES="$gpus" OMP_NUM_THREADS=4 \
    setsid nohup "$VENV/bin/vllm" serve "$model" \
      --served-model-name "$model" --host 127.0.0.1 --port "$port" \
      --dtype bfloat16 --tensor-parallel-size "$tp" \
      --gpu-memory-utilization "$util" --max-model-len "$window" \
      --max-num-seqs "${MAX_SEQS:-32}" --max-num-batched-tokens "${MAX_BATCHED:-16384}" \
      --enable-prefix-caching >"$LOGDIR/vllm-$port.log" 2>&1 < /dev/null &
    disown || true
  done
  for ((i = 0; i < reps; i++)); do
    local port=$((PORT0 + i))
    for t in $(seq 1 180); do
      curl -s -m 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { echo "port $port UP"; break; }
      sleep 10
    done
  done
}

bases() {
  local out="" i
  for ((i = 0; i < $1; i++)); do out+="${out:+,}'http://127.0.0.1:$((PORT0 + i))'"; done
  echo "[$out]"
}

client() {
  local ID_FILE="${ID_FILE-$( [ "${DATASET:-bigvul}" = bigvul ] && echo "$ROOT/code/ids_subset.txt" )}"
  cd "$ROOT/code/vulnerability_detection" || exit 1
  SEQGRAPH_MODEL_ROOT="$MODEL_ROOT" \
  "$VENV/bin/python" vulnerability_detection.py \
    --datasets_name "${DATASET:-bigvul}" \
    ${ID_FILE:+--id_file "$ID_FILE"} \
    --graph_format "$2" \
    --seeds "$4" \
    --model_name "$1" \
    --api_bases "$(bases "$3")" \
    --per_api_limit "${PER_API_LIMIT:-10}" \
    --concurrency "${CONCURRENCY:-64}" \
    --db_path "${DB:-$DB_DIR/${DATASET:-bigvul}_$1_$HOSTTAG.db}"
}

case "${1:-}" in
  serve-7b)   serve "$MODEL_ROOT/CodeLlama-7b-Instruct-hf" 2 4 16384 ;;
  serve-34b)  serve "$MODEL_ROOT/CodeLlama-34b-Instruct-hf" 4 2 16384 ;;
  serve-32b)  serve "$MODEL_ROOT/Qwen2.5-Coder-32B-Instruct" 4 2 32768 ;;
  serve-qwen7b) serve "$MODEL_ROOT/Qwen2.5-Coder-7B-Instruct" 1 8 32768 ;;
  serve-model)  serve "$MODEL_ROOT/${MODEL_TAG:?MODEL_TAG is required}" "${TP:-2}" "${REPLICAS:-2}" \
                      "${WINDOW:-16384}" "${UTIL:-0.90}" ;;
  vd-rest)    client "CodeLlama-7b-Instruct-hf" "$REST" "${REPLICAS:-4}" "${SEEDS:-[1,2,3,4,5]}" ;;
  vd-fig3-34b) client "CodeLlama-34b-Instruct-hf" "$FIG3" "${REPLICAS:-2}" "${SEEDS:-[1,2,3]}" ;;
  vd-tablei)  client "${MODEL_TAG:?MODEL_TAG is required}" "$TABLEI" "${REPLICAS:-4}" "${SEEDS:-[1,2,3,4,5]}" ;;
  vd-run)     eval "cfgs=\$${CONFIGS_KEY:?CONFIGS_KEY is required (TABLEI|FIG3|REST|CORE|E4)}"
              client "${MODEL_TAG:?}" "$cfgs" "${REPLICAS:-1}" "${SEEDS:-[1,2,3,4,5]}" ;;
  vd-e7)      DATASET=primevul client "${MODEL_TAG:-CodeLlama-7b-Instruct-hf}" "${CONFIGS:-$TABLEI}" "${REPLICAS:-2}" "${SEEDS:-[1,2,3,4,5]}" ;;
  configs)
    case "${2:?Specify TABLEI|FIG3|REST|CORE|E4}" in
      TABLEI) echo "$TABLEI" ;; FIG3) echo "$FIG3" ;; REST) echo "$REST" ;;
      CORE) echo "$CORE" ;; E4) echo "$E4" ;;
      *) echo "Unknown config set: $2" >&2; exit 2 ;;
    esac | tr -d "[]' " ;;
  status)
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
    for f in "$LOGDIR"/vllm-*.log; do printf "%s: " "$(basename "$f")"; grep -ahoE "Running: [0-9]+ reqs, Waiting: [0-9]+ reqs.*" "$f" | tail -1; done
    ls -la "$DB_DIR/" 2>/dev/null
    ;;
  stop) pkill -f "vllm serve" && echo stopped || echo "no vllm" ;;
  *) echo "Usage: $0 {serve-7b|serve-34b|serve-32b|serve-qwen7b|serve-model|vd-rest|vd-fig3-34b|vd-tablei|vd-run|vd-e7|configs|status|stop}"; exit 2;;
esac
