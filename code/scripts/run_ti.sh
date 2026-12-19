set -uo pipefail

ROOT="${ROOT:-$PWD}"
VENV="${VENV:-$ROOT/.venv}"
MODEL="${MODEL:-$ROOT/models/Qwen2.5-Coder-32B-Instruct}"
TP="${TP:-2}"
REPLICAS="${REPLICAS:-1}"
GPU_OFFSET="${GPU_OFFSET:-0}"
PORT0="${PORT0:-8020}"
WINDOW="${WINDOW:-32768}"
UTIL="${UTIL:-0.90}"
MAX_SEQS="${MAX_SEQS:-16}"
LOGDIR="${LOGDIR:-$ROOT/logs}"
HOSTTAG="${HOSTTAG:-$(hostname)}"
DB="${DB:-$ROOT/results/ti_Qwen2.5-Coder-32B_${HOSTTAG}.db}"
SEEDS="${SEEDS:-1 2 3 4 5}"

mkdir -p "$LOGDIR" "$ROOT/results"

api_bases() {
  local out=""
  for ((i = 0; i < REPLICAS; i++)); do out+="${out:+ }http://127.0.0.1:$((PORT0 + i))/v1"; done
  echo "$out"
}

case "${1:-}" in
  serve)
    for ((i = 0; i < REPLICAS; i++)); do
      port=$((PORT0 + i)); gpus=""
      for ((j = 0; j < TP; j++)); do gpus+="${gpus:+,}$((GPU_OFFSET + i * TP + j))"; done
      echo "replica $i: GPUs=$gpus port=$port"
      PATH="$VENV/bin:$PATH" CUDA_VISIBLE_DEVICES="$gpus" OMP_NUM_THREADS=4 \
      setsid nohup "$VENV/bin/vllm" serve "$MODEL" \
        --served-model-name "$MODEL" --host 127.0.0.1 --port "$port" \
        --dtype bfloat16 --tensor-parallel-size "$TP" \
        --gpu-memory-utilization "$UTIL" --max-model-len "$WINDOW" \
        --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens 8192 \
        --enable-prefix-caching >"$LOGDIR/vllm-$port.log" 2>&1 < /dev/null &
      disown || true
    done
    for ((i = 0; i < REPLICAS; i++)); do
      port=$((PORT0 + i))
      for t in $(seq 1 180); do
        curl -s -m 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { echo "port $port UP"; break; }
        sleep 10
      done
    done
    ;;
  pilot|main)
    cd "$ROOT/code/type_inference" || exit 1
    EXTRA=()
    if [ "$1" = "pilot" ]; then
      "$VENV/bin/python" - <<PY
import json, os
src = os.path.join("$ROOT", "code/dataset/manytypes4py/selected_files_new.json")
d = json.load(open(src))
json.dump({"selected_files": d["selected_files"][:6]}, open("/tmp/ti_pilot_files.json", "w"))
PY
      EXTRA=(--selected-files-path /tmp/ti_pilot_files.json --graph-dir "$ROOT/code/dataset/manytypes4py/GraphText-v2"
             --graph-types ddg code --seeds 1 2)
      DBX="$ROOT/results/ti_pilot_${HOSTTAG}.db"
    else
      EXTRA=(--seeds $SEEDS)
      case "${TI_SET:-ALL}" in
        ALL)    EXTRA+=(--run-all) ;;
        TABLEI) EXTRA+=(--graph-dir "$ROOT/code/dataset/manytypes4py/GraphText-v2"
                        --graph-types ast cfg ddg code) ;;
        NL)     EXTRA+=(--graph-dir "$ROOT/code/dataset/manytypes4py/NL" --graph-types ddg) ;;
        SHUF)   EXTRA+=(--graph-dir "$ROOT/code/dataset/manytypes4py/Shuffled-v2-GraphText"
                        --graph-types ddg) ;;
        *)      echo "未知 TI_SET=$TI_SET（可选 ALL|TABLEI|NL|SHUF）"; exit 2 ;;
      esac
      [ -n "${SELECTED_FILES:-}" ] && EXTRA+=(--selected-files-path "$SELECTED_FILES")
      DBX="$DB"
    fi
    "$VENV/bin/python" type_inference.py \
      --model "$MODEL" \
      --api-bases $(api_bases) \
      --dataset-dir "$ROOT/code/dataset/manytypes4py" \
      --db-path "$DBX" \
      --processes "${PROCESSES:-32}" \
      --per-api-limit "${PER_API_LIMIT:-8}" \
      --max-model-len "$WINDOW" \
      "${EXTRA[@]}"
    "$VENV/bin/python" "$ROOT/code/scripts/run_monitor.py" --db "$DBX"
    ;;
  status)
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
    for ((i = 0; i < REPLICAS; i++)); do
      port=$((PORT0 + i)); printf "port %s: " "$port"
      curl -s -m 3 "http://127.0.0.1:$port/health" >/dev/null && echo UP || echo DOWN
    done
    "$VENV/bin/python" "$ROOT/code/scripts/run_monitor.py" --db "$DB"
    ;;
  stop)
    pkill -f "vllm serve $MODEL" && echo stopped || echo "no vllm for $MODEL"
    ;;
  *) echo "用法: $0 {serve|pilot|main|status|stop}"; exit 2;;
esac
