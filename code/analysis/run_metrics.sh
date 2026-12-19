set -euo pipefail
cd "$(dirname "$0")/.."
M=analysis/results_merged; O=analysis/out; mkdir -p "$O"

echo "== E2 漏洞检测指标 =="
for f in "$M"/bigvul_*.db "$M"/primevul_*.db; do b=$(basename "$f" .db)
  python3 analysis/e2_vd_metrics.py --db "$f" --csv "$O/e2_$b.csv" > "$O/e2_$b.txt"
  echo "   $b"
done
C="$M/bigvul_CodeLlama-7b-Instruct-hf.db"
python3 analysis/e2_vd_metrics.py --db "$C" --untruncated-only --csv "$O/e2_bigvul_CodeLlama-7b_untrunc.csv" > "$O/e2_bigvul_CodeLlama-7b_untrunc.txt"
python3 analysis/e2_vd_metrics.py --db "$C" --core-only        --csv "$O/e2_bigvul_CodeLlama-7b_core.csv"    > "$O/e2_bigvul_CodeLlama-7b_core.txt"
echo "   CodeLlama-7B 的未尾截子集 / 核心子集"

echo "== E3 类型推断三级指标 =="
for f in "$M"/ti_*.db; do b=$(basename "$f" .db)
  python3 analysis/e3_ti_metrics.py --db "$f" --csv "$O/e3_$b.csv" > "$O/e3_$b.txt"
  echo "   $b"
done

echo "== E1 多种子统计检验 =="
for f in "$M"/bigvul_*.db "$M"/primevul_*.db; do b=$(basename "$f" .db)
  python3 analysis/e1_stats.py vd --db "$f" --baseline code --csv "$O/e1_$b.csv" > "$O/e1_$b.txt"
done
for gt in ast cfg ddg; do
  python3 analysis/e1_stats.py ti --db "$M/ti_Qwen2.5-Coder-32B_E1.db" --graph-type "$gt" \
    --baseline Code --csv "$O/e1_ti_E1_$gt.csv" > "$O/e1_ti_E1_$gt.txt"
done
for f in "$M"/ti_*_TABLEI.db; do b=$(basename "$f" .db)
  python3 analysis/e1_stats.py ti --db "$f" --baseline Code --csv "$O/e1_$b.csv" > "$O/e1_$b.txt"
done
echo "   完成；CSV 在 $O/"
