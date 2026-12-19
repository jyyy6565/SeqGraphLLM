set -euo pipefail
cd "$(dirname "$0")"
VD_MIN=${1:-330}; TI_MIN=${2:-150}; ABL_MIN=${3:-60}
CONC=${CONC:-5}
COMMON="--start-concurrency $CONC --fixed-concurrency --report-every 60"
M=../manifests; R=../results; L=../logs

if [ "$VD_MIN" -gt 0 ]; then
echo "== Phase A: Big-Vul VD 32K main (${VD_MIN} min) =="
python3 run_vd_glm.py --window 32768 --order $M/bigvul_main_order_seed20260903.txt --db $R/bigvul_glm-5.3_32k.db \
    --deadline-min "$VD_MIN" --token-cap 700000000 $COMMON 2>&1 | tee -a $L/phaseA_vd32k.log
fi

echo "== Phase B: ManyTypes4Py TI 32K (${TI_MIN} min) =="
python3 run_ti_glm.py --window 32768 --order $M/mt4py_order_seed20260905.json --db $R/ti_glm-5.3_32k.db \
    --deadline-min "$TI_MIN" --token-cap 200000000 $COMMON 2>&1 | tee -a $L/phaseB_ti32k.log

echo "== Phase C: context ablation on 444 nested IDs: 32K (fill gaps) then 1M (${ABL_MIN} min total) =="
HALF=$(( ABL_MIN / 2 ))
python3 run_vd_glm.py --window 32768 --order $M/bigvul_ablation_1m_444.txt --db $R/bigvul_glm-5.3_32k.db \
    --deadline-min "$HALF" $COMMON 2>&1 | tee -a $L/phaseC_vd32k_abl.log
python3 run_vd_glm.py --window 1000000 --order $M/bigvul_ablation_1m_444.txt --db $R/bigvul_glm-5.3_1m.db \
    --deadline-min "$HALF" --max-tokens 4096 $COMMON 2>&1 | tee -a $L/phaseC_vd1m_abl.log

echo "== Phase D: 5 min gap fill on main order (补零星失败请求，顺带延长前缀) =="
python3 run_vd_glm.py --window 32768 --order $M/bigvul_main_order_seed20260903.txt --db $R/bigvul_glm-5.3_32k.db \
    --deadline-min 5 $COMMON 2>&1 | tee -a $L/phaseD_fill.log

echo "== report =="
python3 progress_report.py
