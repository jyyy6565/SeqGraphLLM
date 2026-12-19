# Sequence or Graph? Unlocking Code Graphs for Large Language Models in Code Intelligence

Official replication package for **"Sequence *or* Graph? Unlocking Code Graphs for Large Language Models in Code Intelligence"**.

This repository contains the code graph extraction, serialization (`GraphDot`, `GraphNL`, `GraphCode`), budget-aware simplification (`DBC`, `DBP`), LLM inference and evaluation pipelines for **C/C++ Vulnerability Detection** (Big-Vul, PrimeVul) and **Python Type Inference** (ManyTypes4Py), together with frozen prompt templates, model configurations, fixed evaluation sample manifests, and supplementary breakdowns referenced in the paper.

---

## 1. Repository Structure

```text
SeqGraphLLM/
├── LICENSE
├── README.md
├── manifests/
│   └── evaluation_samples.csv
├── prompts/
│   ├── vd_code_only.json
│   ├── vd_code_graph.json
│   ├── ti_code_only.json
│   └── ti_code_graph.json
└── code/
    ├── requirements.txt
    ├── data_processing/
    │   ├── code_to_graphs.py
    │   ├── cpg_parser.py
    │   ├── graph_simplify_v2.py
    │   ├── graph_degree_simplifier.py
    │   ├── graph_budget_fit.py
    │   ├── graphcomp_dot_to_text.py
    │   ├── prepare_ti.py
    │   ├── regenerate_bigvul.py
    │   ├── regenerate_manytypes4py.py
    │   ├── rederive_manytypes4py_v2.py
    │   ├── build_exemption_lists.py
    │   ├── test_graph_simplify_v2.py
    │   ├── test_graph_budget_fit.py
    │   └── utils/
    │       ├── parseCode.py
    │       ├── processDatasets.py
    │       ├── ast_utils.py
    │       ├── cfg_utils.py
    │       ├── cdg_utils.py
    │       └── ddg_utils.py
    ├── vulnerability_detection/
    │   ├── vulnerability_detection.py
    │   ├── model.yaml
    │   ├── config.yaml
    │   ├── prompt.yaml
    │   └── utils/
    │       ├── __init__.py
    │       ├── build_prompt.py
    │       ├── getText.py
    │       └── mySql.py
    ├── type_inference/
    │   └── type_inference.py
    ├── experiments/
    │   └── glm53/
    │       └── scripts/
    │           ├── glm_common.py
    │           ├── vd_prompts.py
    │           ├── make_manifests.py
    │           ├── run_vd_glm.py
    │           ├── run_ti_glm.py
    │           ├── glm53_results.py
    │           └── run_all.sh
    ├── scripts/
    │   ├── gen_nl_explanations.py
    │   ├── gen_shuffled_graphs.py
    │   ├── gen_shuffled_manytypes4py.py
    │   ├── rebuild_failed_graphs.py
    │   ├── make_ti_shards.py
    │   ├── run_vd.sh
    │   └── run_ti.sh
    └── analysis/
        ├── audit_dataset.py
        ├── token_precheck.py
        ├── merge_dbs.py
        ├── e1_stats.py
        ├── e2_vd_metrics.py
        ├── e3_ti_metrics.py
        ├── e8_compression_stats.py
        ├── make_tables.py
        ├── make_all_tables.py
        └── run_metrics.sh
```

---

## 2. Environment Setup

### Requirements
- Python `>= 3.11`
- [Joern](https://joern.io/) (for C/C++ CPG extraction on Big-Vul and PrimeVul)
- [vLLM](https://github.com/vllm-project/vllm) (for serving local open-weight LLMs with OpenAI-compatible APIs)

### Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt
```

### Offline Unit Tests
Verify the graph simplification (`DBC`/`DBP`) and budget-fit modules offline:
```bash
cd code/data_processing
python3 test_graph_simplify_v2.py
python3 test_graph_budget_fit.py
```

---

## 3. Benchmarks, Sample Manifests, Prompts, and Models

### Evaluation Benchmarks & Fixed Manifests
`manifests/evaluation_samples.csv` lists the exact fixed evaluation samples used in the final paper tables:
- **Big-Vul (Vulnerability Detection)**: `483` vulnerable/patched repair pairs (`966` functions).
- **ManyTypes4Py (Type Inference)**: `449` Python files (`1,341` target type positions).
- **PrimeVul (Cross-Dataset Validation)**: `435` balanced repair pairs (`870` functions).

> **Annotation Masking Order (ManyTypes4Py)**: `code/data_processing/prepare_ti.py` strips all explicit target type annotations and type comments from Python source files *before* extracting and serializing AST, CFG, and DFG representations. Original annotations are retained strictly for scoring.

### Frozen Prompts & Configurations
- `prompts/vd_code_only.json` & `prompts/vd_code_graph.json`: Frozen prompt templates for vulnerability detection (code-only and graph-augmented conditions).
- `prompts/ti_code_only.json` & `prompts/ti_code_graph.json`: Frozen prompt templates for type inference.
- `code/vulnerability_detection/model.yaml`: Context window settings (`max_length`) for all six local models.
- `code/vulnerability_detection/config.yaml` & `prompt.yaml`: Task instructions, graph definitions, and CWE metadata.

### Evaluated Models & Decoding Protocol
| Model | Context Window | Decoding Protocol |
|---|---:|---|
| Llama-3-8B-Instruct | 8,192 | 5 independent seeds (`1..5`), `temperature=0.2` |
| CodeLlama-7B-Instruct | 16,384 | 5 independent seeds (`1..5`), `temperature=0.2` |
| CodeLlama-34B-Instruct | 16,384 | 5 independent seeds (`1..5`), `temperature=0.2` |
| Qwen2.5-7B-Instruct | 32,768 | 5 independent seeds (`1..5`), `temperature=0.2` |
| Qwen2.5-Coder-7B-Instruct | 32,768 | 5 independent seeds (`1..5`), `temperature=0.2` |
| Qwen2.5-Coder-32B-Instruct | 32,768 | 5 independent seeds (`1..5`), `temperature=0.2` |
| GLM-5.3 (API) | 32,768 | Single deterministic run, `temperature=0.0` |

---

## 4. Reproducing the Experiments

### Step 1: Graph Extraction, Serialization, and Simplification
```bash
# C/C++ (Big-Vul / PrimeVul): extract CPGs, serialize (GraphDot / GraphNL / GraphCode), and apply DBC / DBP
python3 code/data_processing/regenerate_bigvul.py --help

# Python (ManyTypes4Py): strip target annotations first, then extract and serialize graphs
python3 code/data_processing/prepare_ti.py --help
python3 code/data_processing/regenerate_manytypes4py.py --help

# Optional: generate NL explanations (Table III) and degree-preserving shuffled graphs
python3 code/scripts/gen_nl_explanations.py --help
python3 code/scripts/gen_shuffled_graphs.py --help
python3 code/scripts/gen_shuffled_manytypes4py.py --help
```

### Step 2: Vulnerability Detection Inference (Tables I, III, IV, VII & Figs. 3, 5, 6)
Configure local paths via environment variables (`ROOT`, `VENV`, `MODEL_ROOT`, `DB_DIR`) and launch vLLM + evaluation:
```bash
# Start local vLLM server for a model in code/vulnerability_detection/model.yaml
MODEL_TAG=CodeLlama-7b-Instruct-hf WINDOW=16384 bash code/scripts/run_vd.sh serve-model

# Run single-graph (Table I), multi-graph (Fig. 3), serialization (Fig. 5), or simplification (Fig. 6)
MODEL_TAG=CodeLlama-7b-Instruct-hf bash code/scripts/run_vd.sh vd-tablei
MODEL_TAG=CodeLlama-7b-Instruct-hf bash code/scripts/run_vd.sh vd-rest
```

### Step 3: Type Inference Evaluation (Tables II, III, V & Figs. 4, 5, 6)
```bash
# Start vLLM server and run ManyTypes4Py evaluation
MODEL=/path/to/Qwen2.5-Coder-32B-Instruct WINDOW=32768 bash code/scripts/run_ti.sh serve
MODEL=/path/to/Qwen2.5-Coder-32B-Instruct bash code/scripts/run_ti.sh main
```

### Step 4: GLM-5.3 API Evaluation (Tables I & II)
Set your API credentials via environment variables (never hardcode keys in files):
```bash
export GLM_API_KEY="YOUR_API_KEY"
python3 code/experiments/glm53/scripts/run_vd_glm.py --help
python3 code/experiments/glm53/scripts/run_ti_glm.py --help
```

### Step 5: Metric Scoring, Statistical Tests, and Compression Analysis
```bash
# Merge shard SQLite databases if run across multiple GPUs
python3 code/analysis/merge_dbs.py --out results/merged.db shard1.db shard2.db

# Compute VD metrics (Acc, Precision, Recall, PosRate, F1, MCC)
python3 code/analysis/e2_vd_metrics.py --db results/bigvul.db --csv out/e2_bigvul.csv

# Compute TI metrics (EM, BM, usable prediction coverage)
python3 code/analysis/e3_ti_metrics.py --db results/ti.db --csv out/e3_ti.csv

# Multi-seed statistical tests (Welch's t-test / Wilcoxon)
python3 code/analysis/e1_stats.py vd --db results/bigvul.db --baseline code --csv out/e1_bigvul.csv

# Token reduction statistics for DBC vs. DBP (Table VI)
python3 code/analysis/e8_compression_stats.py --help

# Or run the batch evaluation pipeline
bash code/analysis/run_metrics.sh
```

---

## 5. Supplementary Breakdowns

The following detailed breakdowns complement Section III-A1 and Section III-C of the manuscript on the unified fixed evaluation manifests (Big-Vul: 483 pairs / 966 functions; ManyTypes4Py: 449 files / 1,341 positions).

### 5.1 CodeLlama-7B Classification Breakdown on Big-Vul (5-Seed Mean ± Std)

| Condition | Acc (%) | Precision (%) | Recall (%) | Pred.-Pos. Rate (%) | F1 (%) | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Code only | 50.12 ± 0.70 | 50.11 ± 0.64 | 54.95 ± 1.73 | 54.82 ± 1.13 | 52.41 ± 1.12 | 0.0025 ± 0.0140 |
| Code + CFG | **55.03 ± 0.55** | **53.28 ± 0.36** | **81.66 ± 0.63** | 76.63 ± 0.31 | **64.49 ± 0.44** | **0.1189 ± 0.0131** |
| Code + DFG | 54.95 ± 0.89 | 53.26 ± 0.59 | 80.83 ± 0.98 | 75.88 ± 0.52 | 64.21 ± 0.71 | 0.1157 ± 0.0209 |
| Code + AST | 53.08 ± 1.04 | 52.15 ± 0.73 | 74.87 ± 1.04 | 71.78 ± 0.59 | 61.48 ± 0.82 | 0.0685 ± 0.0229 |

### 5.2 General-Purpose LLM Ablations (Llama-3-8B & Qwen2.5-7B)

**NL-Explanation Ablation**

| Benchmark (Metric) | Model | Code only | Code + NL | Code + Graph |
|---|---|---:|---:|---:|
| Big-Vul (Acc, %, CFG GraphNL) | Llama3-8B | 52.38 | 53.44 | 52.63 |
| Big-Vul (Acc, %, CFG GraphNL) | Qwen2.5-7B | 50.97 | 50.25 | 51.53 |
| ManyTypes4Py (EM, %, DFG GraphNL) | Llama3-8B | 22.92 | 19.51 | 14.09 |
| ManyTypes4Py (EM, %, DFG GraphNL) | Qwen2.5-7B | 30.87 | 31.38 | 30.32 |

**Serialization Format Ablation**

| Benchmark (Metric) | Model | Graph | GraphDot | GraphNL | GraphCode |
|---|---|---|---:|---:|---:|
| Big-Vul (Acc, %) | Llama3-8B | AST / CFG / DFG | 57.14 / 55.30 / 56.23 | 53.54 / 52.63 / 54.80 | 54.12 / 56.52 / 55.18 |
| Big-Vul (Acc, %) | Qwen2.5-7B | AST / CFG / DFG | 51.01 / 51.47 / 50.99 | 50.75 / 51.53 / 50.75 | 51.06 / 50.35 / 50.97 |
| ManyTypes4Py (EM, %) | Llama3-8B | AST / CFG / DFG | 15.41 / 14.53 / 14.93 | 13.93 / 15.14 / 14.09 | 14.41 / 16.78 / 16.44 |
| ManyTypes4Py (EM, %) | Qwen2.5-7B | AST / CFG / DFG | 31.26 / 31.39 / 31.51 | 30.35 / 31.20 / 30.32 | 30.40 / 30.71 / 30.72 |

### 5.3 Big-Vul Input Audit & Shared Unpruned Balanced Subset

**Input Audit (966 instances × 5 seeds = 4,830 requests/row)**

| Model | Condition | Additional Pruning (%) | Input Truncation (%) | Invalid Outputs (%) |
|---|---|---:|---:|---:|
| Llama3-8B | Code / CFG / DFG / AST | -- / 13.04 / 48.03 / 59.21 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 |
| Qwen2.5-7B | Code / CFG / DFG / AST | -- / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 |

**Shared Unpruned Balanced Subset Across All Seven Models (168 complete repair pairs / 336 instances)**

| Model | Metric | Code | CFG | DFG | AST |
|---|---|---:|---:|---:|---:|
| Llama3-8B | Acc (%) / F1 (%) / MCC | 49.94 / 2.77 / -0.0056 | 50.00 / 0.00 / 0.0000 | 50.00 / 0.00 / 0.0000 | 50.00 / 0.00 / 0.0000 |
| CodeLlama-7B | Acc (%) / F1 (%) / MCC | 51.01 / 54.28 / 0.0207 | 60.77 / 61.19 / 0.2157 | 61.67 / 66.32 / 0.2427 | 61.37 / 68.83 / 0.2597 |
| CodeLlama-34B | Acc (%) / F1 (%) / MCC | 49.88 / 0.00 / -0.0219 | 50.00 / 0.00 / 0.0000 | 50.00 / 0.00 / 0.0000 | 50.00 / 0.00 / 0.0000 |
| Qwen2.5-7B | Acc (%) / F1 (%) / MCC | 51.01 / 5.73 / 0.0742 | 50.60 / 2.35 / 0.0774 | 50.83 / 3.28 / 0.0914 | 50.30 / 1.18 / 0.0546 |
| Qwen2.5-Coder-7B | Acc (%) / F1 (%) / MCC | 51.43 / 14.63 / 0.0564 | 50.48 / 8.77 / 0.0231 | 50.60 / 7.14 / 0.0321 | 50.00 / 6.87 / 0.0000 |
| Qwen2.5-Coder-32B | Acc (%) / F1 (%) / MCC | 52.62 / 27.63 / 0.0723 | 51.96 / 25.62 / 0.0556 | 52.50 / 26.65 / 0.0705 | 53.10 / 29.00 / 0.0842 |
| GLM-5.3 | Acc (%) / F1 (%) / MCC | 53.27 / 34.31 / 0.0802 | 52.98 / 35.25 / 0.0711 | 55.06 / 39.84 / 0.1173 | 53.57 / 35.54 / 0.0862 |

### 5.4 DBC vs. DBP Serialized DFG Length-Matching Rates

| Dataset | Format | 5% Tolerance | 10% Tolerance | 15% Tolerance | 20% Tolerance |
|---|---|---:|---:|---:|---:|
| Big-Vul | GraphNL | 3.48% | 3.50% | 3.92% | 4.77% |
| Big-Vul | GraphDot | 3.48% | 3.53% | 3.83% | 4.67% |
| ManyTypes4Py | GraphNL | 0.00% | 0.04% | 0.09% | 0.18% |
| ManyTypes4Py | GraphDot | 0.00% | 0.00% | 0.04% | 0.13% |

---

## 6. License

This project is released under the terms of the [LICENSE](LICENSE) file.
