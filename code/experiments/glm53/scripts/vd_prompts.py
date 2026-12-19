from __future__ import annotations
import os, sys, re
from glm_common import CODE_DIR, count_tokens

VD_DIR = os.path.join(CODE_DIR, 'vulnerability_detection')
sys.path.insert(0, VD_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, 'data_processing'))
os.environ.pop('SEQGRAPH_TOKENIZER', None)
from vulnerability_detection import (
    build_query, input_budget, get_code, QUERY_HEADER, check_output_format_and_correctness, extract_is_vul)
from utils.build_prompt import BuildPrompt
from utils.getText import get_text

DATASET = os.path.join(CODE_DIR, 'dataset', 'bigvul')
CONDITIONS = ['code', 'cfg', 'dfg', 'ast']
_PROMPT_CACHE = {}

def prefix_messages(graph_format: str):
    key = graph_format
    if key not in _PROMPT_CACHE:
        graph_type = re.sub(r'_DBP-\w+?(?:-dot)?$', '', graph_format, flags=re.IGNORECASE)
        _PROMPT_CACHE[key] = BuildPrompt(current_file_path=VD_DIR, template_type='expertise', shot_number=0,
                                         graph_type=graph_type, datasets_name='bigvul').build_prompt()
    return _PROMPT_CACHE[key]

def get_answer(testcase_id, part):
    ans = get_text(DATASET, testcase_id, None, 'answer')
    ans = {'is_vul': ans['is_vul'], 'CWE_ID': ans['CWE_ID']}
    if part == 'after':
        ans['is_vul'] = '0'
    return ans

def build_messages(testcase_id, part, graph_format, window, budget_scale=1.0):
    prefix = prefix_messages(graph_format)
    prefix_tokens = sum(count_tokens(m['content']) for m in prefix)
    code_part = QUERY_HEADER + 'Code:\n' + get_code(DATASET, testcase_id, part) + '\n'
    base_graph_budget = input_budget(window) - prefix_tokens - count_tokens(code_part)
    if graph_format == 'code':
        q, info = build_query(DATASET, testcase_id, part, 'code')
    else:
        q, info = build_query(DATASET, testcase_id, part, graph_format,
                              graph_budget=max(1, int(base_graph_budget * budget_scale)))
    msgs = [dict(m) for m in prefix] + [{'role': 'user', 'content': q}]
    info = dict(info)
    info['prompt_tokens_est'] = prefix_tokens + count_tokens(q)
    return msgs, info

def raw_graph_tokens(testcase_id, part, graph_format):
    if graph_format == 'code':
        return 0
    q, _ = build_query(DATASET, testcase_id, part, graph_format)
    return count_tokens(q)
