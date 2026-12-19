import json
import os
import sys
import sqlite3
import re
from typing import Dict, List, Tuple, Optional, Union
from openai import OpenAI
import time
import argparse
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import multiprocessing
from multiprocessing import Manager, Lock, freeze_support
from functools import partial
import random

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'dataset', 'manytypes4py'))

sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'data_processing')))
from graph_budget_fit import fit_graph, count_tokens as _count_tokens

TI_MAX_OUTPUT_TOKENS = 2000
TI_REQUEST_MAX_OUTPUT_TOKENS = int(os.environ.get('TI_REQUEST_MAX_OUTPUT_TOKENS', 3000))
TI_SAFETY_RATIO = 0.9
TI_SYSTEM_PROMPT = ("You are a professional Python type inference expert. Use step-by-step reasoning to analyze code, paying special attention to variable definition methods, scope, and context. For class attributes, distinguish between class-level attributes (Type[class_name]) and instance-level attributes. For framework-specific code, consider the framework's type system rules and prioritize using generalized types. Avoid over-inferring specific implementation types; prefer generalized types like Any when uncertain. After carefully analyzing each variable, return the results in JSON format.")

GRAPH_DOT_SOURCE = {
    'GraphText-v2': ('GraphDot-v2', 'text'), 'GraphDot-v2': ('GraphDot-v2', 'dot'),
    'GraphCode-v2': ('GraphDot-v2', 'graphcode'),
    'DBC-v2-GraphText': ('DBC-v2-GraphDot', 'text'), 'DBC-v2-GraphDot': ('DBC-v2-GraphDot', 'dot'),
    'Shuffled-v2-GraphText': ('Shuffled-v2-GraphDot', 'text'),
    'Shuffled-v2-GraphDot': ('Shuffled-v2-GraphDot', 'dot'),
}
for _lv in ('light', 'medium', 'heavy'):
    GRAPH_DOT_SOURCE[f'DBP-{_lv}-v2-GraphText'] = (f'DBP-{_lv}-v2-GraphDot', 'text')
    GRAPH_DOT_SOURCE[f'DBP-{_lv}-v2-GraphDot'] = (f'DBP-{_lv}-v2-GraphDot', 'dot')

def ti_input_budget(max_model_len):
    return int((max_model_len - TI_MAX_OUTPUT_TOKENS) * TI_SAFETY_RATIO)

def ti_request_max_output(max_model_len):
    return max(TI_MAX_OUTPUT_TOKENS,
               min(TI_REQUEST_MAX_OUTPUT_TOKENS,
                   int(max_model_len) - ti_input_budget(max_model_len)))

_PLACEHOLDER_PAIR = re.compile(r'"(TYPE_\d+)"\s*:\s*"((?:[^"\\]|\\.)*)"')

def parse_type_response(content):
    if not isinstance(content, str):
        return content if isinstance(content, dict) else {}
    text = content.strip()
    if text.startswith('```'):
        text = re.sub(r'^```[a-zA-Z]*\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    out = {}
    for m in _PLACEHOLDER_PAIR.finditer(text):
        try:
            out[m.group(1)] = json.loads(f'"{m.group(2)}"')
        except json.JSONDecodeError:
            out[m.group(1)] = m.group(2)
    return out

def db_connect(db_path):
    conn = sqlite3.connect(db_path, timeout=120)
    conn.execute('PRAGMA busy_timeout=120000')
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA synchronous=NORMAL')
    return conn

ALL_GRAPH_REPRESENTATIONS = [
    'GraphText-v2',
    'GraphDot-v2',
    'GraphCode-v2',
    'DBC-v2-GraphText',
    'DBC-v2-GraphDot',
    'DBP-light-v2-GraphText',
    'DBP-light-v2-GraphDot',
    'DBP-medium-v2-GraphText',
    'DBP-medium-v2-GraphDot',
    'DBP-heavy-v2-GraphText',
    'DBP-heavy-v2-GraphDot',
]
LEGACY_GRAPH_REPRESENTATIONS = [
    'GraphText', 'GraphDot', 'GraphCode', 'CDEP',
    'DBP-1-GraphText', 'DBP-1-GraphDot', 'DBP-3-GraphText', 'DBP-3-GraphDot',
    'DBP-5-GraphText', 'DBP-5-GraphDot',
]

def build_experiments(args):
    if not args.run_all:
        graph_format = os.path.basename(os.path.normpath(args.graph_dir))
        return [
            ('Code' if graph_type == 'code' else graph_format, args.graph_dir, graph_type)
            for graph_type in args.graph_types
        ]

    experiments = [('Code', None, 'code')]
    missing_directories = []
    for graph_format in ALL_GRAPH_REPRESENTATIONS:
        graph_dir = os.path.join(args.dataset_dir, graph_format)
        if not os.path.isdir(graph_dir):
            missing_directories.append(graph_dir)
        experiments.extend(
            (graph_format, graph_dir, graph_type)
            for graph_type in ('ast', 'cfg', 'ddg')
        )
    if missing_directories:
        raise FileNotFoundError(
            "--run-all 缺少以下图目录:\n" + "\n".join(missing_directories)
        )
    return experiments

_manager = None

def get_shared_manager():
    global _manager
    if _manager is None:
        _manager = Manager()
    return _manager

def initialize_api_pool(api_bases, per_api_limit=1):
    manager = get_shared_manager()
    api_bases_lock = manager.Lock()
    slots = [f'{b}#{i}' for b in api_bases for i in range(max(1, per_api_limit))]
    api_bases_pool = manager.list(slots)
    api_bases_in_use = manager.dict()
    with api_bases_lock:
        for base in slots:
            api_bases_in_use[base] = False
    print(f"API资源池初始化完成: {len(slots)} 个槽位 / {len(api_bases)} 个端点")
    return manager, api_bases_lock, api_bases_pool, api_bases_in_use

def strip_slot(base):
    return base.split('#', 1)[0] if base else base

def get_api_base(timeout=600, api_bases_pool=None, api_bases_in_use=None, api_bases_lock=None):
    if api_bases_pool is None or api_bases_lock is None or api_bases_in_use is None:
        raise RuntimeError("API资源池尚未初始化，请先调用initialize_api_pool")
    start_time = time.time()
    pid = os.getpid()
    while time.time() - start_time < timeout:
        with api_bases_lock:
            bases = list(api_bases_pool)
            random.shuffle(bases)
            for base in bases:
                if not api_bases_in_use[base]:
                    api_bases_in_use[base] = True
                    return base
        time.sleep(0.5)
    raise TimeoutError("无法获取可用的API base")

def release_api_base(base, api_bases_in_use=None, api_bases_lock=None):
    if api_bases_in_use is None or api_bases_lock is None:
        return
    pid = os.getpid()
    with api_bases_lock:
        if base in api_bases_in_use:
            api_bases_in_use[base] = False

class TypeInferenceProcessor:
    def __init__(self, api_key: str, model: str, api_base: str = None, graph_dir: str = None, graph_type: str = None, graph_format: str = None, db_path: str = 'type_inference.db', initialize_database: bool = True,
                 temperature: float = 0.2, top_p: float = 1.0, seed: int = -1, max_model_len: int = 32768):
        self.api_key = api_key
        self.max_model_len = max_model_len
        self._last_graph_info = {'graph_kept_fraction': 1.0, 'graph_tokens': 0}
        self.model = model
        self.api_base = api_base
        self.graph_dir = graph_dir
        self.graph_type = graph_type
        self.graph_format = graph_format or ('Code' if graph_type == 'code' else 'legacy')
        self.db_path = db_path
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed

        if initialize_database:
            self.init_database()
    
    def init_database(self):
        conn = db_connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='type_inference'")
        table_exists = cursor.fetchone() is not None

        if table_exists:
            cursor.execute("PRAGMA table_info(type_inference)")
            columns = {row[1] for row in cursor.fetchall()}
            if 'graph_format' not in columns or 'seed' not in columns:
                cursor.execute('DROP TABLE IF EXISTS type_inference_legacy')
                cursor.execute('ALTER TABLE type_inference RENAME TO type_inference_legacy')

        cursor.execute('''
        CREATE TABLE IF NOT EXISTS type_inference (
            dataset_file TEXT,
            file_path TEXT,
            class_name TEXT,
            function_name TEXT,
            variable_name TEXT,
            original_type TEXT,
            inferred_type TEXT,
            is_correct INTEGER,
            graph_type TEXT,
            graph_format TEXT,
            seed INTEGER DEFAULT -1,
            is_basic_type INTEGER,
            compound_level INTEGER,
            graph_kept_fraction REAL DEFAULT 1.0,
            graph_tokens INTEGER DEFAULT 0,
            PRIMARY KEY (dataset_file, file_path, class_name, function_name, variable_name, graph_type, graph_format, seed)
        )
        ''')
        cursor.execute("PRAGMA table_info(type_inference)")
        cols = {row[1] for row in cursor.fetchall()}
        if 'graph_kept_fraction' not in cols:
            cursor.execute("ALTER TABLE type_inference ADD COLUMN graph_kept_fraction REAL DEFAULT 1.0")
        if 'graph_tokens' not in cols:
            cursor.execute("ALTER TABLE type_inference ADD COLUMN graph_tokens INTEGER DEFAULT 0")

        conn.commit()
        conn.close()
    
    def get_compound_level(self, type_str: str) -> int:
        if not type_str:
            return -1
        
        level = 0
        max_level = 0
        for char in type_str:
            if char == '[':
                level += 1
                max_level = max(max_level, level)
            elif char == ']':
                level -= 1
        
        return max_level
    
    def is_basic_type(self, type_str: str) -> bool:
        if not type_str:
            return False
            
        basic_types = {
            'builtins.int', 'builtins.float', 'builtins.str', 'builtins.bool', 
            'builtins.bytes', 'builtins.None', 'builtins.NoneType', 'int', 
            'float', 'str', 'bool', 'bytes', 'None', 'Any', 'typing.Any',
            'Tuple[()]', 'tuple', 'builtins.tuple', 'object', 'builtins.object'
        }
        return type_str in basic_types
    
    def count_successful_inferences(self, db_path: str, dataset_file: str, file_path: str, graph_type: Optional[str], graph_format: str, seed: int = -1) -> int:
        conn = db_connect(db_path)
        cursor = conn.cursor()
        try:
            cursor.execute('''
            SELECT COUNT(*) FROM type_inference
            WHERE dataset_file = ? AND file_path = ? AND graph_type = ?
              AND graph_format = ? AND seed = ? AND inferred_type != "-1"
            ''', (dataset_file, file_path, graph_type, graph_format, seed))
            return cursor.fetchone()[0]
        finally:
            conn.close()
    
    def count_total_variables(self, data: Dict) -> int:
        total = 0
        
        def count_vars(d: Dict) -> int:
            nonlocal total
            for k, v in d.items():
                if k == 'variables':
                    total += len(v)
                elif isinstance(v, dict):
                    count_vars(v)
            return total
        
        return count_vars(data)
    
    def replace_types_with_placeholders(self, data: Dict) -> Tuple[Dict, List[Tuple[str, str, str, str, str, str]]]:
        placeholders = []
        placeholder_counter = 0
        
        def replace_type(value: str, var_name: str, context: Dict) -> str:
            nonlocal placeholder_counter
            if isinstance(value, str) and value.strip():
                placeholder = f"TYPE_{placeholder_counter}"
                placeholder_counter += 1
                class_name = context.get('class_name', None)
                function_name = context.get('function_name', None)
                placeholders.append((placeholder, value, class_name, function_name, var_name, ""))
                return placeholder
            return value
        
        def process_dict(d: Dict, context: Dict = None) -> Dict:
            if context is None:
                context = {}
            
            result = {}
            for k, v in d.items():
                if k == 'variables':
                    result[k] = {var_name: replace_type(var_type, var_name, context) 
                                for var_name, var_type in v.items()}
                elif k == 'class':
                    result[k] = {}
                    for class_name, class_data in v.items():
                        class_context = {**context, 'class_name': class_name}
                        result[k][class_name] = process_dict(class_data, class_context)
                elif k == 'function':
                    result[k] = {}
                    for func_name, func_data in v.items():
                        func_context = {**context, 'function_name': func_name}
                        result[k][func_name] = process_dict(func_data, func_context)
                elif isinstance(v, dict):
                    result[k] = process_dict(v, context)
                else:
                    result[k] = v
            return result
        
        processed_data = process_dict(data)
        return processed_data, placeholders
    
    def get_code_graph(self, dataset_file: str, file_path: str) -> Optional[Dict]:
        if not self.graph_dir or not self.graph_type or self.graph_type == "code":
            return None
            
        graph_file = os.path.join(self.graph_dir, dataset_file)
        
        try:
            if os.path.exists(graph_file):
                with open(graph_file, 'r', encoding='utf-8') as f:
                    graph_data = json.load(f)
                    if file_path in graph_data:
                        file_graphs = graph_data[file_path]
                        if self.graph_type in file_graphs:
                            return file_graphs[self.graph_type]
        except Exception as e:
            print(f"Error reading graph data for {file_path}: {str(e)}")
        
        return None
    
    def fit_code_graph(self, dataset_file: str, file_path: str, data: Dict, placeholders, code_graph):
        info = {'graph_kept_fraction': 1.0, 'graph_tokens': 0}
        if not code_graph or self.graph_type == 'code':
            return code_graph, info
        graph_tokens = _count_tokens(code_graph)
        info['graph_tokens'] = graph_tokens
        base_prompt = self.create_prompt(file_path, data, placeholders, '')
        budget = ti_input_budget(self.max_model_len) - _count_tokens(TI_SYSTEM_PROMPT) - _count_tokens(base_prompt) - 64
        if graph_tokens <= budget:
            return code_graph, info
        src = GRAPH_DOT_SOURCE.get(str(self.graph_format))
        if src is None or not self.graph_dir:
            return code_graph, info
        dot_rep, fmt = src
        dot_dir = os.path.join(os.path.dirname(os.path.normpath(self.graph_dir)), dot_rep)
        try:
            with open(os.path.join(dot_dir, dataset_file), 'r', encoding='utf-8') as f:
                dot_text = json.load(f)[file_path][self.graph_type]
        except Exception as e:
            print(f"budget-fit: 读取 DOT 失败 {dot_rep}/{dataset_file}[{file_path}][{self.graph_type}]: {e}")
            return code_graph, info
        res = fit_graph(dot_text, fmt, max(1, budget), full_text=code_graph)
        info = {'graph_kept_fraction': res.kept_fraction, 'graph_tokens': res.tokens}
        return res.text, info

    def create_prompt(self, file_path: str, data: Dict, placeholders: List[Tuple[str, str, str, str, str, str]], code_graph: str) -> str:
        placeholder_info = []
        for placeholder, original_type, class_name, function_name, var_name, _ in placeholders:
            context = f"- {placeholder}: variable '{var_name}'"
            if class_name:
                context += f", in class '{class_name}'"
            if function_name:
                context += f", in function '{function_name}'"
            placeholder_info.append(context)

        prompt = f"""Please analyze the variable types in the following Python code. The types in the code have been replaced with placeholders (TYPE_0, TYPE_1, etc.).
Return the Python type for each placeholder in JSON format.

IMPORTANT TYPE INFERENCE GUIDANCE:
1. Correctly identifying the outermost container type is most critical (e.g., List, Dict, Set, Tuple, Union, Optional)
2. For container types, try to infer the inner types when possible (e.g., List[int], Dict[str, float])
3. When uncertain about inner types but confident about the container, use Any for inner types (e.g., List[Any], Dict[str, Any])
4. For commonly used type patterns:
   - Use Optional[T] for variables that might be None
   - Use Union[T1, T2] for variables that could be multiple types
   - Distinguish between Tuple (fixed length with specific types) and List (variable length with consistent type)

Code structure:
{json.dumps(data, indent=2, ensure_ascii=False)}
"""

        if code_graph:
            if str(self.graph_format).upper() == 'NL':
                aspect = {'cfg': 'control flow', 'ddg': 'data dependencies', 'ast': 'syntactic structure'}
                prompt += f"""
Additional explanation of the code ({aspect.get(self.graph_type, self.graph_type)}):
{code_graph}
"""
            else:
                prompt += f"""
Code graph information ({self.graph_type}):
{code_graph}
"""

        prompt += f"""
Placeholder context information:
{chr(10).join(placeholder_info)}

Please analyze the code and return JSON containing the inferred types for each placeholder in the following format:
{{
    "TYPE_0": "List[Dict[str, int]]",
    "TYPE_1": "Optional[Union[str, int]]",
    "TYPE_2": "Callable[[int, str], bool]",
    ...
}}

Notes:
1. The response must be valid JSON format
2. For types, you can use either simple names (int, str, bool) or imports from typing module (List, Dict, Optional) without full qualification.
3. For class attributes, pay attention to whether it should be a Type[class_name] type
4. When uncertain about exact details but confident about the container type, prioritize getting the container right
5. Make sure to return types for all placeholders"""
        return prompt
    
    def call_llm(self, prompt: str, api_bases_pool=None, api_bases_in_use=None, api_bases_lock=None) -> Dict:
        temp_api_base = None
        
        if not self.api_base:
            try:
                temp_api_base = get_api_base(api_bases_pool=api_bases_pool, api_bases_in_use=api_bases_in_use, api_bases_lock=api_bases_lock)
                api_base = temp_api_base
            except TimeoutError as e:
                print(f"无法获取API base: {str(e)}")
                raise
        else:
            api_base = self.api_base
        
        try:
            client = OpenAI(
                api_key=self.api_key,
                base_url=strip_slot(api_base),
                timeout=1800,
                max_retries=3,
            )
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": TI_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                top_p=self.top_p,
                seed=(self.seed if self.seed is not None and self.seed >= 0 else None),
                max_tokens=ti_request_max_output(self.max_model_len),
                response_format={"type": "json_object"}
            )
            content = response.choices[0].message.content
            return content
        finally:
            if temp_api_base:
                release_api_base(temp_api_base, api_bases_in_use=api_bases_in_use, api_bases_lock=api_bases_lock)
    
    def extract_outer_type(self, type_str: str) -> str:
        if not type_str or type_str == "-1":
            return ""
        
        normalized = type_str.strip()
        bracket_pos = normalized.find('[')
        if bracket_pos > 0:
            return normalized[:bracket_pos]
        return normalized

    def is_type_correct(self, original_type: str, inferred_type: str, strict: bool = True) -> int:
        if original_type == "-1" or inferred_type == "-1":
            return -1
            
        def normalize_type(type_str: str) -> str:
            type_str = re.sub(r'\s+', '', type_str)
            type_str = re.sub(r'builtins\.', '', type_str)
            type_str = re.sub(r'typing\.', '', type_str)
            return type_str
            
        norm_original = normalize_type(original_type)
        norm_inferred = normalize_type(inferred_type)
        
        if norm_original == norm_inferred:
            return 1
        
        outer_original = self.extract_outer_type(norm_original)
        outer_inferred = self.extract_outer_type(norm_inferred)
        
        if outer_original == outer_inferred:
            return 2
        
        if outer_original == "Optional" and outer_inferred == "Union":
            if "None" in norm_inferred or "NoneType" in norm_inferred:
                return 2
        
        if outer_original == "List" and outer_inferred in ["Sequence", "Iterable"]:
            return 2
        
        if outer_original == "Dict" and outer_inferred == "Mapping":
            return 2
            
        return 0
    
    def save_to_database(self, db_path: str, dataset_file: str, file_path: str, placeholders, inferred_types, graph_type: Optional[str], graph_format: str):
        conn = db_connect(db_path)
        cursor = conn.cursor()

        try:
            for placeholder, original_type, class_name, function_name, var_name, is_correct in placeholders:
                inferred_type = inferred_types.get(placeholder, "-1")

                is_basic = 1 if self.is_basic_type(original_type) else 0

                compound_level = self.get_compound_level(original_type)

                cursor.execute('''
                INSERT OR REPLACE INTO type_inference
                (dataset_file, file_path, class_name, function_name, variable_name, original_type,
                 inferred_type, is_correct, graph_type, graph_format, seed, is_basic_type, compound_level,
                 graph_kept_fraction, graph_tokens)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (dataset_file, file_path, class_name, function_name, var_name, original_type,
                      inferred_type, is_correct, graph_type, graph_format, self.seed, is_basic, compound_level,
                      self._last_graph_info.get('graph_kept_fraction', 1.0), self._last_graph_info.get('graph_tokens', 0)))

            conn.commit()

        except Exception as e:
            print(f"Error saving to database for {file_path}: {str(e)}")
        finally:
            conn.close()
    
    def process_file(self, dataset_file: str, file_path: str, data: Dict, db_path: str, api_bases_pool=None, api_bases_in_use=None, api_bases_lock=None):
        successful_count = self.count_successful_inferences(
            db_path, dataset_file, file_path, self.graph_type, self.graph_format, self.seed
        )
        total_count = self.count_total_variables(data)
        
        if successful_count == total_count and total_count > 0:
            graph_type_str = self.graph_type if self.graph_type else "无图"
            return
        
        processed_data, placeholders = self.replace_types_with_placeholders(data)
        if len(placeholders) == 0:
            graph_type_str = self.graph_type if self.graph_type else "无图"
            return
            
        code_graph = self.get_code_graph(dataset_file, file_path)
        if code_graph is None and self.graph_type != "code":
            graph_type_str = self.graph_type if self.graph_type else "无图"
            return
            
        code_graph, self._last_graph_info = self.fit_code_graph(dataset_file, file_path, processed_data, placeholders, code_graph)

        prompt = self.create_prompt(file_path, processed_data, placeholders, code_graph)
        
        max_tries = 1
        inferred_types = None
        result_placeholders = []
        placeholder_status = {placeholder: -1 for placeholder, _, _, _, _, _ in placeholders}
        best_inferences = {placeholder: "-1" for placeholder, _, _, _, _, _ in placeholders}
        correct_placeholders = set()
        
        for attempt in range(max_tries):
            try:
                inferred_types_response = self.call_llm(prompt, api_bases_pool=api_bases_pool, api_bases_in_use=api_bases_in_use, api_bases_lock=api_bases_lock)
                
                try:
                    inferred_types = parse_type_response(inferred_types_response)

                    if not isinstance(inferred_types, dict) or len(inferred_types) == 0:
                        print(f"收到无效的推断结果：{str(inferred_types_response)[:200]}")
                        continue
                        
                    all_correct = True
                    for placeholder, original_type, class_name, function_name, var_name, _ in placeholders:
                        if placeholder in correct_placeholders:
                            continue
                            
                        inferred_type = inferred_types.get(placeholder, "-1")
                        if inferred_type != "-1":
                            is_correct = self.is_type_correct(original_type, inferred_type)
                            
                            if is_correct > 0:
                                if placeholder_status[placeholder] < is_correct:
                                    placeholder_status[placeholder] = is_correct
                                    best_inferences[placeholder] = inferred_type
                                if is_correct == 1:
                                    correct_placeholders.add(placeholder)
                            elif placeholder_status[placeholder] <= 0:
                                placeholder_status[placeholder] = 0
                                if best_inferences[placeholder] == "-1":
                                    best_inferences[placeholder] = inferred_type
                        
                        if placeholder not in correct_placeholders:
                            all_correct = False
                    
                    
                    if all_correct:
                        print(f"所有变量推断正确，提前结束尝试 {attempt+1}/{max_tries}")
                        break
                        
                except json.JSONDecodeError:
                    print(f"无法解析推断结果")
                    print(inferred_types_response)
                    continue
                    
            except Exception as e:
                print(f"尝试 {attempt+1}/{max_tries} 失败：{str(e)}")
                time.sleep(1)
                continue
        
        for placeholder, original_type, class_name, function_name, var_name, _ in placeholders:
            is_correct = placeholder_status[placeholder]
            result_placeholders.append((placeholder, original_type, class_name, function_name, var_name, is_correct))
        
        self.save_to_database(
            db_path, dataset_file, file_path, result_placeholders,
            best_inferences, self.graph_type, self.graph_format
        )

def process_file_worker(args, api_key, model, api_base, db_path, graph_dir, graph_type, graph_format=None, api_bases_pool=None, api_bases_in_use=None, api_bases_lock=None):
    dataset_file, file_path, file_data = args
    pid = os.getpid()
    
    processor = TypeInferenceProcessor(
        api_key=api_key,
        model=model,
        api_base=api_base,
        graph_dir=graph_dir,
        graph_type=graph_type,
        graph_format=graph_format,
        db_path=db_path
    )
    
    try:
        processor.process_file(dataset_file, file_path, file_data, db_path, api_bases_pool=api_bases_pool, api_bases_in_use=api_bases_in_use, api_bases_lock=api_bases_lock)
        return file_path, True
    except Exception as e:
        graph_type_str = graph_type if graph_type else "无图"
        print(f"\n进程 {pid} 处理文件出错 {file_path} {str(e)}")
        return file_path, False

def parse_args():
    parser = argparse.ArgumentParser(description='Python类型推断工具')
    default_api_bases = [f'http://127.0.0.1:{port}/v1' for port in range(8010, 8013)]
    parser.add_argument('--api-key', default='EMPTY', help='OpenAI API密钥')
    parser.add_argument('--api-bases', nargs='+', default=default_api_bases, help='OpenAI API基础URL列表（可选）')
    parser.add_argument('--model', default='/mnt/gold/lbt/LLM_model/Qwen2.5_7B_Instruct', help='使用的模型名称')
    parser.add_argument('--db-path', default=os.path.join(SCRIPT_DIR, 'results', 'type_inference.db'), help='SQLite数据库文件路径')
    parser.add_argument('--dataset-dir', default=DEFAULT_DATASET_DIR, help='数据集根目录')
    parser.add_argument('--input-dir', default=None, help='输入数据目录；默认是 <dataset-dir>/processed_projects_cleaned')
    parser.add_argument('--graph-dir', default=None, help='单实验代码图目录；默认是 <dataset-dir>/GraphText')
    parser.add_argument('--selected-files-path', default=None, help='待处理文件清单；默认是 <dataset-dir>/selected_files_new.json')
    parser.add_argument('--graph-types', nargs='+', choices=['ast', 'cfg', 'ddg', 'tdg', 'code'], default=['ast', 'cfg', 'ddg', 'code'], help='要测试的图类型列表，例如: --graph-types ast cfg dfg tdg')
    parser.add_argument('--run-all', action='store_true', help='运行代码基线及全部图表示实验；覆盖 --graph-dir 和 --graph-types')
    parser.add_argument('--per-api-limit', type=int, default=8,
                        help='每个 API 端点允许的并发请求数（决定实际并发；旧版固定为 1）')
    parser.add_argument('--processes', type=int, default=len(default_api_bases), help=f'并行处理的进程数（默认：{len(default_api_bases)}，与API基础URL数量相同）')
    parser.add_argument('--temperature', type=float, default=0.2, help='采样温度（E1 协议默认 0.2）')
    parser.add_argument('--top-p', type=float, default=1.0, help='top_p（沿用原实验设置）')
    parser.add_argument('--max-model-len', type=int, default=32768,
                        help='模型上下文窗口（budget-fit：图按 (窗口-2000)*0.9 的输入预算裁剪；Qwen2.5 系 32768）')
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5], help='随机种子列表；每个种子完整跑一遍全部实验配置')
    return parser.parse_args()

def main():
    freeze_support()
    
    args = parse_args()
    args.dataset_dir = os.path.abspath(args.dataset_dir)
    if args.input_dir is None:
        args.input_dir = os.path.join(args.dataset_dir, 'processed_projects_cleaned')
    if args.graph_dir is None:
        args.graph_dir = os.path.join(args.dataset_dir, 'GraphText')
    if args.selected_files_path is None:
        args.selected_files_path = os.path.join(args.dataset_dir, 'selected_files_new.json')
    args.db_path = os.path.abspath(args.db_path)
    os.makedirs(os.path.dirname(args.db_path), exist_ok=True)
    if not os.environ.get('SEQGRAPH_TOKENIZER') and os.path.isdir(args.model):
        os.environ['SEQGRAPH_TOKENIZER'] = args.model
    print(f"token 计数分词器: {os.environ.get('SEQGRAPH_TOKENIZER') or 'tiktoken:cl100k_base'}")
    args.experiments = build_experiments(args)
    print(f"实验配置数: {len(args.experiments)}")
    for graph_format, graph_dir, graph_type in args.experiments:
        print(f"  {graph_format}/{graph_type}: {graph_dir or 'code only'}")

    first_graph_format, first_graph_dir, first_graph_type = args.experiments[0]
    TypeInferenceProcessor(
        api_key=args.api_key,
        model=args.model,
        graph_dir=first_graph_dir,
        graph_type=first_graph_type,
        graph_format=first_graph_format,
        db_path=args.db_path,
    )
    
    manager, api_bases_lock, api_bases_pool, api_bases_in_use = initialize_api_pool(
        args.api_bases, per_api_limit=args.per_api_limit)
    
    all_files = []
    try:
        selected_files_path = args.selected_files_path
        with open(selected_files_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            selected_files = data.get('selected_files', [])
            print(f"从{selected_files_path}中读取了{len(selected_files)}个文件")
            processed_count = 0
            
            for file_info in selected_files:      
                repo_name = file_info.get('repo_name', '')
                file_path = file_info.get('file_path', '')
                
                if not repo_name or not file_path:
                    continue
                
                dataset_file = f"{repo_name}.json"
                
                full_dataset_path = os.path.join(args.input_dir, dataset_file)
                if os.path.exists(full_dataset_path):
                    try:
                        with open(full_dataset_path, 'r', encoding='utf-8') as dataset_file:
                            dataset_data = json.load(dataset_file)
                            if file_path in dataset_data:
                                file_data = dataset_data[file_path]
                                all_files.append((repo_name + ".json", file_path, file_data))
                                processed_count += 1
                            else:
                                print(f"警告: 数据集文件 {full_dataset_path} 中找不到路径 {file_path}")
                    except Exception as e:
                        print(f"读取数据集文件出错 {full_dataset_path}: {str(e)}")
                else:
                    print(f"警告: 找不到数据集文件 {full_dataset_path}")
                    
            print(f"成功加载 {len(all_files)} 个文件进行处理")
    except Exception as e:
        print(f"读取selected_files.json出错: {str(e)}")
        print("将回退到扫描目录模式...")
        
        for filename in os.listdir(args.input_dir):
            if filename.endswith('.json'):
                file_path = os.path.join(args.input_dir, filename)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        for file_path, file_data in data.items():
                            all_files.append((filename, file_path, file_data))
                except Exception as e:
                    print(f"Error reading {filename}: {str(e)}")
    
    run_inference_by_file(all_files, args, api_bases_pool, api_bases_in_use, api_bases_lock)

def run_inference_by_file(all_files, args, api_bases_pool, api_bases_in_use, api_bases_lock):
    db_path = args.db_path
    
    pool = multiprocessing.Pool(processes=args.processes)
    
    with tqdm(total=len(all_files), desc="Processing files") as pbar:
        for result in pool.imap_unordered(partial(process_file_by_graph_types, 
                                                  args=args, 
                                                  db_path=db_path, 
                                                  api_bases_pool=api_bases_pool, 
                                                  api_bases_in_use=api_bases_in_use, 
                                                  api_bases_lock=api_bases_lock), all_files):
            file_path, success = result
            pbar.update(1)
    
    pool.close()
    pool.join()

def process_file_by_graph_types(file_info, args, db_path, api_bases_pool, api_bases_in_use, api_bases_lock):
    dataset_file, file_path, file_data = file_info
    pid = os.getpid()
    
    try:
        def run_seed(seed, graph_format, graph_dir, graph_type, slot):
            TypeInferenceProcessor(
                api_key=args.api_key,
                model=args.model,
                api_base=slot,
                graph_dir=graph_dir,
                graph_type=graph_type,
                graph_format=graph_format,
                db_path=db_path,
                initialize_database=False,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=seed,
                max_model_len=args.max_model_len,
            ).process_file(dataset_file, file_path, file_data, db_path,
                           api_bases_pool=api_bases_pool,
                           api_bases_in_use=api_bases_in_use,
                           api_bases_lock=api_bases_lock)

        for graph_format, graph_dir, graph_type in args.experiments:
            slot = get_api_base(api_bases_pool=api_bases_pool,
                                api_bases_in_use=api_bases_in_use,
                                api_bases_lock=api_bases_lock)
            try:
                seeds = list(args.seeds)
                if seeds:
                    run_seed(seeds[0], graph_format, graph_dir, graph_type, slot)
                    rest = seeds[1:]
                    if rest:
                        with ThreadPoolExecutor(max_workers=len(rest)) as ex:
                            list(ex.map(lambda s: run_seed(s, graph_format, graph_dir,
                                                           graph_type, slot), rest))
            finally:
                release_api_base(slot, api_bases_in_use=api_bases_in_use,
                                 api_bases_lock=api_bases_lock)
        return file_path, True
    except Exception as e:
        print(f"\n进程 {pid} 处理文件出错 {file_path}: {str(e)}")
        return file_path, False

if __name__ == '__main__':
    main()
