import os
import re
from typing import List, Dict, Set, Tuple
from collections import defaultdict

def ensure_directory(path: str):
    if not os.path.exists(path):
        os.makedirs(path)

def parse_graph_line(line: str) -> Tuple[str, str, str]:
    pattern = r'\- \[(\d+)\] (.+?) → (.+?) → \[(\d+)\] (.+)'
    match = re.match(pattern, line.strip())
    if match:
        src_id, src_desc, edge_type, dst_id, dst_desc = match.groups()
        src = f"[{src_id}] {src_desc}"
        dst = f"[{dst_id}] {dst_desc}"
        return src, edge_type, dst
    return None, None, None

def build_graph(graph_text: str) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    out_edges = defaultdict(set)
    in_edges = defaultdict(set)
    
    for line in graph_text.split('\n'):
        if line.strip():
            src, edge_type, dst = parse_graph_line(line)
            if src and dst:
                out_edges[src].add(dst)
                in_edges[dst].add(src)
    
    return out_edges, in_edges

def simplify_graph_by_degree(graph_text: str, min_out_degree: int, min_in_degree: int) -> str:
    out_edges, in_edges = build_graph(graph_text)
    
    keep_nodes = set()
    
    for node in out_edges:
        if len(out_edges[node]) >= min_out_degree:
            keep_nodes.add(node)
    
    for node in in_edges:
        if len(in_edges[node]) >= min_in_degree:
            keep_nodes.add(node)
    
    simplified_lines = []
    for line in graph_text.split('\n'):
        if line.strip():
            src, edge_type, dst = parse_graph_line(line)
            if src in keep_nodes or dst in keep_nodes:
                simplified_lines.append(line)
    
    return '\n'.join(simplified_lines)

def read_graph_file(vul_id: str, graph_type: str, phase: str) -> str:
    file_path = os.path.join("./bigvul", str(vul_id), f"{vul_id}-text-out", 
                            phase, graph_type, f"{graph_type}.txt")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return ""

def process_vulnerability(vul_id: str, min_out_degree: int, min_in_degree: int):
    graph_types = ["cfg", "ddg", "ast"]
    phases = ["before", "after"]
    
    output_base = os.path.join("./bigvul", str(vul_id), f"{vul_id}-{min_out_degree}-{min_in_degree}-simp-out")
    
    for phase in phases:
        for graph_type in graph_types:
            graph_text = read_graph_file(vul_id, graph_type, phase)
            if not graph_text:
                continue
                
            simplified_text = simplify_graph_by_degree(graph_text, min_out_degree, min_in_degree)
                
            output_dir = os.path.join(output_base, phase, graph_type)
            ensure_directory(output_dir)
            
            output_file = os.path.join(output_dir, f"{graph_type}.txt")
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(simplified_text)

def parse_dot_graph(dot_content: str) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]], Dict[str, str], List[str]]:
    out_edges = defaultdict(set)
    in_edges = defaultdict(set)
    node_attrs = {}
    edge_lines = []
    
    node_pattern = r'"(\d+)" \[label = <(.+?)> \]'
    for match in re.finditer(node_pattern, dot_content):
        node_id, label = match.groups()
        node_id = f'"{node_id}"'
        node_attrs[node_id] = label
    
    edge_pattern = r'"(\d+)" -> "(\d+)"'
    for match in re.finditer(edge_pattern, dot_content):
        src_id, dst_id = match.groups()
        src_id = f'"{src_id}"'
        dst_id = f'"{dst_id}"'
        
        out_edges[src_id].add(dst_id)
        in_edges[dst_id].add(src_id)
        edge_lines.append(f'  {src_id} -> {dst_id} ')
    
    return out_edges, in_edges, node_attrs, edge_lines

def simplify_dot_graph(dot_content: str, min_out_degree: int, min_in_degree: int) -> str:
    graph_name_match = re.search(r'digraph "(.*?)" {', dot_content)
    graph_name = graph_name_match.group(1) if graph_name_match else "graph"
    
    out_edges, in_edges, node_attrs, edge_lines = parse_dot_graph(dot_content)
    
    keep_nodes = set()
    
    for node in out_edges:
        if len(out_edges[node]) >= min_out_degree:
            keep_nodes.add(node)
    
    for node in in_edges:
        if len(in_edges[node]) >= min_in_degree:
            keep_nodes.add(node)
    
    keep_edges = []
    additional_nodes = set()
    
    for line in edge_lines:
        match = re.search(r'"(\d+)" -> "(\d+)"', line)
        if match:
            src_id = f'"{match.group(1)}"'
            dst_id = f'"{match.group(2)}"'
            if src_id in keep_nodes or dst_id in keep_nodes:
                keep_edges.append(line)
                additional_nodes.add(src_id)
                additional_nodes.add(dst_id)
    
    keep_nodes.update(additional_nodes)
    
    simplified_dot = f'digraph "{graph_name}" {{\n'
    simplified_dot += '  node [shape="rect"];\n'
    
    for node in keep_nodes:
        if node in node_attrs:
            simplified_dot += f'  {node} [label = <{node_attrs[node]}> ]\n'
    
    for line in keep_edges:
        simplified_dot += f'{line}\n'
    
    simplified_dot += '}\n'
    return simplified_dot

def read_dot_file(vul_id: str, graph_type: str, phase: str) -> str:
    file_path = os.path.join("./bigvul", str(vul_id), f"{vul_id}-dot-out", 
                            phase, graph_type, f"{graph_type}.dot")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return ""

def process_vulnerability_dot(vul_id: str, min_out_degree: int, min_in_degree: int):
    graph_types = ["cfg", "ddg", "ast"]
    phases = ["before", "after"]
    
    output_base = os.path.join("./bigvul", str(vul_id), f"{vul_id}-{min_out_degree}-{min_in_degree}-simp_dot-out")
    
    for phase in phases:
        for graph_type in graph_types:
            dot_content = read_dot_file(vul_id, graph_type, phase)
            if not dot_content:
                continue
                
            simplified_dot = simplify_dot_graph(dot_content, min_out_degree, min_in_degree)

            if simplified_dot and graph_type == "cfg":
                print(f"已简化 {vul_id} 的 {phase} {graph_type} DOT图")
                
            output_dir = os.path.join(output_base, phase, graph_type)
            ensure_directory(output_dir)
            
            output_file = os.path.join(output_dir, f"{graph_type}.dot")
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(simplified_dot)

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='按度简化漏洞图')
    parser.add_argument('--min-out-degree', type=int, default=5, help='最小出度')
    parser.add_argument('--min-in-degree', type=int, default=5, help='最小入度')
    parser.add_argument('--exclude-file', type=str, default='ids.txt', help='文件路径，包含需要排除的漏洞ID列表（每行一个ID）')
    parser.add_argument('--format', type=str, choices=['txt', 'dot', 'both'], default='txt', help='图形式：txt, dot, 或同时处理两种')
    args = parser.parse_args()

    exclude_ids = set()
    if args.exclude_file:
        try:
            with open(args.exclude_file, 'r') as f:
                exclude_ids = set(line.strip() for line in f if line.strip())
            print(f"从排除列表中读取了 {len(exclude_ids)} 个ID")
        except Exception as e:
            print(f"读取排除列表文件时出错: {str(e)}")

    base_dir = "./bigvul"
    vul_ids = [d for d in os.listdir(base_dir) 
               if os.path.isdir(os.path.join(base_dir, d)) and d.isdigit()
               and d not in exclude_ids]
    
    print(f"找到 {len(vul_ids)} 个需要处理的漏洞ID")
    for degree in [1,3,5]:
        for i, vul_id in enumerate(vul_ids):
            print(f"处理漏洞 {vul_id} ({i+1}/{len(vul_ids)})")
            
            if args.format in ['txt', 'both']:
                process_vulnerability(vul_id, degree, degree)
                
            if args.format in ['dot', 'both']:
                process_vulnerability_dot(vul_id, degree, degree)

if __name__ == "__main__":
    main() 
