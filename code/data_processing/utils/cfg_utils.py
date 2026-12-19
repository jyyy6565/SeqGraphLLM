import re
from typing import Dict, List, Tuple
import argparse

class CFG:
    def __init__(self, dot_file_path: str = '1-cfg.dot'):
        self.nodes = {}
        self.edges = []
        self.dot_file_path = dot_file_path
        self.id_mapping = {}
        self.current_id = 0
        
    def _clean_html(self, text: str) -> str:
        html_entities = {
            '&lt;': '<',
            '&gt;': '>',
            '&quot;': '"',
            '&amp;': '&',
            '&#39;': "'",
        }
        
        for entity, char in html_entities.items():
            text = text.replace(entity, char)
        text = text.replace('<operator>', '__OPERATOR__')
        text = re.sub(r'<BR\s*/?>', ' ', text, flags=re.IGNORECASE)
        text = re.sub(r'<[^>]+>', '', text)
        text = text.replace('__OPERATOR__', '<operator>')
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def parse_dot_file(self) -> Tuple[List[Dict], List[Dict]]:
        try:
            with open(self.dot_file_path, 'r', encoding='utf-8') as f:
                dot_content = f.read()
            return self.parse_dot(dot_content)
        except FileNotFoundError:
            raise FileNotFoundError(f"DOT file not found: {self.dot_file_path}")
        except Exception as e:
            raise Exception(f"Error parsing DOT file: {str(e)}")

    def parse_dot(self, dot_content: str) -> Tuple[List[Dict], List[Dict]]:
        dot_content = re.sub(r'//.*?\n|/\*.*?\*/', '', dot_content, flags=re.S)
        
        node_pattern = r'"([^"]+)"\s*\[label\s*=\s*<((?:[^<>]|<\S[^<>]*>)+)>'
        for match in re.finditer(node_pattern, dot_content):
            node_id = match.group(1)
            label = match.group(2)
            
            new_id = str(self.current_id)
            self.id_mapping[node_id] = new_id
            self.current_id += 1
            
            br_parts = re.split(r'<BR\s*/?>', label, flags=re.IGNORECASE, maxsplit=1)
            if len(br_parts) > 1:
                node_type = self._clean_html(br_parts[0]).strip()
                node_content = self._clean_html(br_parts[1]).strip()
            else:
                cleaned_label = self._clean_html(label)
                if ',' in cleaned_label:
                    content = cleaned_label.strip('()')
                    node_type, node_content = content.split(',', 1)
                    node_type = node_type.strip()
                    node_content = node_content.strip()
                else:
                    node_type = 'unknown'
                    node_content = cleaned_label.strip()
            
            self.nodes[new_id] = {
                'ID': new_id,
                'original_id': node_id,
                'label': node_content,
                'kind': node_type
            }
        
        edge_pattern = r'"([^"]+)"\s*->\s*"([^"]+)"'
        for match in re.finditer(edge_pattern, dot_content):
            src, dest = match.group(1), match.group(2)
            new_src = self.id_mapping.get(src)
            new_dest = self.id_mapping.get(dest)
            if new_src is not None and new_dest is not None:
                self.edges.append({
                    'between': [new_src, new_dest],
                    'edgeType': 'Next'
                })
            
        return list(self.nodes.values()), self.edges

    def _parse_attributes(self, attr_str: str) -> Dict:
        attrs = {}
        if not attr_str:
            return attrs
            
        pairs = re.findall(r'([a-zA-Z_]+)\s*=\s*(?:"([^"]*?)"|([^,\s\]]+))', attr_str)
        for key, quoted_val, unquoted_val in pairs:
            attrs[key] = quoted_val if quoted_val else unquoted_val
        return attrs

    def _get_next_id(self) -> int:
        next_id = self.current_id
        self.current_id += 1
        return next_id

    def get_isolated_nodes(self) -> List[Dict]:
        connected_nodes = set()
        for edge in self.edges:
            connected_nodes.add(edge['between'][0])
            connected_nodes.add(edge['between'][1])
        
        isolated_nodes = []
        for node_id, node in self.nodes.items():
            if node_id not in connected_nodes:
                isolated_nodes.append(node)
        
        return isolated_nodes

    def explain_cfg_in_natural_language(self) -> str:
        description = "\n"
        
        for edge in self.edges:
            src_id, dest_id = edge['between']
            src_node = next((n for n in self.nodes.values() if n['ID'] == src_id), None)
            dest_node = next((n for n in self.nodes.values() if n['ID'] == dest_id), None)
            
            if src_node and dest_node:
                edge_type = edge['edgeType']
                edge_desc = self._get_edge_description(edge_type, src_node, dest_node)
                description += f"- {edge_desc}\n"
        
        isolated_nodes = self.get_isolated_nodes()
        if isolated_nodes:
            description += "\nIsolated Nodes:\n"
            for node in isolated_nodes:
                node_desc = self._get_node_description(node)
                description += f"- [{node['ID']}] {node_desc}\n"
            
        return description

    def _get_node_description(self, node: Dict) -> str:
        kind = node.get('kind', '')
        label = node.get('label', '')
        
        if kind and kind.lower() in ['call', 'functioncall'] or (
            not kind.startswith('<operator>') and 
            not kind in ['METHOD', 'METHOD_RETURN', 'RETURN', 'FIELD_IDENTIFIER'] and
            '(' in label
        ):
            func_name = label.split('(')[0].strip()
            return f"Function Call {func_name}"
        
        kind_desc = {
            'METHOD': 'Method Definition',
            'METHOD_RETURN': 'Method Return',
            'RETURN': 'Return',
            'FIELD_IDENTIFIER': 'Field Access',
            'unknown': '',
            '<operator>.assignment': 'Assignment',
            '<operator>.alloc': 'Memory Allocation',
            '<operator>.unknown': 'Unknown Operator',
            '<operator>.addressOf': 'Address Of',
            '<operator>.indirectIndexAccess': 'Array Index Access',
            '<operator>.arithmeticShiftRight': 'Right Shift',
            '<operator>.shiftLeft': 'Left Shift',
            '<operator>.postIncrement': 'Post Increment',
            '<operator>.lessThan': 'Less Than Comparison',
            '<operator>.greaterThan': 'Greater Than Comparison',
            '<operator>.notEquals': 'Not Equals Comparison',
            '<operator>.equals': 'Equals Comparison',
            '<operator>.logicalNot': 'Logical Not',
            '<operator>.logicalAnd': 'Logical And',
            '<operator>.minus': 'Negation',
            '<operator>.subtraction': 'Subtraction',
            '<operator>.addition': 'Addition',
            '<operator>.multiplication': 'Multiplication',
            '<operator>.division': 'Division',
            '<operator>.and': 'Bitwise And',
            '<operator>.indirectFieldAccess': 'Indirect Field Access',
            '<operator>.pointerCall': 'Pointer Call',
            '<operator>.greaterEqualsThan': 'Greater Than Equals Comparison',
            '<operator>.lessEqualsThan': 'Less Than Equals Comparison',
            '<operator>.conditional': 'Conditional Operation',
            '<operator>.formatString': 'Format String',
            '<operator>.call': 'Function Call',
            '<operator>.fieldAccess': 'Field Access',
            '<operator>.modulo': 'Modulo',
            '<operator>.postDecrement': 'Post Decrement',
            '<operator>.preIncrement': 'Pre Increment',
            '<operator>.preDecrement': 'Pre Decrement',
            '<operator>.or': 'Bitwise Or',
            '<operator>.xor': 'Bitwise Xor',
            '<operator>.not': 'Bitwise Not',
            '<operator>.logicalOr': 'Logical Or',
            '<operator>.indirection': 'Pointer Dereference',
            '<operator>.sizeof': 'Size Of',
            '<operator>.new': 'Memory Allocation (new)',
            '<operator>.delete': 'Memory Deallocation (delete)',
            'IF': 'If Statement',
            'ELSE': 'Else Statement',
            'FOR': 'For Loop',
            'WHILE': 'While Loop',
            'DO': 'Do-While Loop',
            'SWITCH': 'Switch Statement',
            'CASE': 'Case Label',
            'DEFAULT': 'Default Label',
            'BREAK': 'Break Statement',
            'CONTINUE': 'Continue Statement',
            'TRY': 'Try Block',
            'CATCH': 'Catch Block',
            'FINALLY': 'Finally Block',
            'THROW': 'Throw Statement',
            'PARAM': 'Parameter',
            'BLOCK': 'Code Block',
            'LOCAL': 'Local Variable',
            'GLOBAL': 'Global Variable',
            'LITERAL': 'Literal Value',
            'FUNCTION': 'Function Definition'
        }
        
        if kind.startswith('<operator>.'):
            if kind in kind_desc:
                return f"{kind_desc[kind]}: {label}"
            return f"Operator ({kind}): {label}"
        
        desc = kind_desc.get(kind, kind)
        return label if desc == '' else f"{desc}: {label}"

    def _get_edge_description(self, edge_type: str, src_node: Dict, dest_node: Dict) -> str:
        edge_desc = {
            'Next': 'Sequential Execution',
            'True': 'Execution when condition is True',
            'False': 'Execution when condition is False',
            'Loop': 'Loop Return',
            'Call': 'Function Call',
            'Return': 'Continuation after Function Return'
        }
        
        src_desc = f"[{src_node['ID']}] {self._get_node_description(src_node)}"
        dest_desc = f"[{dest_node['ID']}] {self._get_node_description(dest_node)}"
        
        edge_type_desc = edge_desc.get(edge_type, edge_type)
        return f"{src_desc} → {edge_type_desc} → {dest_desc}"

def main():
    parser = argparse.ArgumentParser(description='解析DOT格式的控制流图(CFG)')
    parser.add_argument('dot_file', type=str, nargs='?',
                      default='5-cfg.dot',
                      help='DOT文件的路径')
    parser.add_argument('-o', '--output', type=str, help='输出文件路径（可选，默认输出到控制台）')
    
    args = parser.parse_args()
    
    dot_parser = CFG(args.dot_file)
    try:
        nodes, edges = dot_parser.parse_dot_file()
        cfg_desc = dot_parser.explain_cfg_in_natural_language()
        
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(cfg_desc)
            print(f"Save in: {args.output}")
        else:
            print(cfg_desc)
            
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()
