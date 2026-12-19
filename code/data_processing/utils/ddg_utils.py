import re
from typing import Dict, List, Tuple
import argparse

class DDG:
    def __init__(self, dot_file_path: str = '1-ddg.dot'):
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
                    'edgeType': 'Dependency'
                })
            
        return list(self.nodes.values()), self.edges

    def _get_node_description(self, node: Dict) -> str:
        kind = node.get('kind', '')
        label = node.get('label', '')
        
        basic_types = {
            'METHOD': 'Method',
            'METHOD_RETURN': 'Return Type',
            'PARAM': 'Parameter',
            'RETURN': 'Return Statement',
            'IDENTIFIER': 'Variable',
            'YYDEBUG': 'Debug Statement',
            'YYFILL': 'Fill Buffer',
            'YYMARKER': 'Marker Position',
            'YYCURSOR': 'Cursor Position',
            'add_error': 'Add Error',
            'timelib_get_unsigned_nr': 'Get Unsigned Number',
            'BLOCK': 'Code Block',
            'LOCAL': 'Local Variable',
            'GLOBAL': 'Global Variable',
            'FIELD_IDENTIFIER': 'Field',
            'LITERAL': 'Literal Value',
            'IF': 'If Condition',
            'FOR': 'For Loop Control',
            'WHILE': 'While Loop Condition',
            'DO': 'Do-While Loop',
            'SWITCH': 'Switch Case Value',
            'CASE': 'Case Label',
            'BREAK': 'Break Statement',
            'CONTINUE': 'Continue Statement',
            'TRY': 'Try Block',
            'CATCH': 'Exception Handler',
            'THROW': 'Exception Throw',
            'FUNCTION': 'Function Declaration',
            'CLASS': 'Class Declaration',
            'ARRAY': 'Array',
            'UNKNOWN': 'Unknown Element'
        }
        
        if kind in basic_types:
            return f"{basic_types[kind]}: {label}"
        
        if kind.startswith('<operator>.'):
            op_type = kind.replace('<operator>.', '')
            operator_desc = {
                'assignment': 'Assignment',
                'logicalAnd': 'Logical AND',
                'logicalOr': 'Logical OR',
                'equals': 'Equality Check',
                'notEquals': 'Not Equals',
                'or': 'Bitwise OR',
                'and': 'Bitwise AND',
                'addition': 'Addition',
                'subtraction': 'Subtraction',
                'multiplication': 'Multiplication',
                'division': 'Division',
                'modulo': 'Modulo',
                'fieldAccess': 'Field Access',
                'indirectFieldAccess': 'Indirect Field Access',
                'indirectIndexAccess': 'Array Index Access',
                'addressOf': 'Address Of',
                'pointerShift': 'Pointer Shift',
                'conditional': 'Conditional',
                'preIncrement': 'Pre-Increment',
                'postIncrement': 'Post-Increment',
                'preDecrement': 'Pre-Decrement',
                'postDecrement': 'Post-Decrement',
                'computedMemberAccess': 'Computed Member Access',
                'memberAccess': 'Member Access',
                'formatString': 'Format String',
                'call': 'Function Call',
                'minus': 'Negation',
                'plus': 'Positive',
                'not': 'Bitwise NOT',
                'logicalNot': 'Logical NOT',
                'xor': 'Bitwise XOR',
                'shiftLeft': 'Left Shift',
                'shiftRight': 'Right Shift',
                'arithmeticShiftRight': 'Arithmetic Right Shift',
                'greaterThan': 'Greater Than',
                'lessThan': 'Less Than',
                'greaterEqualsThan': 'Greater Than or Equal',
                'lessEqualsThan': 'Less Than or Equal',
                'instanceOf': 'Instance Check',
                'sizeof': 'Size Of',
                'cast': 'Type Cast',
                'new': 'Object Creation',
                'delete': 'Object Deletion',
                'pointerCall': 'Function Pointer Call',
                'arrayInitializer': 'Array Initialization'
            }
            op_desc = operator_desc.get(op_type, op_type.capitalize())
            return f"{op_desc}: {label}"
        
        return label

    def _get_edge_description(self, edge_type: str, src_node: Dict, dest_node: Dict) -> str:
        edge_desc = {
            'Dependency': 'Data Dependency',
            'p1': 'First Parameter Dependency',
            'p2': 'Second Parameter Dependency',
            'p3': 'Third Parameter Dependency',
            'p4': 'Fourth Parameter Dependency',
            'val': 'Value Dependency',
            'cond': 'Condition Dependency',
            'control': 'Control Dependency',
            'ref': 'Reference Dependency',
            'def': 'Definition Dependency',
            'use': 'Usage Dependency',
            'call': 'Call Dependency',
            'return': 'Return Value Dependency',
            'alias': 'Alias Dependency'
        }
        
        src_desc = f"[{src_node['ID']}] {self._get_node_description(src_node)}"
        dest_desc = f"[{dest_node['ID']}] {self._get_node_description(dest_node)}"
        
        edge_label = ""
        for edge in self.edges:
            if edge['between'][0] == src_node['ID'] and edge['between'][1] == dest_node['ID']:
                if 'label' in edge:
                    edge_label = edge['label']
                    break
        
        if edge_label and edge_label in edge_desc:
            edge_type_desc = edge_desc.get(edge_label, edge_label)
        else:
            edge_type_desc = edge_desc.get(edge_type, edge_type)
            
        return f"{src_desc} → {edge_type_desc} → {dest_desc}"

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

    def explain_ddg_in_natural_language(self) -> str:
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

def main():
    parser = argparse.ArgumentParser(description='解析DOT格式的数据依赖图(DDG)')
    parser.add_argument('dot_file', type=str, nargs='?',
                      default='test.dot',
                      help='DOT文件的路径')
    parser.add_argument('-o', '--output', type=str, help='输出文件路径（可选，默认输出到控制台）')
    
    args = parser.parse_args()
    
    dot_parser = DDG(args.dot_file)
    try:
        nodes, edges = dot_parser.parse_dot_file()
        ddg_desc = dot_parser.explain_ddg_in_natural_language()
        
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(ddg_desc)
            print(f"Save in: {args.output}")
        else:
            print(ddg_desc)
            
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()
