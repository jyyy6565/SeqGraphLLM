import re
from typing import Dict, List, Tuple
import argparse

class CDG:
    def __init__(self, dot_file_path: str = '1-cdg.dot'):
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
            
        text = re.sub(r'<SUB>.*?</SUB>', '', text)
        text = text.rstrip('<SUB')
        if text.endswith(')'):
            text = text[:-1]
        
        return text.strip()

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
        
        node_pattern = r'"([^"]+)"\s*\[label\s*=\s*<([^>]+)>'
        for match in re.finditer(node_pattern, dot_content):
            node_id = match.group(1)
            label = match.group(2)
            
            new_id = str(self.current_id)
            self.id_mapping[node_id] = new_id
            self.current_id += 1
            
            if ',' in label:
                content = label.strip('()')
                node_type, node_content = content.split(',', 1)
                
                node_type = self._clean_html(node_type)
                node_content = self._clean_html(node_content)
            else:
                node_type = 'unknown'
                node_content = self._clean_html(label)
            
            self.nodes[new_id] = {
                'ID': new_id,
                'original_id': node_id,
                'label': node_content.strip(),
                'kind': node_type.strip()
            }
        
        edge_pattern = r'"([^"]+)"\s*->\s*"([^"]+)"'
        for match in re.finditer(edge_pattern, dot_content):
            src, dest = match.group(1), match.group(2)
            new_src = self.id_mapping.get(src)
            new_dest = self.id_mapping.get(dest)
            if new_src is not None and new_dest is not None:
                self.edges.append({
                    'between': [new_src, new_dest],
                    'edgeType': 'DependsOn'
                })
            
        return list(self.nodes.values()), self.edges

    def explain_cdg_in_natural_language(self) -> str:
        description = "\n"
        

        for edge in self.edges:
            src_id, dest_id = edge['between']
            src_node = next((n for n in self.nodes.values() if n['ID'] == src_id), None)
            dest_node = next((n for n in self.nodes.values() if n['ID'] == dest_id), None)
            
            if src_node and dest_node:
                edge_type = edge['edgeType']
                edge_desc = self._get_edge_description(edge_type, src_node, dest_node)
                description += f"- {edge_desc}\n"
            
        return description

    def _get_node_description(self, node: Dict) -> str:
        kind = node.get('kind', '')
        label = node.get('label', '')
        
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
            '<operator>.conditional': 'Conditional Operation'
        }
        
        if kind.startswith('<operator>.'):
            if kind in kind_desc:
                return f"{kind_desc[kind]}: {label}"
            return f"Operator ({kind}): {label}"
        
        desc = kind_desc.get(kind, kind)
        return label if desc == '' else f"{desc}: {label}"

    def _get_edge_description(self, edge_type: str, src_node: Dict, dest_node: Dict) -> str:
        edge_desc = {
            'DependsOn': 'Dependency Relationship',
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

    def _get_next_id(self) -> int:
        next_id = self.current_id
        self.current_id += 1
        return next_id

def main():
    parser = argparse.ArgumentParser(description='Parse DOT format Program Dependence Graph (CDG)')
    parser.add_argument('dot_file', type=str, nargs='?',
                      default='testdata/177738/177738-dot-out/after/cdg/cdg.dot',
                      help='Path to the DOT file')
    parser.add_argument('-o', '--output', type=str, default='cdg_output.txt', help='Output file path (optional, defaults to console output)')
    
    args = parser.parse_args()
    
    dot_parser = CDG(args.dot_file)
    try:
        nodes, edges = dot_parser.parse_dot_file()
        cdg_desc = dot_parser.explain_cdg_in_natural_language()
        
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(cdg_desc)
            print(f"Saved to: {args.output}")
        else:
            print(cdg_desc)
            
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()
