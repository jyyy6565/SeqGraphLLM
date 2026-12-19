import re
from typing import Dict, List, Tuple
import argparse

class AST:
    def __init__(self, dot_file_path: str = '1-ast.dot'):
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
                    'edgeType': 'ParentChild'
                })
            
        return list(self.nodes.values()), self.edges

    def _get_node_description(self, node: Dict) -> str:
        kind = node.get('kind', '')
        label = node.get('label', '')
        
        if kind.startswith('<operator>'):
            op_type = kind.replace('<operator>.', '')
            op_desc_map = {
                'assignment': 'Assignment',
                'addition': 'Addition',
                'subtraction': 'Subtraction',
                'multiplication': 'Multiplication',
                'division': 'Division',
                'modulo': 'Modulo',
                'equals': 'Equality Check',
                'notEquals': 'Inequality Check',
                'lessThan': 'Less Than',
                'greaterThan': 'Greater Than',
                'lessEqualsThan': 'Less Than or Equal',
                'greaterEqualsThan': 'Greater Than or Equal',
                'and': 'Bitwise AND',
                'or': 'Bitwise OR',
                'xor': 'Bitwise XOR',
                'not': 'Bitwise NOT',
                'logicalAnd': 'Logical AND',
                'logicalOr': 'Logical OR',
                'logicalNot': 'Logical NOT',
                'shiftLeft': 'Left Shift',
                'shiftRight': 'Right Shift',
                'arithmeticShiftRight': 'Arithmetic Right Shift',
                'postIncrement': 'Post-Increment',
                'preIncrement': 'Pre-Increment',
                'postDecrement': 'Post-Decrement',
                'preDecrement': 'Pre-Decrement',
                'addressOf': 'Address Of',
                'indirection': 'Pointer Dereference',
                'fieldAccess': 'Field Access',
                'indirectFieldAccess': 'Indirect Field Access',
                'arrayInitializer': 'Array Initialization',
                'indirectIndexAccess': 'Array Index Access',
                'conditional': 'Conditional (Ternary)',
                'formatString': 'Format String',
                'call': 'Function Call',
                'pointerCall': 'Function Pointer Call',
                'minus': 'Negation',
                'plus': 'Positive',
                'sizeof': 'Size Of',
                'cast': 'Type Cast',
                'new': 'Object Creation',
                'delete': 'Object Deletion'
            }
            op_desc = op_desc_map.get(op_type, op_type.capitalize())
            return f"Operator ({op_desc}) - {label}"
            
        kind_desc = {
            'METHOD': 'Method Declaration',
            'PARAM': 'Parameter Declaration',
            'BLOCK': 'Code Block',
            'LOCAL': 'Local Variable',
            'IDENTIFIER': 'Identifier',
            'LITERAL': 'Literal',
            'MODIFIER': 'Modifier',
            'METHOD_RETURN': 'Method Return Type',
            '<operator>.assignment': 'Assignment Operation', 
            '<operator>.arrayInitializer': 'Array Initialization',
            '<operator>.indirectFieldAccess': 'Indirect Field Access',
            'FIELD_IDENTIFIER': 'Field Identifier',
            'FUNCTION': 'Function Declaration',
            'VARIABLE': 'Variable Declaration',
            'OPERATOR': 'Operator',
            'ASSIGNMENT': 'Assignment Statement',
            'CALL': 'Function Call',
            'RETURN': 'Return Statement',
            'LOOP': 'Loop Statement',
            'IF': 'If Statement',
            'UNKNOWN': 'Unknown Type',
            'ELSE': 'Else Block',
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
            'THROW': 'Throw Statement',
            'FINALLY': 'Finally Block',
            'CLASS': 'Class Declaration',
            'INTERFACE': 'Interface Declaration',
            'PACKAGE': 'Package Declaration',
            'IMPORT': 'Import Statement',
            'ANNOTATION': 'Annotation',
            'ENUM': 'Enumeration',
            'ARRAY_TYPE': 'Array Type',
            'TYPE_PARAMETER': 'Type Parameter',
            'TYPE_ARGUMENT': 'Type Argument',
            'FORMAL_PARAMETER': 'Formal Parameter',
            'MEMBER_SELECT': 'Member Selection',
            'METHOD_INVOCATION': 'Method Invocation',
            'NEW_CLASS': 'Constructor Invocation',
            'NEW_ARRAY': 'Array Creation',
            'LAMBDA': 'Lambda Expression',
            'PARENTHESIZED': 'Parenthesized Expression',
            'TYPE_CAST': 'Type Cast',
            'INSTANCE_OF': 'Instance Check',
            'BINARY': 'Binary Operation',
            'UNARY': 'Unary Operation',
            'CONDITIONAL': 'Conditional Expression',
            'COMPOUND_ASSIGNMENT': 'Compound Assignment',
            'EXPRESSION_STATEMENT': 'Expression Statement',
            'EMPTY_STATEMENT': 'Empty Statement',
            'LABELED_STATEMENT': 'Labeled Statement',
            'ASSERT': 'Assertion',
            'SYNCHRONIZED': 'Synchronized Block',
            'ARRAY_ACCESS': 'Array Access',
            'ARRAY_ELEMENT': 'Array Element',
            'GLOBAL': 'Global Variable',
            'CONSTANT': 'Constant Definition'
        }
        
        return f"{kind_desc.get(kind, kind)} - {label}"

    def _get_edge_description(self, edge_type: str, src_node: Dict, dest_node: Dict) -> str:
        edge_desc = {
            'ParentChild': 'Parent-Child Relationship',
            'NEXT': 'Next Sibling',
            'PREV': 'Previous Sibling',
            'CHILD': 'Direct Child',
            'PARENT': 'Direct Parent',
            'AST': 'Abstract Syntax Tree Edge',
            'CONTAINS': 'Contains Relationship',
            'DECLARES': 'Declaration Relationship',
            'IMPLEMENTS': 'Implementation Relationship',
            'EXTENDS': 'Inheritance Relationship',
            'REFERENCE': 'Reference Relationship'
        }
        
        src_desc = f"[{src_node['ID']}] {self._get_node_description(src_node)}"
        dest_desc = f"[{dest_node['ID']}] {self._get_node_description(dest_node)}"
        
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

    def explain_ast_in_natural_language(self) -> str:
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
    parser = argparse.ArgumentParser(description='解析DOT格式的抽象语法树(AST)')
    parser.add_argument('dot_file', type=str, nargs='?',
                      default='ast.dot',
                      help='DOT文件的路径')
    parser.add_argument('-o', '--output', type=str, help='输出文件路径（可选，默认输出到控制台）')
    
    args = parser.parse_args()
    
    dot_parser = AST(args.dot_file)
    try:
        nodes, edges = dot_parser.parse_dot_file()
        ast_desc = dot_parser.explain_ast_in_natural_language()
        
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(ast_desc)
            print(f"Save in: {args.output}")
        else:
            print(ast_desc)
            
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()
