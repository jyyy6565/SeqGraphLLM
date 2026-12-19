import re
import copy
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple, Optional

class CPGParser:
    
    def __init__(self, dot_file_path: str = ''):
        self.nodes = {}
        self.edges = []
        self.dot_file_path = dot_file_path
        self.id_mapping = {}
        self.current_id = 0
    
    @staticmethod
    def get_cpg_edge_types() -> Dict[str, str]:
        return {
            'ALIAS_OF': 'Alias Relationship',
            'ARGUMENT': 'Function Argument',
            'AST': 'Abstract Syntax Tree',
            'BINDS': 'Variable Binding',
            'CALL': 'Function Call',
            'CDG': 'Control Dependency',
            'CFG': 'Control Flow',
            'CONDITION': 'Conditional Branch',
            'CONTAINS': 'Contains Relationship',
            'DOMINATE': 'Dominance Relationship',
            'EVAL_TYPE': 'Type Evaluation',
            'PARAMETER_LINK': 'Parameter Link',
            'POST_DOMINATE': 'Post Dominance',
            'REACHING_DEF': 'Reaching Definition',
            'RECEIVER': 'Method Receiver',
            'REF': 'Reference',
            'SOURCE_FILE': 'Source File Link'
        }
    
    @staticmethod
    def get_graph_edge_mapping() -> Dict[str, List[str]]:
        return {
            "ast": ["AST"],
            "cfg": ["CFG"],
            "dfg": ["REACHING_DEF"]
        }
    
    @staticmethod
    def get_cpg_node_types() -> Dict[str, str]:
        return {
            'BINDING': 'Binding',
            'BLOCK': 'Code Block',
            'CALL': 'Function Call',
            'CONTROL_STRUCTURE': 'Control Structure',
            'FIELD_IDENTIFIER': 'Field Identifier',
            'FILE': 'Source File',
            'IDENTIFIER': 'Identifier',
            'JUMP_TARGET': 'Jump Target',
            'LITERAL': 'Literal Value',
            'LOCAL': 'Local Variable',
            'META_DATA': 'Metadata',
            'METHOD': 'Method',
            'METHOD_REF': 'Method Reference',
            'METHOD_PARAMETER_IN': 'Input Parameter',
            'METHOD_PARAMETER_OUT': 'Output Parameter',
            'METHOD_RETURN': 'Method Return',
            'MODIFIER': 'Modifier',
            'NAMESPACE': 'Namespace',
            'NAMESPACE_BLOCK': 'Namespace Block',
            'RETURN': 'Return Statement',
            'TYPE': 'Type',
            'TYPE_DECL': 'Type Declaration'
        }
        
    def _clean_html(self, text: str) -> str:
        html_entities = {
            '&lt;': '<', '&gt;': '>', '&quot;': '"', '&amp;': '&', '&#39;': "'"
        }
        for entity, char in html_entities.items():
            text = text.replace(entity, char)
        text = re.sub(r'<BR\s*/?>', ' ', text, flags=re.IGNORECASE)
        text = re.sub(r'<[^>]+>', '', text)
        return re.sub(r'\s+', ' ', text).strip()

    def parse_dot_file(self) -> Tuple[List[Dict], List[Dict]]:
        try:
            with open(self.dot_file_path, 'r', encoding='utf-8') as f:
                dot_content = f.read()
            return self.parse_dot(dot_content)
        except FileNotFoundError:
            raise FileNotFoundError(f"DOT file not found: {self.dot_file_path}")
        except Exception as e:
            raise Exception(f"Error parsing DOT file: {str(e)}")

    @staticmethod
    def _strip_dot_comments(dot_content: str) -> str:
        out = []
        i, n = 0, len(dot_content)
        quoted = False
        while i < n:
            ch = dot_content[i]
            if quoted:
                out.append(ch)
                if ch == '\\' and i + 1 < n:
                    out.append(dot_content[i + 1])
                    i += 2
                    continue
                if ch == '"':
                    quoted = False
                i += 1
                continue
            if ch == '"':
                quoted = True
                out.append(ch)
                i += 1
                continue
            if dot_content.startswith('//', i):
                j = dot_content.find('\n', i)
                i = n if j < 0 else j
                continue
            if dot_content.startswith('/*', i):
                j = dot_content.find('*/', i + 2)
                i = n if j < 0 else j + 2
                continue
            out.append(ch)
            i += 1
        return ''.join(out)

    def parse_dot(self, dot_content: str) -> Tuple[List[Dict], List[Dict]]:
        dot_content = self._strip_dot_comments(dot_content)
        
        if 'label=' in dot_content and ';' in dot_content:
            return self._parse_cpg_format(dot_content)
        else:
            return self._parse_traditional_format(dot_content)

    def _graphml_keymap(self, root: ET.Element) -> Dict[str, str]:
        ns_uri = None
        if '}' in root.tag:
            ns_uri = root.tag.split('}')[0].strip('{')
        def _tag(t: str) -> str:
            return f"{{{ns_uri}}}{t}" if ns_uri else t
        keymap: Dict[str, str] = {}
        for k in root.findall(_tag('key')) if ns_uri else root.findall('key'):
            kid = k.get('id')
            aname = k.get('attr.name')
            if kid and aname:
                keymap[kid] = aname
        return keymap

    def parse_graphml(self, xml_content: str) -> Tuple[List[Dict], List[Dict]]:
        self.nodes = {}
        self.edges = []
        self.id_mapping = {}
        self.current_id = 0

        try:
            root = ET.fromstring(xml_content)
        except ET.ParseError as e:
            raise Exception(f"GraphML 解析失败: {e}")

        ns_uri = None
        if '}' in root.tag:
            ns_uri = root.tag.split('}')[0].strip('{')
        def _tag(t: str) -> str:
            return f"{{{ns_uri}}}{t}" if ns_uri else t

        keymap = self._graphml_keymap(root)
        graphs = list(root.findall(_tag('graph'))) if ns_uri else list(root.findall('graph'))
        if not graphs:
            graphs = list(root.iterfind('.//'+_tag('graph'))) if ns_uri else list(root.iterfind('.//graph'))
        if not graphs:
            return [], []
        g0 = graphs[0]

        for n in list(g0):
            if n.tag != _tag('node'):
                continue
            orig_id = n.get('id') or ''
            new_id = str(self.current_id)
            self.id_mapping[orig_id] = new_id
            self.current_id += 1

            attrs = {}
            for d in list(n):
                if d.tag == _tag('data'):
                    k = d.get('key') or ''
                    v = (d.text or '').strip()
                    name = keymap.get(k, k)
                    attrs[name] = v

            node_type = attrs.get('labelV', 'UNKNOWN')
            node_content = attrs.get('CODE', attrs.get('NAME', node_type))

            self.nodes[new_id] = {
                'ID': new_id,
                'original_id': orig_id,
                'label': node_content,
                'kind': node_type,
                'attributes': attrs,
            }

        for e in list(g0):
            if e.tag != _tag('edge'):
                continue
            s = e.get('source')
            t = e.get('target')
            etype = 'UNKNOWN'
            eattrs = {}
            for d in list(e):
                if d.tag == _tag('data'):
                    k = d.get('key') or ''
                    v = (d.text or '').strip()
                    name = keymap.get(k, k)
                    eattrs[name] = v
                    if name == 'labelE':
                        etype = v or etype
            ns = self.id_mapping.get(s)
            nt = self.id_mapping.get(t)
            if ns is not None and nt is not None:
                self.edges.append({
                    'between': [ns, nt],
                    'edgeType': etype,
                    'attributes': eattrs,
                })

        return list(self.nodes.values()), self.edges

    def parse_graphml_file(self, file_path: str) -> Tuple[List[Dict], List[Dict]]:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                xml = f.read()
            return self.parse_graphml(xml)
        except FileNotFoundError:
            raise FileNotFoundError(f"GraphML file not found: {file_path}")
        except Exception as e:
            raise Exception(f"Error parsing GraphML file: {str(e)}")
    
    @staticmethod
    def _split_dot_statements(dot_content: str):
        body_start = dot_content.find('{')
        body_end = dot_content.rfind('}')
        if body_start < 0:
            return
        body = dot_content[body_start + 1: body_end if body_end > body_start else None]
        current = []
        quoted = False
        escaped = False
        for ch in body:
            if ch == '"' and not escaped:
                quoted = not quoted
            if ch == ';' and not quoted:
                stmt = ''.join(current).strip()
                if stmt:
                    yield stmt
                current = []
                escaped = False
                continue
            current.append(ch)
            escaped = (ch == '\\' and not escaped)

    def _parse_cpg_format(self, dot_content: str) -> Tuple[List[Dict], List[Dict]]:
        node_re = re.compile(r'^"([^"]+)"\s*\[(.*)\]\s*$', re.DOTALL)
        edge_re = re.compile(r'^"([^"]+)"\s*->\s*"([^"]+)"\s*(?:\[(.*)\])?\s*$', re.DOTALL)

        pending_edges = []
        for stmt in self._split_dot_statements(dot_content):
            edge_match = edge_re.match(stmt)
            if edge_match:
                pending_edges.append(edge_match)
                continue
            node_match = node_re.match(stmt)
            if not node_match:
                continue
            node_id = node_match.group(1)
            attrs = self._parse_attributes(node_match.group(2))

            new_id = str(self.current_id)
            self.id_mapping[node_id] = new_id
            self.current_id += 1

            node_type = attrs.get('label', 'UNKNOWN')
            node_content = attrs.get('CODE', attrs.get('NAME', node_type))

            self.nodes[new_id] = {
                'ID': new_id,
                'original_id': node_id,
                'label': node_content,
                'kind': node_type,
                'attributes': attrs
            }

        for match in pending_edges:
            src, dest = match.group(1), match.group(2)
            edge_attrs = self._parse_attributes(match.group(3) or '')
            edge_label = edge_attrs.get('label', 'UNKNOWN')

            new_src = self.id_mapping.get(src)
            new_dest = self.id_mapping.get(dest)
            if new_src is not None and new_dest is not None:
                self.edges.append({
                    'between': [new_src, new_dest],
                    'edgeType': edge_label,
                    'attributes': edge_attrs
                })

        return list(self.nodes.values()), self.edges
    
    def _parse_traditional_format(self, dot_content: str) -> Tuple[List[Dict], List[Dict]]:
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
                    'edgeType': 'UNKNOWN'
                })
            
        return list(self.nodes.values()), self.edges
    
    _DOT_ESCAPES = {'n': '\n', 'r': '\r', 't': '\t', '"': '"', '\\': '\\'}

    @classmethod
    def _dot_unescape(cls, value: str) -> str:
        return re.sub(r'\\(.)', lambda m: cls._DOT_ESCAPES.get(m.group(1), m.group(0)), value,
                      flags=re.DOTALL)

    def _parse_attributes(self, attr_str: str) -> Dict:
        attrs = {}
        if not attr_str:
            return attrs
        
        pattern = r'(\w+)\s*=\s*(?:"((?:\\.|[^"\\])*)"|([^\s\]]+))'
        for match in re.finditer(pattern, attr_str):
            key = match.group(1)
            quoted_value = match.group(2)
            unquoted_value = match.group(3)
            value = quoted_value if quoted_value is not None else unquoted_value
            if quoted_value is not None:
                value = self._dot_unescape(value)
            attrs[key] = value
            
        return attrs

    def _format_line_info(self, attrs: Dict) -> str:
        line = attrs.get('LINE_NUMBER') or attrs.get('lineNumber')
        line_end = attrs.get('LINE_NUMBER_END') or attrs.get('lineNumberEnd')
        try:
            if line and line_end and str(line) != str(line_end):
                return f"spans lines {line}–{line_end}"
            if line:
                return f"at line {line}"
            return "no line info"
        except Exception:
            return f"at line {line}" if line else "no line info"

    def _friendly_node_type(self, raw_kind: str) -> str:
        kinds = self.get_cpg_node_types()
        return kinds.get(raw_kind, raw_kind if raw_kind else 'Unknown')

    def _node_phrase(self, node: Dict) -> str:
        kind = (node.get('kind') or '').upper()
        attrs = node.get('attributes', {}) or {}
        code = (attrs.get('CODE') or node.get('label') or '').strip()
        name = (attrs.get('NAME') or '').strip()

        def quoted(text: str) -> str:
            return f"'{text}'" if text else "''"

        if kind == 'CALL':
            mfn = (attrs.get('METHOD_FULL_NAME') or '').lower()
            is_assign = ('assignment' in mfn) or (
                '=' in code and not any(op in code for op in ['==', '>=', '<=', '!='])
            )
            if is_assign:
                return f"assignment {quoted(code)}"
            return f"call {quoted(code if code else name)}"

        if kind in {'IDENTIFIER', 'LOCAL', 'FIELD_IDENTIFIER'}:
            value = code or name
            return f"name {quoted(value)}"

        if kind == 'METHOD':
            if code.lower().startswith('def '):
                funcname = name
                if not funcname:
                    m = re.search(r'^def\s+([A-Za-z_][\w]*)', code)
                    funcname = m.group(1) if m else ''
                if funcname:
                    return f"assignment {quoted(f'{funcname} = {code}') }"
                return f"definition {quoted(code)}"
            return f"definition {quoted(code or name or 'function')}"

        if kind == 'METHOD_REF':
            refname = name
            if not refname and code:
                m = re.search(r'^def\s+([A-Za-z_][\w]*)', code)
                refname = m.group(1) if m else ''
            if refname:
                return f"function reference {quoted(refname)}"
            return f"function reference {quoted(code or name)}"

        if kind == 'METHOD_RETURN':
            t = attrs.get('TYPE_FULL_NAME')
            if t and t != 'ANY':
                return f"function return value {quoted(t)}"
            return "function return value"

        if kind == 'RETURN':
            return f"return {quoted(code)}"

        if kind == 'LITERAL':
            return f"literal {quoted(code)}"

        if kind == 'CONTROL_STRUCTURE':
            return f"control {quoted(code)}"

        friendly = self._friendly_node_type(kind).lower()
        payload = code or name
        if payload:
            return f"{friendly} {quoted(payload)}"
        return friendly

    def _node_order(self) -> List[str]:
        return [n['ID'] for n in self.nodes.values()]

    def explain_in_natural_language(self) -> str:
        ordered_ids = self._node_order()
        id_to_idx = {nid: i + 1 for i, nid in enumerate(ordered_ids)}

        lines: List[str] = []

        lines.append("Nodes:")
        for nid in ordered_ids:
            node = self.nodes[nid]
            info = self._format_line_info(node.get('attributes', {}))
            phrase = self._node_phrase(node)
            lines.append(f"- Node{id_to_idx[nid]}: {info} — {phrase}.")

        lines.append("")
        lines.append("Edges:")

        if not self.edges:
            lines.append("(none)")
            return "\n".join(lines) + "\n"

        type_to_phrase = {
            'CFG': 'Control flows',
            'REACHING_DEF': 'Data flows',
            'AST': 'Syntax links'
        }

        for edge in self.edges:
            src_id, dest_id = edge['between']
            src_node = self.nodes.get(src_id)
            dest_node = self.nodes.get(dest_id)
            if not src_node or not dest_node:
                src_node = next((n for n in self.nodes.values() if n['ID'] == src_id), None)
                dest_node = next((n for n in self.nodes.values() if n['ID'] == dest_id), None)
            if not src_node or not dest_node:
                continue

            edge_type = edge.get('edgeType', '')
            phrase = type_to_phrase.get(edge_type, 'Relates')

            src_type = self._friendly_node_type(src_node.get('kind', ''))
            dst_type = self._friendly_node_type(dest_node.get('kind', ''))

            s_idx = id_to_idx.get(src_node['ID'], '?')
            d_idx = id_to_idx.get(dest_node['ID'], '?')

            if phrase in ('Control flows', 'Data flows', 'Syntax links'):
                lines.append(f"- {phrase} from Node{s_idx} ({src_type}) to Node{d_idx} ({dst_type}).")
            else:
                lines.append(f"- {phrase} between Node{s_idx} ({src_type}) and Node{d_idx} ({dst_type}).")

        return "\n".join(lines) + "\n"

    def to_add_edge_script(self,
                           edge_whitelist: Optional[List[str]] = None,
                           friendly_edge: bool = True,
                           include_line_info: bool = True) -> str:
        ordered_ids = self._node_order()
        id_to_idx = {nid: i + 1 for i, nid in enumerate(ordered_ids)}

        edge_desc_map = self.get_cpg_edge_types()

        node_lines: List[str] = []
        node_lines.append("# Nodes")
        for nid in ordered_ids:
            node = self.nodes[nid]
            phrase = self._node_phrase(node)
            kind = node.get('kind', 'UNKNOWN')
            comment_parts = [kind, f"id={nid}"]
            if include_line_info:
                comment_parts.append(self._format_line_info(node.get('attributes', {})))
            comment = ' / '.join(comment_parts)
            node_lines.append(f"Node{id_to_idx[nid]} = \"{phrase}\"  # {comment}")

        edge_lines: List[str] = []
        edge_lines.append("# Edges")
        def _edge_label(et: str) -> str:
            if not friendly_edge:
                return et
            human = edge_desc_map.get(et, et)
            return human.lower()

        for e in self.edges:
            etype = e.get('edgeType', '')
            if edge_whitelist and etype not in edge_whitelist:
                continue
            s, t = e.get('between', [None, None])
            if s not in id_to_idx or t not in id_to_idx:
                continue
            edge_lines.append(
                f"add_edge(Node{id_to_idx[s]}, \"{_edge_label(etype)}\", Node{id_to_idx[t]})"
            )

        if len(edge_lines) == 1:
            edge_lines.append("# (no edges)")

        header = [
            "# Variables represent nodes; add_edge(src, relation, dst)",
            "",
        ]

        return "\n".join(header + node_lines + ["",] + edge_lines) + "\n"

def extract_subgraphs_from_cpg(cpg_content: str, requested_types: List[str]) -> Dict[str, str]:
    edge_mapping = CPGParser.get_graph_edge_mapping()
    result_graphs = {}
    
    for graph_type in requested_types:
        if graph_type not in edge_mapping:
            continue
            
        keep_edge_types = edge_mapping[graph_type]
        
        edge_pattern = r'"(\d+)"\s*->\s*"(\d+)"\s*\[([^\]]*label\s*=\s*"([^"]*)"[^\]]*)\]\s*;'
        edges_to_keep = []
        involved_nodes = set()
        
        for match in re.finditer(edge_pattern, cpg_content):
            src_id = match.group(1)
            dest_id = match.group(2)
            edge_label = match.group(4)
            
            if edge_label in keep_edge_types:
                edges_to_keep.append(match.group(0))
                involved_nodes.add(src_id)
                involved_nodes.add(dest_id)
        
        node_pattern = r'^\s*"(\d+)"\s*\[([^\]]+)\]\s*;$'
        nodes_to_keep = []
        
        for match in re.finditer(node_pattern, cpg_content, re.MULTILINE):
            node_id = match.group(1)
            if node_id in involved_nodes:
                nodes_to_keep.append(match.group(0))
        
        lines = [f"digraph {graph_type} {{"]
        lines.extend(nodes_to_keep)
        lines.extend(edges_to_keep)
        lines.append("}")
        
        result_graphs[graph_type] = '\n'.join(lines)
    
    return result_graphs

def extract_subgraphs_from_graphml(cpg_xml: str, requested_types: List[str]) -> Dict[str, str]:
    edge_mapping = CPGParser.get_graph_edge_mapping()

    try:
        root = ET.fromstring(cpg_xml)
    except ET.ParseError:
        return {}

    ns_uri = None
    if '}' in root.tag:
        ns_uri = root.tag.split('}')[0].strip('{')

    def _tag(t: str) -> str:
        return f"{{{ns_uri}}}{t}" if ns_uri else t

    keys = list(root.findall('key')) if not ns_uri else list(root.findall(_tag('key')))
    graphs = list(root.findall('graph')) if not ns_uri else list(root.findall(_tag('graph')))
    if not graphs:
        graphs = list(root.iterfind('.//graph')) if not ns_uri else list(root.iterfind('.//'+_tag('graph')))
    if not graphs:
        return {}
    base_graph = graphs[0]

    node_by_id: Dict[str, ET.Element] = {}
    for n in list(base_graph):
        if n.tag == _tag('node'):
            nid = n.get('id')
            if nid:
                node_by_id[nid] = n

    edges: List[Tuple[ET.Element, Optional[str]]] = []
    for e in list(base_graph):
        if e.tag == _tag('edge'):
            label_e: Optional[str] = None
            for d in list(e):
                if d.tag == _tag('data') and d.get('key') in ('labelE', 'edge_label', 'label'):
                    label_e = (d.text or '').strip()
                    break
            edges.append((e, label_e))

    results: Dict[str, str] = {}
    for graph_type in requested_types:
        keep_edge_types = edge_mapping.get(graph_type, [])
        kept_edges: List[ET.Element] = []
        kept_nodes: set = set()
        for e, lab in edges:
            if lab in keep_edge_types:
                kept_edges.append(e)
                s = e.get('source')
                t = e.get('target')
                if s:
                    kept_nodes.add(s)
                if t:
                    kept_nodes.add(t)

        new_root = ET.Element(_tag('graphml'))
        for k in keys:
            new_root.append(copy.deepcopy(k))
        new_g = ET.SubElement(new_root, _tag('graph'), attrib={
            'id': f'G_{graph_type}',
            'edgedefault': base_graph.get('edgedefault', 'directed'),
        })
        for nid in kept_nodes:
            n = node_by_id.get(nid)
            if n is not None:
                new_g.append(copy.deepcopy(n))
        for e in kept_edges:
            new_g.append(copy.deepcopy(e))

        try:
            ET.indent(new_root)
        except Exception:
            pass
        results[graph_type] = ET.tostring(new_root, encoding='utf-8').decode('utf-8')

    return results

def extract_subgraphs(cpg_content: str, requested_types: List[str], fmt: str = 'dot') -> Dict[str, str]:
    fmt_l = (fmt or 'dot').lower()
    if fmt_l == 'graphml':
        return extract_subgraphs_from_graphml(cpg_content, requested_types)
    return extract_subgraphs_from_cpg(cpg_content, requested_types)

def create_parser(parser_type: str, dot_file_path: str = '') -> CPGParser:
    return CPGParser(dot_file_path)
