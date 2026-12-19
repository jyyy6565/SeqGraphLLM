from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import hashlib
import json
from pathlib import Path
import tokenize

from cpg_parser import extract_subgraphs
from regenerate_manytypes4py import generate_dot_graphs
from rederive_manytypes4py_v2 import derive_entry

class Mask(ast.NodeTransformer):
    def visit_AnnAssign(self, node):
        if node.value is None:
            return ast.copy_location(ast.Pass(), node)
        assignment = ast.Assign(targets=[node.target], value=self.visit(node.value))
        return ast.copy_location(assignment, node)

    def visit_arg(self, node):
        node.annotation = None
        node.type_comment = None
        return node

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return ast.copy_location(ast.Pass(), node)
        return self.generic_visit(node)

    def generic_visit(self, node):
        if hasattr(node, "type_comment"):
            node.type_comment = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.returns = None
        return super().generic_visit(node)

def mask_source(source: str) -> str:
    tree = Mask().visit(ast.parse(source))
    tree.type_ignores = []
    masked = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    check = ast.parse(masked, type_comments=True)
    if any(
        isinstance(node, ast.AnnAssign)
        or getattr(node, "annotation", None)
        or getattr(node, "returns", None)
        or getattr(node, "type_comment", None)
        for node in ast.walk(check)
    ):
        raise ValueError("Masked source still contains type annotations")
    return masked

def metadata(entry: dict) -> dict:
    return {
        key: value if key == "variables" else metadata(value)
        for key, value in entry.items()
        if isinstance(value, dict)
    }

def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary_path.replace(path)

def prepare_file(
    row: dict, *, dataset_dir: Path, sources_dir: Path, output_dir: Path, joern_dir: Path
) -> list:
    repo = row["repo_name"]
    path = row["file_path"]
    tag = hashlib.sha256(path.encode()).hexdigest()

    try:
        raw_source = sources_dir / "raw" / path
        recovered_source = sources_dir / "resolved" / path
        source_path = recovered_source if recovered_source.is_file() else raw_source
        if not source_path.is_file():
            raise FileNotFoundError("pinned source unavailable")

        with tokenize.open(source_path) as source_file:
            masked = mask_source(source_file.read())

        project_file = dataset_dir / "processed_projects_cleaned" / f"{repo}.json"
        entry = metadata(json.loads(project_file.read_bytes())[path])
        entry["code"] = masked
        save(output_dir / "files" / f"{tag}.json", entry)

        graphs = generate_dot_graphs(masked, path, joern_dir, extract_subgraphs, 300)
        variants = defaultdict(dict)
        for graph, dot in graphs.items():
            for representation, body in derive_entry(dot, graph, "head").items():
                variants[representation][graph] = body
        for representation, graphs_by_type in variants.items():
            save(output_dir / representation / f"{tag}.json", {path: graphs_by_type})

        return [repo, path, tag, hashlib.sha256(masked.encode()).hexdigest(), "ok"]
    except Exception as error:
        return [repo, path, tag, None, repr(error)[:1000]]

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--sources-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--joern-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()

    manifest = args.dataset_dir / "selected_files_new.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))["selected_files"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prepare = partial(
        prepare_file,
        dataset_dir=args.dataset_dir,
        sources_dir=args.sources_dir,
        output_dir=args.output_dir,
        joern_dir=args.joern_dir.resolve(),
    )
    with ProcessPoolExecutor(args.workers) as pool:
        with (args.output_dir / "audit.jsonl").open("w", encoding="utf-8") as audit:
            jobs = [pool.submit(prepare, row) for row in rows]
            for index, job in enumerate(as_completed(jobs), 1):
                print(json.dumps(job.result()), file=audit, flush=True)
                if index % 50 == 0:
                    print(f"{index}/{len(rows)}", flush=True)
    (args.output_dir / "complete").touch()

if __name__ == "__main__":
    main()
