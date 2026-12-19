import os
import sys
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils.ast_utils import AST
from utils.cfg_utils import CFG
from utils.ddg_utils import DDG

def fix_dot_to_text(file_id, datasets_path, graph_type="graphcomp"):
    graph_list = ['ast', 'cfg', 'ddg']
    parts_list = ['before', 'after']
    
    for part in parts_list:
        for graph in graph_list:
            print(f"开始处理{file_id}的{part}中的{graph}图 (图类型: {graph_type})")
            
            text_dir_path = os.path.join(datasets_path, file_id, f"{file_id}-text-{graph_type}-out")
            if not os.path.exists(text_dir_path):
                os.makedirs(text_dir_path)
            text_part_path = os.path.join(text_dir_path, part)
            if not os.path.exists(text_part_path):
                os.makedirs(text_part_path)
            text_graph_path = os.path.join(text_part_path, graph)
            if not os.path.exists(text_graph_path):
                os.makedirs(text_graph_path)
            
            dot_path = os.path.join(datasets_path, file_id, f"{file_id}-{graph_type}-out", part, graph, f"{graph}.dot")
            
            if not os.path.exists(dot_path):
                print(f"警告: 找不到文件 {dot_path}")
                continue
                
            text = ''
            try:
                if graph == 'cfg':
                    parse = CFG(dot_file_path=dot_path)
                    parse.parse_dot_file()
                    text = parse.explain_cfg_in_natural_language()  
                elif graph == 'ddg':
                    parse = DDG(dot_file_path=dot_path)
                    parse.parse_dot_file()
                    text = parse.explain_ddg_in_natural_language()  
                elif graph == 'ast':
                    parse = AST(dot_file_path=dot_path)
                    parse.parse_dot_file()
                    text = parse.explain_ast_in_natural_language()
                
                text = text.encode('utf-8', errors='ignore').decode('utf-8')
                text = text.replace('��', ' → ')
                text = text.replace('�', '')
                
                text_path = os.path.join(text_graph_path, f"{graph}.txt")
                with open(text_path, 'w', encoding='utf-8') as f:
                    f.write(text)
                print(f"成功将{dot_path}转换为{text_path}")
            except Exception as e:
                print(f"处理{dot_path}时出错: {str(e)}")
                import traceback
                print(traceback.format_exc())
    
    return f"ID {file_id} 的 {graph_type} 处理完成"

def process_all_ids(datasets_path):
    try:
        all_dirs = [d for d in os.listdir(datasets_path) if os.path.isdir(os.path.join(datasets_path, d))]
        id_dirs = [d for d in all_dirs if d.isdigit()]
        
        if not id_dirs:
            print(f"在{datasets_path}中未找到任何ID目录")
            return
        
        print(f"找到{len(id_dirs)}个ID目录，开始处理...")
        
        with ThreadPoolExecutor(max_workers=16) as executor:
            futures = []
            for id_dir in id_dirs:
                if os.path.exists(os.path.join(datasets_path, id_dir, f"{id_dir}-graphcomp-out")):
                    futures.append(executor.submit(fix_dot_to_text, file_id=id_dir, datasets_path=datasets_path, graph_type="graphcomp"))
                else:
                    print(f"ID {id_dir} 没有graphcomp-out目录，跳过")
                    
                if os.path.exists(os.path.join(datasets_path, id_dir, f"{id_dir}-graphspar-out")):
                    futures.append(executor.submit(fix_dot_to_text, file_id=id_dir, datasets_path=datasets_path, graph_type="graphspar"))
                else:
                    print(f"ID {id_dir} 没有graphspar-out目录，跳过")
            
            for future in tqdm(as_completed(futures), total=len(futures), desc="处理ID目录"):
                try:
                    result = future.result()
                    print(result)
                except Exception as e:
                    print(f"处理ID目录时出错: {str(e)}")
        
        print("所有ID的graphcomp-out和graphspar-out处理完成")
    except Exception as e:
        print(f"处理所有ID时出错: {str(e)}")
        import traceback
        print(traceback.format_exc())

def process_single_id_all_graphs(file_id, datasets_path):
    results = []
    
    if os.path.exists(os.path.join(datasets_path, file_id, f"{file_id}-graphcomp-out")):
        results.append(fix_dot_to_text(file_id=file_id, datasets_path=datasets_path, graph_type="graphcomp"))
    else:
        print(f"ID {file_id} 没有graphcomp-out目录")
    
    if os.path.exists(os.path.join(datasets_path, file_id, f"{file_id}-graphspar-out")):
        results.append(fix_dot_to_text(file_id=file_id, datasets_path=datasets_path, graph_type="graphspar"))
    else:
        print(f"ID {file_id} 没有graphspar-out目录")
        
    return results

if __name__ == '__main__':
    if len(sys.argv) > 1:
        if sys.argv[1].lower() == 'all':
            datasets_path = sys.argv[2] if len(sys.argv) > 2 else "./bigvul"
            print(f"将处理路径 {datasets_path} 中所有ID目录的graphcomp-out和graphspar-out文件")
            process_all_ids(datasets_path=datasets_path)
        else:
            file_id = sys.argv[1]
            datasets_path = sys.argv[2] if len(sys.argv) > 2 else "./bigvul"
            print(f"将处理文件 {file_id} 在路径 {datasets_path} 中的所有图类型文件")
            results = process_single_id_all_graphs(file_id=file_id, datasets_path=datasets_path)
            for result in results:
                print(result)
    else:
        datasets_path = "./bigvul"
        print(f"未提供参数，默认处理路径 {datasets_path} 中所有ID目录的graphcomp-out和graphspar-out文件")
        process_all_ids(datasets_path=datasets_path)
