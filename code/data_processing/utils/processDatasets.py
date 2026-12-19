from ddg_utils import DDG
from cdg_utils import CDG
from cfg_utils import CFG
from ast_utils import AST
import os
from tqdm import tqdm
from parseCode import code_to_graph
from concurrent.futures import ThreadPoolExecutor, as_completed

def generate_graph_file(file, datasets_path, force_generate=True):
    datasets_name = datasets_path.split('/')[-1]
    graph_repr_list = ['all']
    graph_format_list = ['graphml', 'graphson', 'dot']
    for graph_format in graph_format_list:
        if not os.path.isdir(os.path.join(datasets_path, str(file), f'{file}-{graph_format}-out')):
            os.makedirs(os.path.join(datasets_path, str(file), f'{file}-{graph_format}-out'))
            if not os.path.isdir(os.path.join(datasets_path, str(file), f'{file}-{graph_format}-out', 'before')):
                os.makedirs(os.path.join(datasets_path, str(file), f'{file}-{graph_format}-out', 'before'))
            if not os.path.isdir(os.path.join(datasets_path, str(file), f'{file}-{graph_format}-out', 'after')):
                os.makedirs(os.path.join(datasets_path, str(file), f'{file}-{graph_format}-out', 'after'))
        for graph_repr in graph_repr_list:
            code_to_graph(
                code_path=datasets_path,
                codedir_name=str(file),
                code_name=str(file),
                datasets_name=datasets_name,
                output_path=os.path.join(datasets_path, str(file), f'{file}-{graph_format}-out'),
                language='c',
                graph_format=graph_format,
                graph_repr=graph_repr,
                force_generate=force_generate
            )
        
def clear_data(datasets_path, file):
    graph_repr_list = ['graphml', 'graphson', 'dot']
    graph_format_list = ['ast', 'cfg', 'cdg', 'ddg', 'pdg']
    parts_list = ['before', 'after']
    try:
        for graph_repr in graph_repr_list:
            for part in parts_list:   
                file_path = os.path.join(datasets_path, file, f"{file}-{graph_repr}-out", part)
                for graph_format in graph_format_list:
                    dir_path = os.path.join(file_path, graph_format)
                    file_list = os.listdir(dir_path)
                    save_file = f'1-{graph_format}.{graph_format}'
                    if not os.path.exists(os.path.join(dir_path, save_file)) and os.path.exists(os.path.join(dir_path, f'{graph_format}.{graph_format}')):
                        print(f"已存在处理好的图数据，跳过{file}")
                    else: 
                        file.remove(save_file)
                        for i in file_list:
                            os.remove(os.path.join(dir_path, i))
                        os.rename(os.path.join(dir_path, save_file), os.path.join(dir_path, f'{graph_format}.{graph_format}'))
    except Exception as e:
        print(f'错误:{e}')

    
def generate_graph_text_file(file, datasets_path):
    graph_list = ['ast', 'cfg', 'cdg', 'ddg']
    parts_list = ['before', 'after']
    for part in parts_list:
        for graph in graph_list:
            text_dir_path = os.path.join(datasets_path, file, f"{file}-text-out")
            if not os.path.exists(text_dir_path):
                os.mkdir(text_dir_path)
            text_part_path = os.path.join(datasets_path, file, f"{file}-text-out", part)
            if not os.path.exists(text_part_path):
                os.mkdir(text_part_path)
            text_graph_path = os.path.join(datasets_path, file, f"{file}-text-out", part, graph)
            if not os.path.exists(text_graph_path):
                os.mkdir(text_graph_path)
            dot_path = os.path.join(datasets_path, file, f"{file}-dot-out", part, graph, f"{graph}.dot")
            text = ''
            if graph == 'cfg':
                parse = CFG(dot_file_path=dot_path)
                parse.parse_dot_file()
                text = parse.explain_cfg_in_natural_language()  
            elif graph == 'cdg':
                parse = CDG(dot_file_path=dot_path)
                parse.parse_dot_file()
                text = parse.explain_cdg_in_natural_language()  
            elif graph == 'ddg':
                parse = DDG(dot_file_path=dot_path)
                parse.parse_dot_file()
                text = parse.explain_ddg_in_natural_language()  
            elif graph == 'ast':
                parse = AST(dot_file_path=dot_path)
                parse.parse_dot_file()
                text = parse.explain_ast_in_natural_language()    
            textdir_path = os.path.join(datasets_path, file, f"{file}-text-out", part, graph)
            if not os.path.exists(textdir_path):
                os.mkdir(textdir_path)
            text_path = os.path.join(datasets_path, file, f"{file}-text-out", part, graph, f"{graph}.txt")
            with open(text_path, 'w') as f:
                f.write(text)

def generate_graphcomp_text_file(file, datasets_path):
    graph_list = ['ast', 'cfg', 'ddg']
    parts_list = ['before', 'after']
    
    for part in parts_list:
        for graph in graph_list:
            print(f"开始处理{file}的{part}中的{graph}图")
            
            text_dir_path = os.path.join(datasets_path, file, f"{file}-text-graphcomp-out")
            if not os.path.exists(text_dir_path):
                os.makedirs(text_dir_path)
            text_part_path = os.path.join(text_dir_path, part)
            if not os.path.exists(text_part_path):
                os.makedirs(text_part_path)
            text_graph_path = os.path.join(text_part_path, graph)
            if not os.path.exists(text_graph_path):
                os.makedirs(text_graph_path)
            
            dot_path = os.path.join(datasets_path, file, f"{file}-graphcomp-out", part, graph, f"{graph}.dot")
            
            if not os.path.exists(dot_path):
                print(f"警告: 找不到文件 {dot_path}")
                continue
                
            text = ''
            try:
                if graph == 'cfg':
                    parse = CFG(dot_file_path=dot_path)
                    parse.parse_dot_file()
                    text = parse.explain_cfg_in_natural_language()  
                elif graph == 'cdg' or graph == 'ddg':
                    parse = DDG(dot_file_path=dot_path)
                    parse.parse_dot_file()
                    text = parse.explain_ddg_in_natural_language()  
                elif graph == 'ast':
                    parse = AST(dot_file_path=dot_path)
                    parse.parse_dot_file()
                    text = parse.explain_ast_in_natural_language()
                
                text_path = os.path.join(text_graph_path, f"{graph}.txt", encoding='utf-8')
                with open(text_path, 'w') as f:
                    f.write(text)
                print(f"成功将{dot_path}转换为{text_path}")
            except Exception as e:
                print(f"处理{dot_path}时出错: {str(e)}")
 
def process_bigvul(datasets_path):
    files = range(177736, 188636)

    total_files = len(files)
    with ThreadPoolExecutor(max_workers=64) as executor:
        futures = []
        for file in files:
            futures.append(executor.submit(process_inidividual_file, datasets_path, str(file)))
        for future in tqdm(as_completed(futures), total=total_files, desc="Processing files"):
            future.result()

def process_inidividual_file(datasets_path, file):
    generate_graph_file(datasets_path=datasets_path, file=file, force_generate=False)

def process_unbigvul_inidividual_file(datasets_path="./data/test_py", file="test"):
    force_generate=True
    datasets_name = "test_py"
    graph_repr='cfg'
    graph_format='dot'
    code_to_graph(
        code_path=datasets_path,
        codedir_name=str(file),
        code_name=str(file),
        datasets_name=datasets_name,
        output_path=os.path.join(datasets_path, f'{file}_out'),
        language='python',
        graph_format=graph_format,
        graph_repr=graph_repr,
        force_generate=force_generate
    )
    dir_path = os.path.join(datasets_path, f'{file}_out', graph_repr)
    file_list = os.listdir(dir_path)
    save_file = f'1-{graph_repr}.{graph_format}'
    if not os.path.exists(os.path.join(dir_path, save_file)) and os.path.exists(os.path.join(dir_path, f'{graph_format}.{graph_format}')):
        print(f"已存在处理好的图数据，跳过{file}")
    else: 
        file_list.remove(save_file) 
        for i in file_list:
            os.remove(os.path.join(dir_path, i))
        os.rename(os.path.join(dir_path, save_file), os.path.join(dir_path, f'{graph_repr}.{graph_format}'))

def process_all_graphcomp_to_text(datasets_path):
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
                    futures.append(executor.submit(generate_graphcomp_text_file, file=id_dir, datasets_path=datasets_path))
                else:
                    print(f"ID {id_dir} 没有graphcomp-out目录，跳过")
            
            for future in tqdm(as_completed(futures), total=len(futures), desc="处理ID目录"):
                try:
                    future.result()
                except Exception as e:
                    print(f"处理ID目录时出错: {str(e)}")
        
        print("所有ID的graphcomp-out处理完成")
    except Exception as e:
        print(f"处理所有ID时出错: {str(e)}")
        import traceback
        print(traceback.format_exc())

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1].lower() == 'all':
            datasets_path = sys.argv[2] if len(sys.argv) > 2 else "./bigvul"
            print(f"将处理路径 {datasets_path} 中所有ID目录的graphcomp-out文件")
            process_all_graphcomp_to_text(datasets_path=datasets_path)
        else:
            file_id = sys.argv[1]
            datasets_path = sys.argv[2] if len(sys.argv) > 2 else "./bigvul"
            print(f"将处理文件 {file_id} 在路径 {datasets_path} 中的graphcomp-out文件")
            generate_graphcomp_text_file(file=file_id, datasets_path=datasets_path)
    else:
        print("使用说明:")
        print("  处理单个ID: python processDatasets.py <id> [datasets_path]")
        print("  处理所有ID: python processDatasets.py all [datasets_path]")
        print("  datasets_path默认为'./bigvul'")
        print("\n示例:")
        print("  python processDatasets.py 177736")
        print("  python processDatasets.py all")
        print("  python processDatasets.py all g:/学习/项目/CodeGraph/codeGNN-new/codeGNN/bigvul")
    
