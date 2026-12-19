import os
import subprocess
import shutil
"""
    函数名称: code_to_graph
    解析代码并导出指定图形表示
    参数:
"""

def code_to_graph(code_path, codedir_name, code_name, datasets_name, output_path, language="c", graph_format="dot", graph_repr="cfg", force_generate=True):

    script_dir = os.path.dirname(os.path.abspath(__file__))
    joern_parse_path = os.path.join(script_dir, "joern/joern-cli/joern-parse")
    joern_export_path = os.path.join(script_dir, "joern/joern-cli/joern-export")
    cpg_path = os.path.join(script_dir, "joern/joern-temp/tempBin/")

    if datasets_name == 'bigvul' or datasets_name == 'example_code':

        code_file_before = os.path.join(code_path, codedir_name, f"{code_name}-before.c")
        cpg_file_before = os.path.join(cpg_path, f"{datasets_name}_{codedir_name}_cpg_before.bin")
        if not os.path.exists(cpg_file_before) or force_generate is True:
            try:
                subprocess.run(
                    [joern_parse_path, code_file_before, "-o", cpg_file_before, "--language", language],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            except subprocess.CalledProcessError as e:
                print(f"joern-parse步骤产生错误: {e.stderr}")
                return None

        output_path_before = os.path.join(output_path, "before", f'{graph_repr}')
        
        if not os.path.exists(output_path_before) or force_generate is True:
            try:
                subprocess.run(
                    [joern_export_path, cpg_file_before, "-o", output_path_before, "--repr", graph_repr, "--format", graph_format],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            except subprocess.CalledProcessError as e:
                print(f"joern-export步骤产生错误: {e.stderr}")
                return None

        code_file_after = os.path.join(code_path, codedir_name, f"{code_name}-after.c")
        cpg_file_after = os.path.join(cpg_path, f"{datasets_name}_{codedir_name}_cpg_after.bin")
        if not os.path.exists(cpg_file_after) or force_generate is True:
            try:
                subprocess.run(
                    [joern_parse_path, code_file_after, "-o", cpg_file_after, "--language", language],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            except subprocess.CalledProcessError as e:
                print(f"joern-parse步骤产生错误: {e.stderr}")
                return None

        output_path_after = os.path.join(output_path, "after", f'{graph_repr}')

        if not os.path.exists(output_path_after) or force_generate is True:
            try:
                subprocess.run(
                    [joern_export_path, cpg_file_after, "-o", output_path_after, "--repr", graph_repr, "--format", graph_format],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            except subprocess.CalledProcessError as e:
                print(f"joern-export步骤产生错误: {e.stderr}")
                return None
    elif language == 'python':
        code_file = os.path.join(code_path, f"{code_name}.py")
        cpg_file_path = os.path.join(cpg_path, f"{datasets_name}_{code_name}_cpg.bin")
        if not os.path.exists(cpg_file_path) or force_generate is True:
            try:
                subprocess.run(
                    [joern_parse_path, code_file, "-o", cpg_file_path],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            except subprocess.CalledProcessError as e:
                print(f"joern-parse步骤产生错误: {e.stderr}")
                return None
        output_path = os.path.join(output_path, f'{graph_repr}')
        if not os.path.exists(output_path) or force_generate is True:
            if os.path.exists(output_path):
                shutil.rmtree(output_path)
            try:
                subprocess.run(
                    [joern_export_path, cpg_file_path, "-o", output_path, "--repr", graph_repr, "--format", graph_format],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            except subprocess.CalledProcessError as e:
                print(f"joern-export步骤产生错误: {e.stderr}")
                return None
        if os.path.exists(output_path):
            print(f'导出{graph_repr}格式的{graph_format}图成功')
        else:
            print(f'导出{graph_repr}格式的{graph_format}图失败')

        

    
