import pandas as pd
import numpy as np
import os

# === 路径配置：自动定位项目根目录 ===
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')

def convert_influence_matrix(input_file, output_file):
    """
    将文件转换为矩阵格式
    
    Parameters:
    -----------
    input_file : str
        输入文件路径
    output_file : str
        输出文件路径
    """
    
    # 读取输入文件
    df = pd.read_csv(input_file)
    
    # 假设数据格式：第一列是横坐标特征，第二列是纵坐标特征，第三列是影响度均值
    # 获取列名
    col_names = df.columns.tolist()
    
    # 检查是否有足够的列
    if len(col_names) < 3:
        raise ValueError(f"输入文件需要至少3列，但只有{len(col_names)}列")
    
    # 提取需要的列
    x_col = col_names[0]  # 第一列作为横坐标
    y_col = col_names[1]  # 第二列作为纵坐标
    value_col = col_names[2]  # 第三列作为影响度值
    
    print(f"使用列配置:")
    print(f"  横坐标列: {x_col}")
    print(f"  纵坐标列: {y_col}")
    print(f"  值列: {value_col}")
    
    # 提取数据
    x_values = df[x_col].unique()
    y_values = df[y_col].unique()
    
    # 排序以确保一致的顺序
    x_values = sorted(x_values)
    y_values = sorted(y_values)
    
    print(f"\n横坐标唯一值 ({len(x_values)}个): {x_values}")
    print(f"纵坐标唯一值 ({len(y_values)}个): {y_values}")
    
    # 创建矩阵
    matrix = pd.DataFrame(index=y_values, columns=x_values)
    
    # 填充矩阵
    for _, row in df.iterrows():
        x_val = row[x_col]
        y_val = row[y_col]
        value = row[value_col]
        matrix.at[y_val, x_val] = value
    
    # 转置矩阵，使横坐标为列，纵坐标为行
    matrix = matrix.T
    
    # 保存结果
    matrix.to_csv(output_file)
    print(f"\n转换完成！结果已保存到 {output_file}")
    
    # 显示结果摘要
    print(f"\n生成的矩阵形状: {matrix.shape}")
    print(f"前几行数据:")
    print(matrix.head())
    
    return matrix

def convert_specific_files():
    """
    针对特定文件进行转换
    """
    # 读取第二个文件
    input_file = 'generated_sample_influence_results.csv'
    output_file = 'converted_influence_matrix.csv'
    
    # 读取数据
    df = pd.read_csv(input_file)
    
    # 根据您的数据，我们知道需要提取哪些列
    # 第一个特征: rssi (第二列，索引1)
    # 第二个特征: rx (第三列，索引2) 
    # 影响度均值: influence_mean (第七列，索引6)
    
    # 提取需要的列
    extracted_data = df.iloc[:, [1, 2, 6]]  # 选择第2,3,7列
    
    # 创建临时文件
    temp_file = 'temp_extracted_data.csv'
    extracted_data.to_csv(temp_file, index=False, header=['rssi', 'rx', 'influence_mean'])
    
    print("已提取需要的列数据:")
    print(extracted_data.head())
    print(f"\n保存到临时文件: {temp_file}")
    
    # 转换数据
    matrix = convert_influence_matrix(temp_file, output_file)
    
    # 清理临时文件
    import os
    os.remove(temp_file)
    
    return matrix

def flexible_converter(input_file, output_file, 
                       x_col_index=0, y_col_index=1, value_col_index=2):
    """
    更灵活的转换器，可以指定列索引
    
    Parameters:
    -----------
    input_file : str
        输入文件路径
    output_file : str
        输出文件路径
    x_col_index : int
        横坐标列的索引
    y_col_index : int
        纵坐标列的索引
    value_col_index : int
        值列的索引
    """
    
    # 读取输入文件
    df = pd.read_csv(input_file)
    
    # 检查索引是否有效
    if x_col_index >= len(df.columns) or y_col_index >= len(df.columns) or value_col_index >= len(df.columns):
        raise ValueError(f"列索引超出范围。文件有{len(df.columns)}列")
    
    # 获取列名
    col_names = df.columns.tolist()
    
    # 提取需要的列
    x_col = col_names[x_col_index]
    y_col = col_names[y_col_index]
    value_col = col_names[value_col_index]
    
    print(f"使用列配置:")
    print(f"  横坐标列 ({x_col_index}): {x_col}")
    print(f"  纵坐标列 ({y_col_index}): {y_col}")
    print(f"  值列 ({value_col_index}): {value_col}")
    
    # 提取数据
    x_values = df[x_col].unique()
    y_values = df[y_col].unique()
    
    # 排序以确保一致的顺序
    x_values = sorted(x_values)
    y_values = sorted(y_values)
    
    print(f"\n横坐标唯一值 ({len(x_values)}个): {x_values}")
    print(f"纵坐标唯一值 ({len(y_values)}个): {y_values}")
    
    # 创建矩阵
    matrix = pd.DataFrame(index=y_values, columns=x_values)
    
    # 填充矩阵
    for _, row in df.iterrows():
        x_val = row[x_col]
        y_val = row[y_col]
        value = row[value_col]
        matrix.at[y_val, x_val] = value
    
    # 转置矩阵，使横坐标为列，纵坐标为行
    matrix = matrix.T
    
    # 保存结果
    matrix.to_csv(output_file)
    print(f"\n转换完成！结果已保存到 {output_file}")
    
    # 显示结果摘要
    print(f"\n生成的矩阵形状: {matrix.shape}")
    print(f"前几行数据:")
    print(matrix.head())
    
    return matrix

if __name__ == "__main__":
    # 方法1: 使用通用转换器
    print("=" * 50)
    print("方法1: 使用通用转换器")
    print("=" * 50)
    
    # 创建简化版本的数据文件
    with open('simplified_data.csv', 'w') as f:
        f.write("feature1,feature2,influence\n")
        f.write("-30,10000,1.668231\n")
        f.write("-30,50000,1.68683\n")
        f.write("-40,10000,1.78428\n")
        f.write("-40,50000,1.80955\n")
        f.write("-50,10000,1.785187\n")
        f.write("-50,50000,1.811787\n")
    
    matrix1 = convert_influence_matrix('simplified_data.csv', 'output_matrix1.csv')
    
    # 方法2: 针对特定文件转换
    print("\n" + "=" * 50)
    print("方法2: 针对特定文件转换")
    print("=" * 50)
    
    try:
        matrix2 = convert_specific_files()
    except Exception as e:
        print(f"转换特定文件时出错: {e}")
        print("请确保文件路径正确")
    
    # 方法3: 使用灵活转换器
    print("\n" + "=" * 50)
    print("方法3: 使用灵活转换器")
    print("=" * 50)
    
    # 对于您的数据文件，特征列是第2和第3列（索引1和2），值列是第7列（索引6）
    try:
        matrix3 = flexible_converter(
            input_file='generated_sample_influence_results.csv',
            output_file='output_matrix3.csv',
            x_col_index=1,  # rssi列
            y_col_index=2,  # rx列
            value_col_index=6  # influence_mean列
        )
        
        # 显示生成的矩阵
        print("\n" + "=" * 50)
        print("最终生成的矩阵（部分）:")
        print("=" * 50)
        print(matrix3.head())
        
    except Exception as e:
        print(f"使用灵活转换器时出错: {e}")