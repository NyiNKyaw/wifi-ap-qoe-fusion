import pandas as pd
import numpy as np
import os

# === 路径配置：自动定位项目根目录 ===
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
CONNECT_DATA_PATH = os.path.join(PROJECT_ROOT, 'connect_data.csv')

def calculate_feature_means():
    """统计connect_data.csv中各个特征的均值（排除business和score列）"""
    
    # 读取数据
    input_file = CONNECT_DATA_PATH
    output_file = os.path.join(DATA_DIR, 'feature_means.csv')
    
    if not os.path.exists(input_file):
        print(f"错误: 文件 {input_file} 不存在！")
        return
    
    print(f"正在读取数据文件: {input_file}")
    df = pd.read_csv(input_file)
    
    print(f"数据集形状: {df.shape}")
    
    # 排除不需要的列
    exclude_columns = ['business', 'score']
    available_exclude = [col for col in exclude_columns if col in df.columns]
    
    if 'business' not in df.columns:
        print("警告: 'business' 列不存在于数据中")
    if 'score' not in df.columns:
        print("警告: 'score' 列不存在于数据中")
    
    # 获取需要计算均值的列
    feature_columns = [col for col in df.columns if col not in available_exclude]
    
    print(f"排除的列: {available_exclude}")
    print(f"需要计算均值的特征数量: {len(feature_columns)}")
    
    # 计算每个特征的均值
    feature_means = {}
    
    for col in feature_columns:
        if df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
            mean_val = df[col].mean()
            feature_means[col] = mean_val
        else:
            print(f"跳过非数值列: {col}")
    
    # 创建结果DataFrame
    result_df = pd.DataFrame({
        'feature': list(feature_means.keys()),
        'mean_value': list(feature_means.values())
    })
    
    # 按特征名排序
    result_df = result_df.sort_values('feature')
    
    # 保存到CSV文件
    result_df.to_csv(output_file, index=False)
    print(f"\n特征均值已保存到: {output_file}")
    
    # 显示前10个特征
    print(f"\n前10个特征的均值:")
    print(result_df.head(10).to_string(index=False))
    
    return feature_means

if __name__ == "__main__":
    calculate_feature_means()