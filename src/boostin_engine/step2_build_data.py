import pandas as pd
import numpy as np
import random
import os

# === 路径配置：自动定位项目根目录 ===
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
CONNECT_DATA_PATH = os.path.join(PROJECT_ROOT, 'connect_data.csv')

def generate_network_signals_for_strategy(strategy_name, param_ranges):
    """按照指定策略批量生成网络信号数据"""
    
    # 读取原始数据和特征均值
    original_data_file = CONNECT_DATA_PATH
    mean_values_file = os.path.join(DATA_DIR, 'feature_means.csv')
    output_dir = os.path.join(DATA_DIR, 'step_data_2')
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = f'{output_dir}/generated_signals_{strategy_name}.csv'
    meta_file = f'{output_dir}/generated_signals_{strategy_name}_meta.csv'
    
    # 读取原始数据
    print(f"正在为策略 {strategy_name} 读取原始数据...")
    original_df = pd.read_csv(original_data_file)
    
    # 读取特征均值
    print("正在读取特征均值...")
    if os.path.exists(mean_values_file):
        mean_df = pd.read_csv(mean_values_file)
        mean_dict = dict(zip(mean_df['feature'], mean_df['mean_value']))
    else:
        # 如果特征均值文件不存在，从原始数据计算
        print("特征均值文件不存在，从原始数据计算...")
        mean_dict = {col: original_df[col].mean() for col in original_df.columns if col != 'score' and col != 'business'}
    
    # 获取原始数据的列顺序
    original_columns = original_df.columns.tolist()
    
    # 根据策略确定要修改的特征
    if strategy_name == 'strategy_rx_rssi_1':
        # 信号强度与下行吞吐量
        feature1_name = 'avg beacon rssi_mean'
        feature2_name = 'diff rx bytes_mean'
        feature1_values = param_ranges['rssi']
        feature2_values = param_ranges['rx']
        feature1_prefix = 'avg beacon rssi'
        feature2_prefix = 'diff rx bytes'
    elif strategy_name == 'strategy_rssi_latency':
        # 信号强度与时延
        feature1_name = 'avg beacon rssi_mean'
        feature2_name = 'total_latency_50_percent_mean'
        feature1_values = param_ranges['rssi']
        feature2_values = param_ranges['latency']
        feature1_prefix = 'avg beacon rssi'
        feature2_prefix = 'total_latency_50_percent'
    elif strategy_name == 'strategy_chload_rx':
        # 信道负载与吞吐量
        feature1_name = 'chload_mean'
        feature2_name = 'diff rx bytes_mean'
        feature1_values = param_ranges['chload']
        feature2_values = param_ranges['rx']
        feature1_prefix = 'chload'
        feature2_prefix = 'diff rx bytes'
    elif strategy_name == 'strategy_rx_tx':
        # 上下行传输不对称性
        feature1_name = 'diff rx bytes_mean'
        feature2_name = 'diff tx bytes_mean'
        feature1_values = param_ranges['rx']
        feature2_values = param_ranges['tx']
        feature1_prefix = 'diff rx bytes'
        feature2_prefix = 'diff tx bytes'
    else:
        raise ValueError(f"未知策略: {strategy_name}")
    
    # 验证特征是否存在
    for col in [feature1_name, feature2_name]:
        if col not in original_columns:
            print(f"警告: 特征 '{col}' 不存在于原始数据中")
    
    # 每个组合生成多少条数据
    samples_per_combination = 1
    
    # 创建生成的数据列表
    generated_data = []
    
    # 生成数据
    print(f"\n开始为策略 {strategy_name} 生成网络信号数据...")
    total_combinations = len(feature1_values) * len(feature2_values)
    total_samples = total_combinations * samples_per_combination
    print(f"参数组合数量: {total_combinations}")
    print(f"总共将生成: {total_samples} 条数据")
    
    for i, value1 in enumerate(feature1_values):
        for j, value2 in enumerate(feature2_values):
            for k in range(samples_per_combination):
                # 创建新的数据行字典
                new_row = {}
                
                # 首先，为所有特征填充均值
                for col in original_columns:
                    if col in mean_dict:
                        new_row[col] = mean_dict[col]
                    else:
                        if col == 'business':
                            new_row[col] = random.randint(0, 1)
                        elif col == 'score':
                            new_row[col] = -1  # 未打标标记
                        else:
                            new_row[col] = 0
                
                # 修改特征1的相关特征值
                for suffix in ['_mean', '_max', '_min', '_range', '_std']:
                    col_name = f"{feature1_prefix}{suffix}"
                    if col_name in new_row:
                        if suffix == '_mean':
                            new_row[col_name] = value1
                        elif suffix in ['_max', '_min']:
                            new_row[col_name] = value1
                        elif suffix == '_range':
                            new_row[col_name] = 0
                        elif suffix == '_std':
                            new_row[col_name] = 0
                
                # 修改特征2的相关特征值
                for suffix in ['_mean', '_max', '_min', '_range', '_std']:
                    col_name = f"{feature2_prefix}{suffix}"
                    if col_name in new_row:
                        if suffix == '_mean':
                            new_row[col_name] = value2
                        elif suffix in ['_max', '_min']:
                            new_row[col_name] = value2
                        elif suffix == '_range':
                            new_row[col_name] = 0
                        elif suffix == '_std':
                            new_row[col_name] = 0
                
                # 添加元信息
                meta_info = {
                    'generated_value1': value1,
                    'generated_value2': value2,
                    'strategy': strategy_name,
                    'sample_id': f"gen_{strategy_name}_{value1}_{value2}_{k}",
                    'is_generated': 1
                }
                
                generated_data.append({
                    'data': new_row,
                    'meta': meta_info
                })
    
    # 创建DataFrame
    data_list = [item['data'] for item in generated_data]
    meta_list = [item['meta'] for item in generated_data]
    
    generated_df = pd.DataFrame(data_list, columns=original_columns)
    meta_df = pd.DataFrame(meta_list)
    
    # 保存数据
    generated_df.to_csv(output_file, index=False)
    meta_df.to_csv(meta_file, index=False)
    
    print(f"生成的数据已保存到: {output_file}")
    print(f"元信息已保存到: {meta_file}")
    print(f"数据形状: {generated_df.shape}")
    
    return generated_df, meta_df

def generate_all_strategies():
    """生成所有策略的数据"""
    
    # 定义四种策略的参数范围
    strategies = {
        'strategy_rx_rssi_1': {
            'rssi': [-30, -40, -50, -60, -70, -80, -90, -100],
            'rx': [10000, 50000, 100000, 150000, 200000, 250000, 300000, 350000, 400000]
        },
        'strategy_rssi_latency': {
            'rssi': [-30, -40, -50, -60, -70, -80, -90, -100],  # 待补充
            'latency': [1, 3, 5, 7, 9, 11, 13, 15, 17]  # 待补充
        },
        'strategy_chload_rx': {
            'chload': [13, 100, 200, 300, 400, 500, 600, 700, 817],  # 待补充
            'rx': [10000, 50000, 100000, 150000, 200000, 250000, 300000, 350000, 400000]  # 待补充
        },
        'strategy_rx_tx': {
            'rx': [10000, 50000, 100000, 150000, 200000, 250000, 300000, 350000, 400000],  # 待补充
            'tx': [10000, 50000, 100000, 150000, 200000, 250000, 300000, 350000, 400000]  # 待补充
        }
    }
    
    results = {}
    
    for strategy_name, param_ranges in strategies.items():
        print(f"\n{'='*60}")
        print(f"处理策略: {strategy_name}")
        print(f"{'='*60}")
        
        if all(len(v) > 0 for v in param_ranges.values()):
            df, meta = generate_network_signals_for_strategy(strategy_name, param_ranges)
            results[strategy_name] = (df, meta)
        else:
            print(f"策略 {strategy_name} 的参数范围未完全指定，跳过...")
    
    return results

if __name__ == "__main__":
    generate_all_strategies()