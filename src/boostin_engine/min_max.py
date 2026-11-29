import pandas as pd
import numpy as np
import os

# === 路径配置：自动定位项目根目录 ===
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
CONNECT_DATA_PATH = os.path.join(PROJECT_ROOT, 'connect_data.csv')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'results')

# 读取数据
df = pd.read_csv(CONNECT_DATA_PATH)

# 找出所有包含'mean'的列
mean_columns = [col for col in df.columns if 'mean' in col.lower()]

# 计算每个mean列的5%和95%分位数
percentile_stats = {}
for col in mean_columns:
    # 检查列是否包含数值数据且非空
    if pd.api.types.is_numeric_dtype(df[col]) and not df[col].dropna().empty:
        # 移除NaN值
        data = df[col].dropna()
        
        if len(data) > 0:
            p5 = data.quantile(0.05)
            p95 = data.quantile(0.95)
            min_val = data.min()
            max_val = data.max()
            mean_val = data.mean()
            median_val = data.median()
            
            percentile_stats[col] = {
                '5%_percentile': p5,
                '95%_percentile': p95,
                'min': min_val,
                'max': max_val,
                'mean': mean_val,
                'median': median_val,
                '90%_range': p95 - p5,  # 90%的数据范围
                'full_range': max_val - min_val,
                'count': len(data),
                'missing': df[col].isnull().sum()
            }
        else:
            print(f"警告: 列 {col} 没有有效的数值数据")
    else:
        print(f"警告: 列 {col} 不是数值类型或全为NaN，已跳过")

# 将结果转换为DataFrame以便更好查看
stats_df = pd.DataFrame(percentile_stats).T
print("各mean列的5%和95%分位数统计:")
print("=" * 100)

# 按列名排序
stats_df = stats_df.sort_index()

# 设置显示选项
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)
pd.set_option('display.float_format', lambda x: f"{x:.6f}" if isinstance(x, (int, float)) else x)

print(stats_df[['5%_percentile', '95%_percentile', '90%_range', 'min', 'max', 'mean', 'median', 'count']])

# 详细输出每个mean列的统计
print("\n" + "="*100)
print("详细统计（按列名排序）:")
print("="*100)

for col in sorted(percentile_stats.keys()):
    stats = percentile_stats[col]
    print(f"{col}:")
    print(f"  5%分位数:  {stats['5%_percentile']:.6f}")
    print(f"  95%分位数: {stats['95%_percentile']:.6f}")
    print(f"  90%数据范围: {stats['90%_range']:.6f}")
    print(f"  最小值:    {stats['min']:.6f}")
    print(f"  最大值:    {stats['max']:.6f}")
    print(f"  平均值:    {stats['mean']:.6f}")
    print(f"  中位数:    {stats['median']:.6f}")
    print(f"  完整范围:  {stats['full_range']:.6f}")
    print(f"  数据量:    {stats['count']} (缺失: {stats['missing']})")
    print("-" * 80)

# 创建汇总统计
if percentile_stats:
    print("\n" + "="*100)
    print("汇总统计:")
    print(f"总mean列数: {len(mean_columns)}")
    print(f"成功分析列数: {len(percentile_stats)}")
    
    # 创建一个DataFrame来统计整体情况
    summary_data = {
        '平均5%分位数': [stats_df['5%_percentile'].mean()],
        '平均95%分位数': [stats_df['95%_percentile'].mean()],
        '平均90%范围': [stats_df['90%_range'].mean()],
        '最小5%分位数': [stats_df['5%_percentile'].min()],
        '最大95%分位数': [stats_df['95%_percentile'].max()],
        '最大90%范围': [stats_df['90%_range'].max()],
        '最小90%范围': [stats_df['90%_range'].min()]
    }
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(float_format=lambda x: f"{x:.6f}"))

# 保存结果到CSV文件
os.makedirs(OUTPUT_DIR, exist_ok=True)
stats_csv = os.path.join(OUTPUT_DIR, 'mean_columns_percentile_stats.csv')
stats_df.to_csv(stats_csv)
print(f"\n统计结果已保存到 'mean_columns_percentile_stats.csv'")

# 可选：可视化5%和95%分位数的分布
try:
    import matplotlib.pyplot as plt
    
    if percentile_stats:
        # 选择一些重要的列进行可视化
        important_cols = [col for col in percentile_stats.keys() if any(keyword in col.lower() 
                          for keyword in ['score', 'phyrate', 'latency', 'rssi', 'per', 'noise'])]
        
        if important_cols:
            fig, axes = plt.subplots(len(important_cols), 1, figsize=(12, 3*len(important_cols)))
            if len(important_cols) == 1:
                axes = [axes]
            
            for idx, col in enumerate(important_cols[:10]):  # 最多显示10个
                stats = percentile_stats[col]
                
                # 创建箱线图
                axes[idx].boxplot(df[col].dropna(), vert=False)
                axes[idx].axvline(stats['5%_percentile'], color='red', linestyle='--', alpha=0.7, label='5%分位数')
                axes[idx].axvline(stats['95%_percentile'], color='green', linestyle='--', alpha=0.7, label='95%分位数')
                axes[idx].axvline(stats['median'], color='blue', linestyle='-', alpha=0.5, label='中位数')
                
                axes[idx].set_title(f'{col}\n5%: {stats["5%_percentile"]:.2f}, 95%: {stats["95%_percentile"]:.2f}')
                axes[idx].legend()
                axes[idx].set_xlabel('值')
            
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 'mean_columns_percentiles.png'), dpi=150, bbox_inches='tight')
            print(f"可视化图表已保存到 '{os.path.join(OUTPUT_DIR, 'mean_columns_percentiles.png')}'")
            plt.show()
            
except ImportError:
    print("注意: 未安装matplotlib，跳过可视化部分。如需可视化请安装: pip install matplotlib")