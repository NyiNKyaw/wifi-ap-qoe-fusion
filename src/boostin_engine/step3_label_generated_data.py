import pandas as pd
import numpy as np
import joblib
import os

# === 路径配置：自动定位项目根目录 ===
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

def label_generated_signals_for_strategy(strategy_name):
    """为指定策略的生成信号数据打标"""
    
    # 文件路径
    generated_data_file = os.path.join(DATA_DIR, 'step_data_2', f'generated_signals_{strategy_name}.csv')
    model_file = os.path.join(MODELS_DIR, 'trained_xgb_model.joblib')
    feature_columns_file = os.path.join(MODELS_DIR, 'feature_columns.joblib')
    
    output_dir = os.path.join(DATA_DIR, 'step_data_3')
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = f'{output_dir}/generated_signals_{strategy_name}_labeled.csv'
    
    print(f"开始为策略 {strategy_name} 的信号数据打标...")
    
    # 1. 检查文件是否存在
    if not os.path.exists(generated_data_file):
        print(f"错误: 文件 {generated_data_file} 不存在!")
        return None
    
    if not os.path.exists(model_file):
        print(f"错误: 模型文件 {model_file} 不存在!")
        return None
    
    if not os.path.exists(feature_columns_file):
        print(f"错误: 特征列文件 {feature_columns_file} 不存在!")
        return None
    
    # 2. 加载模型和特征列
    print("加载模型和特征列...")
    model = joblib.load(model_file)
    feature_columns = joblib.load(feature_columns_file)
    
    print(f"模型类型: {type(model)}")
    print(f"特征列数量: {len(feature_columns)}")
    
    # 3. 读取生成的数据
    print(f"读取生成的数据: {generated_data_file}")
    generated_df = pd.read_csv(generated_data_file)
    
    print(f"生成数据形状: {generated_df.shape}")
    
    # 4. 检查生成数据中的score列
    if 'score' not in generated_df.columns:
        print("错误: 生成的数据中没有'score'列!")
        return None
    
    # 5. 准备特征数据用于预测
    print("\n准备特征数据...")
    
    # 检查特征列是否存在于生成数据中
    missing_columns = [col for col in feature_columns if col not in generated_df.columns]
    if missing_columns:
        print(f"警告: {len(missing_columns)} 个特征列在生成数据中缺失，用0填充")
        for col in missing_columns:
            generated_df[col] = 0
    
    # 确保特征列的顺序与训练时一致
    X_to_predict = generated_df[feature_columns].copy()
    
    print(f"预测特征矩阵形状: {X_to_predict.shape}")
    
    # 6. 进行预测
    print("\n开始预测...")
    
    try:
        # 预测类别标签
        y_pred = model.predict(X_to_predict)
        y_pred_proba = model.predict_proba(X_to_predict)
        
        print(f"预测完成!")
        
        # 7. 将预测结果添加到数据中
        generated_df['predicted_score'] = y_pred
        generated_df['score'] = y_pred  # 覆盖原始score列
        
        # 添加预测概率
        n_classes = y_pred_proba.shape[1]
        for i in range(n_classes):
            generated_df[f'prob_class_{i}'] = y_pred_proba[:, i]
        
        # 8. 分析预测结果
        print(f"\n预测结果分析:")
        score_counts = generated_df['score'].value_counts().sort_index()
        for score, count in score_counts.items():
            percentage = count / len(generated_df) * 100
            print(f"  类别 {score}: {count} 条 ({percentage:.1f}%)")
        
        # 9. 保存打标后的数据
        print(f"\n保存打标后的数据...")
        
        # 只保留原始列（不包括predicted_score和prob_class_*）
        original_columns = [col for col in generated_df.columns 
                           if not col.startswith('predicted_') and not col.startswith('prob_class_')]
        labeled_df = generated_df[original_columns]
        
        labeled_df.to_csv(output_file, index=False)
        print(f"打标后的数据已保存到: {output_file}")
        
        # 10. 显示统计信息
        print(f"\n策略 {strategy_name} 打标完成!")
        print(f"总样本数: {len(labeled_df)}")
        
        return labeled_df
        
    except Exception as e:
        print(f"预测过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return None

def label_all_strategies():
    """为所有策略的数据打标"""
    
    # 定义要处理的策略列表
    strategies = [
        'strategy_rx_rssi_1',
        'strategy_rssi_latency',
        'strategy_chload_rx',
        'strategy_rx_tx'
    ]
    
    results = {}
    
    for strategy_name in strategies:
        print(f"\n{'='*60}")
        print(f"处理策略: {strategy_name}")
        print(f"{'='*60}")
        
        # 检查文件是否存在
        data_file = f'./step_data_2/generated_signals_{strategy_name}.csv'
        if os.path.exists(data_file):
            labeled_df = label_generated_signals_for_strategy(strategy_name)
            if labeled_df is not None:
                results[strategy_name] = labeled_df
        else:
            print(f"警告: 策略 {strategy_name} 的数据文件不存在，跳过...")
    
    return results

if __name__ == "__main__":
    label_all_strategies()