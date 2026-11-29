import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier
import warnings
import os
from sklearn.utils import compute_class_weight
from tqdm import tqdm
import copy
import joblib

# === 路径配置：自动定位项目根目录 ===
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
# 原始大文件（需手动放置）
CONNECT_DATA_PATH = os.path.join(PROJECT_ROOT, 'connect_data.csv')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

# 内置信征均值字典（仅使用_mean特征）
FEATURE_MEANS = {
    'avg beacon rssi_mean': -46.536311610093776,
    'cca_20M_mean': -62.03300095589751,
    'ccs_cs_min_thred_mean': -82.00001874308849,
    'chload self_mean': 69.6251232358068,
    'chload_mean': 280.85629549103766,
    'cwmax_mean': 7.862748736403451,
    'cwmin_mean': 3.6397984493218125,
    'diff rx bytes_mean': 240842.1790939591,
    'diff rx packets_mean': 265.27231583353637,
    'diff tx bytes_mean': 65927.97856040584,
    'diff tx packets_mean': 99.60236912638464,
    'diff tx ppdu cnt_mean': 59.39096895519777,
    'diff tx ppdu retry cnt_mean': 14.023690014307222,
    'noise_mean': -83.14625481853565,
    'per_mean': 21.57428635690589,
    'rx bw_mean': 0.6946376023841209,
    'rx mcs_mean': 5.734371700435465,
    'rx nss_mean': 0.6909951955216513,
    'rx phyrate_mean': 301954.24356018717,
    'total_latency_50_percent_mean': 7.535839284263927,
    'total_latency_95_percent_mean': 17.894036574013334,
    'total_latency_99_percent_mean': 23.16253006703778,
    'tx bw_mean': 1.5561168069274456,
    'tx mcs_mean': 8.653396560018493,
    'tx nss_mean': 1.3780443461473582,
    'tx phyrate_mean': 272317.4242623033,
    'txtime 1-5ms_mean': 0.10806104542813678,
    'txtime 13-17ms_mean': 0.0060918095739631965,
    'txtime 17-21ms_mean': 0.003953284288089117,
    'txtime 5-9ms_mean': 0.01941745271410211,
    'txtime 9-13ms_mean': 0.009751752397110623,
    'txtime >21ms_mean': 0.012352322082217497,
    'txtime less than 1ms_mean': 0.79725323369087,
    'txtime_latency_50_percent_mean': 0.21709432146895832,
    'txtime_latency_95_percent_mean': 3.0238736965743884,
    'txtime_latency_99_percent_mean': 3.949370544611675,
    'uldelay 100-500ms_mean': 0.0025296703274195506,
    'uldelay 1300-1700ms_mean': 0.00019485058063074476,
    'uldelay 1700-2100ms_mean': 0.0015949716421333395,
    'uldelay 500-900ms_mean': 0.0005405668623430907,
    'uldelay 900-1300ms_mean': 0.00028053449285050084,
    'uldelay >2100ms_mean': 4.803536235695587e-07,
    'uldelay less than 100ms_mean': 0.951967242049423
}

class BoostInForGBDT:
    """
    BoostIn (TracIn的GBDT适配版) 影响估计实现
    """
    
    def __init__(self, model, X_train, y_train, learning_rate=0.04, reg_lambda=1.0):
        """
        初始化BoostIn计算器
        """
        self.model = model
        self.X_train = X_train
        self.y_train = y_train
        self.n_train = len(X_train)
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        
        # 验证模型类型
        if not hasattr(self.model, 'predict'):
            raise ValueError("模型必须支持predict方法")
        
        # 重要：确保X_train保持为DataFrame（有特征名）
        if isinstance(self.X_train, pd.DataFrame):
            print(f"X_train保持为DataFrame，特征数量: {self.X_train.shape[1]}")
            self.X_train_df = self.X_train  # 保留DataFrame版本
            self.X_train_array = self.X_train.values  # 也保留数组版本
        else:
            # 如果是数组，转换为DataFrame（需要特征名）
            print("警告: X_train是数组，将尝试转换为DataFrame")
            # 创建虚拟特征名
            feature_names = [f'feature_{i}' for i in range(self.X_train.shape[1])]
            self.X_train_df = pd.DataFrame(self.X_train, columns=feature_names)
            self.X_train_array = self.X_train
        
        # 获取模型结构信息
        self.trees = []
        self._extract_tree_info()
        
        # 预计算训练样本在每棵树中的叶节点索引
        self._precompute_leaf_indices()
        
        # 验证叶节点索引的形状
        if hasattr(self, 'leaf_indices'):
            expected_shape = (self.n_train, self.n_trees)
            if self.leaf_indices.shape != expected_shape:
                print(f"警告: 叶节点索引形状 {self.leaf_indices.shape} 与预期 {expected_shape} 不匹配")
    
    def _extract_tree_info(self):
        """从XGBoost模型中提取树结构信息"""
        try:
            booster = self.model.get_booster()
            
            # 获取实际用于预测的树数量
            tree_dump = booster.get_dump()
            actual_trees = len(tree_dump)
            
            # 或者从best_iteration获取（如果有提前停止）
            best_iteration = getattr(self.model, 'best_iteration', None)
            if best_iteration is not None:
                self.n_trees = best_iteration + 1  # +1 因为从0开始
            else:
                # 如果没有best_iteration，使用实际dump的树数量
                self.n_trees = actual_trees
            
            print(f"从模型中提取了 {self.n_trees} 棵树的信息（实际dump的树：{actual_trees}）")
            
            self.trees = []
            for t in range(self.n_trees):
                tree_info = {
                    'index': t, 
                    'learning_rate': self.learning_rate,
                    'num_leaves': 10  # 简化假设
                }
                self.trees.append(tree_info)
                
        except Exception as e:
            print(f"提取树信息失败: {e}")
            # 使用默认值
            self.n_trees = 500  # 根据训练时设置的n_estimators
            self.trees = [{'index': i, 'learning_rate': self.learning_rate} 
                        for i in range(self.n_trees)]
            print(f"使用默认树的数量: {self.n_trees}")
    
    def _precompute_leaf_indices(self):
        """预计算训练样本的叶节点索引"""
        print("预计算训练样本的叶节点索引...")
        
        try:
            # 重要：使用DataFrame版本（有特征名）
            print(f"使用DataFrame计算叶节点索引，形状: {self.X_train_df.shape}")
            
            # 使用apply方法（需要特征名）
            leaf_indices = self.model.apply(self.X_train_df)
            
            # 确保得到正确形状的数组 (n_samples, n_trees)
            if leaf_indices.ndim > 2:
                leaf_indices = leaf_indices.reshape(leaf_indices.shape[0], -1)
            
            self.leaf_indices = leaf_indices
            
            # 重要：根据实际叶节点索引修正树的数量
            actual_n_trees = self.leaf_indices.shape[1]
            if actual_n_trees != self.n_trees:
                print(f"修正树的数量：从 {self.n_trees} 修正为 {actual_n_trees}")
                self.n_trees = actual_n_trees
                # 更新trees列表
                self.trees = [{'index': i, 'learning_rate': self.learning_rate} 
                            for i in range(self.n_trees)]
            
            print(f"成功预计算叶节点索引，形状: {self.leaf_indices.shape}, 树数量: {self.n_trees}")
            
        except Exception as e:
            print(f"警告: 使用apply方法失败: {e}")
            print("尝试使用predict方法获取叶节点索引...")
            
            try:
                # 方法2：使用predict方法并设置pred_leaf=True
                import xgboost as xgb
                booster = self.model.get_booster()
                
                # 使用DataFrame创建DMatrix（会保留特征名）
                dmatrix = xgb.DMatrix(self.X_train_df)
                
                # 获取叶节点索引
                leaf_indices = booster.predict(dmatrix, pred_leaf=True)
                
                # 确保形状正确
                if leaf_indices.ndim > 2:
                    leaf_indices = leaf_indices.reshape(leaf_indices.shape[0], -1)
                
                self.leaf_indices = leaf_indices.astype(int)
                
                # 重要：根据实际叶节点索引修正树的数量
                actual_n_trees = self.leaf_indices.shape[1]
                if actual_n_trees != self.n_trees:
                    print(f"修正树的数量：从 {self.n_trees} 修正为 {actual_n_trees}")
                    self.n_trees = actual_n_trees
                    # 更新trees列表
                    self.trees = [{'index': i, 'learning_rate': self.learning_rate} 
                                for i in range(self.n_trees)]
                
                print(f"使用predict方法成功，叶节点索引形状: {self.leaf_indices.shape}, 树数量: {self.n_trees}")
                    
            except Exception as e2:
                print(f"警告: 所有方法都失败: {e2}")
                print("使用简化的叶节点索引计算方法")
                
                # 简化的替代方法
                n_samples = len(self.X_train)
                # 创建一个简单的模拟索引，使用当前的self.n_trees
                self.leaf_indices = np.random.randint(0, 10, (n_samples, self.n_trees))
                print(f"使用简化方法，形状: {self.leaf_indices.shape}, 树数量: {self.n_trees}")
    
    def _get_leaf_value_gradient(self, tree_idx, leaf_idx, sample_idx):
        """计算叶节点值梯度 (简化版本)"""
        leaf_samples = 10  # 简化假设
        grad = 1.0 / (leaf_samples + self.reg_lambda)
        return grad
    
    def compute_influence_on_target(self, target_idx, target_type='proponent'):
        """计算所有训练样本对目标样本的影响值"""
        print(f"计算样本 {target_idx} 的影响值...")
        
        target_leaf_indices = self.leaf_indices[target_idx]
        influences = np.zeros(self.n_train)
        
        for i in tqdm(range(self.n_train), desc="计算训练样本影响"):
            influence_sum = 0.0
            train_leaf_indices = self.leaf_indices[i]
            
            for t in range(self.n_trees):
                if target_leaf_indices[t] == train_leaf_indices[t]:
                    leaf_grad = self._get_leaf_value_gradient(t, train_leaf_indices[t], i)
                    target_loss_grad = 1.0  # 简化假设
                    tree_influence = target_loss_grad * self.learning_rate * leaf_grad
                    influence_sum += tree_influence
            
            influences[i] = influence_sum
        
        return influences if target_type == 'proponent' else -influences
    
    def compute_influence_on_subset(self, target_indices):
        """计算对目标样本子集的影响值 (聚合)"""
        print(f"计算对 {len(target_indices)} 个目标样本的影响值...")
        
        total_influences = np.zeros(self.n_train)
        
        for idx in tqdm(target_indices, desc="处理目标样本"):
            influences = self.compute_influence_on_target(idx, 'proponent')
            total_influences += influences
        
        return total_influences

class CFG:
    data_path3d = CONNECT_DATA_PATH
    random_state = 42
    test_size = 0.2
    val_size = 0.25
    results_dir = RESULTS_DIR
    min_samples_per_class = 5
    min_total_samples = 100
    
    # 阈值参数范围 - 四种采样方法
    strategy_params = {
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
    
    os.makedirs(results_dir, exist_ok=True)

def load_generated_data(strategy_name):
    """加载指定策略的生成数据"""
    generated_data_path = os.path.join(DATA_DIR, 'step_data_3', f'generated_signals_{strategy_name}_labeled.csv')
    
    if not os.path.exists(generated_data_path):
        print(f"警告: 生成的数据文件 {generated_data_path} 不存在")
        return None
    
    print(f"正在加载生成的数据: {generated_data_path}")
    generated_df = pd.read_csv(generated_data_path)
    
    print(f"生成数据形状: {generated_df.shape}")
    
    # 添加标识列，标记为生成数据
    generated_df['is_generated'] = 1
    generated_df['strategy'] = strategy_name
    
    return generated_df

def add_generated_data_to_train(X_train, y_train, generated_df):
    """将生成数据添加到训练集中"""
    if generated_df is None or len(generated_df) == 0:
        print("没有生成数据可添加")
        return X_train, y_train
    
    print(f"将 {len(generated_df)} 条生成数据添加到训练集中")
    
    # 确保生成数据有正确的列顺序
    X_columns = X_train.columns.tolist()
    
    # 从生成数据中提取特征和标签
    X_generated = generated_df[X_columns].copy()
    y_generated = generated_df['score'].values
    
    # 合并数据
    X_combined = pd.concat([X_train, X_generated], ignore_index=True)
    y_combined = np.concatenate([y_train, y_generated])
    
    print(f"添加后训练集大小: {len(X_combined)}")
    
    return X_combined, y_combined

def identify_exact_generated_sample_for_strategy(data, strategy_name, value1, value2, 
                                                feature1_name, feature2_name):
    """根据策略精确识别生成的数据样本"""
    condition = (data[feature1_name] == value1) & (data[feature2_name] == value2)
    
    # 只筛选生成的数据
    if 'is_generated' in data.columns:
        condition = condition & (data['is_generated'] == 1)
    
    # 如果是特定策略，还需要检查策略标识
    if 'strategy' in data.columns:
        condition = condition & (data['strategy'] == strategy_name)
    
    sample_indices = np.where(condition)[0]
    
    if len(sample_indices) > 0:
        # 进一步验证：检查其他特征是否与均值匹配
        verified_indices = []
        for idx in sample_indices:
            if is_generated_sample_valid(data.iloc[idx]):
                verified_indices.append(idx)
        
        if len(verified_indices) > 0:
            target_idx = verified_indices[0]
            print(f"精确识别生成样本: {feature1_name}={value1}, {feature2_name}={value2}, "
                  f"找到 {len(sample_indices)} 个样本，{len(verified_indices)} 个通过验证，选择索引 {target_idx}")
            return target_idx
    
    print(f"精确识别生成样本: {feature1_name}={value1}, {feature2_name}={value2}, 未找到符合条件的验证样本")
    return None

def is_generated_sample_valid(sample):
    """验证生成数据样本是否符合预期：其他特征等于均值"""
    tolerance = 1e-6  # 允许的误差范围
    
    for feature, mean_value in FEATURE_MEANS.items():
        # 跳过我们明确设置的特征
        if feature in ['avg beacon rssi_mean', 'diff rx bytes_mean', 
                      'total_latency_50_percent_mean', 'chload_mean', 
                      'diff tx bytes_mean']:
            continue
        
        # 检查特征是否存在
        if feature in sample.index:
            actual_value = sample[feature]
            if abs(actual_value - mean_value) > tolerance:
                return False
    
    return True

def analyze_generated_sample_influence(strategy_name, param_ranges, 
                                       X_tr_full, y_tr_full, X_te,
                                       model):
    """
    分析生成数据样本的影响（不重训练，使用已训练模型）
    
    参数:
    strategy_name: 策略名称
    param_ranges: 参数范围字典
    X_tr_full: 完整训练集原始特征（用于识别样本）
    y_tr_full: 完整训练集标签
    X_te: 测试集
    model: 已训练好的模型
    """
    
    # 创建结果目录和文件
    results_dir = f'{CFG.results_dir}/{strategy_name}'
    os.makedirs(results_dir, exist_ok=True)
    
    results_filename = f'{results_dir}/generated_sample_influence_results.csv'
    
    # 定义结果文件表头
    results_header = ['strategy', 'feature1', 'feature2', 'target_idx', 
                      'target_true_label', 'target_pred_label',
                      'influence_mean', 'influence_std', 'top10_mean', 'top10_std',
                      'bottom10_mean', 'bottom10_std', 'n_samples_found']
    
    # 写入表头
    with open(results_filename, 'w') as f:
        f.write(','.join(results_header) + '\n')
    
    # 创建训练集的DataFrame（包含特征和标签）
    train_full_df = X_tr_full.copy()
    train_full_df['score'] = y_tr_full
    
    # 3. 创建BoostIn计算器（使用已训练模型）
    print("创建BoostIn计算器...")
    # 传入完整的DataFrame（包含所有列）
    boostin = BoostInForGBDT(
        model=model,
        X_train=X_tr_full,  # 传入DataFrame，不是.values
        y_train=y_tr_full,
        learning_rate=0.04
    )
    
    # 4. 根据策略确定特征和参数值
    if strategy_name == 'strategy_rx_rssi_1':
        feature1_name = 'avg beacon rssi_mean'
        feature2_name = 'diff rx bytes_mean'
        feature1_values = param_ranges['rssi']
        feature2_values = param_ranges['rx']
    elif strategy_name == 'strategy_rssi_latency':
        feature1_name = 'avg beacon rssi_mean'
        feature2_name = 'total_latency_50_percent_mean'
        feature1_values = param_ranges['rssi']
        feature2_values = param_ranges['latency']
    elif strategy_name == 'strategy_chload_rx':
        feature1_name = 'chload_mean'
        feature2_name = 'diff rx bytes_mean'
        feature1_values = param_ranges['chload']
        feature2_values = param_ranges['rx']
    elif strategy_name == 'strategy_rx_tx':
        feature1_name = 'diff rx bytes_mean'
        feature2_name = 'diff tx bytes_mean'
        feature1_values = param_ranges['rx']
        feature2_values = param_ranges['tx']
    else:
        raise ValueError(f"未知策略: {strategy_name}")
    
    # 检查参数范围是否已定义
    if len(feature1_values) == 0 or len(feature2_values) == 0:
        print(f"警告: 策略 {strategy_name} 的参数范围未完全定义，跳过分析")
        return
    
    # 5. 处理参数组合
    for value1 in feature1_values:
        for value2 in feature2_values:
            print(f"\n{'='*60}")
            print(f"分析策略 {strategy_name}: {feature1_name}={value1}, {feature2_name}={value2}")
            print(f"{'='*60}")
            
            try:
                # 精确识别生成数据样本
                target_idx = identify_exact_generated_sample_for_strategy(
                    train_full_df, strategy_name, value1, value2, 
                    feature1_name, feature2_name
                )
                
                if target_idx is None:
                    print(f"警告: 未找到满足条件的生成样本，跳过此参数组合")
                    # 保存空结果
                    with open(results_filename, 'a') as f:
                        f.write(f"{strategy_name},{value1},{value2},-1,-1,-1,-1,-1,-1,-1,-1,-1,0\n")
                    continue
                
                print(f"找到目标样本索引: {target_idx}")
                
                # 获取目标样本的真实标签
                target_true_label = y_tr_full[target_idx]
                
                # 获取目标样本
                if isinstance(X_tr_full, pd.DataFrame):
                    target_sample = X_tr_full.iloc[target_idx:target_idx+1]
                else:
                    target_sample = X_tr_full[target_idx:target_idx+1]
                
                # 预测目标样本
                target_pred_label = model.predict(target_sample)[0]
                target_pred_proba = model.predict_proba(target_sample)[0]
                
                print(f"目标样本真实标签: {target_true_label}, 预测标签: {target_pred_label}")
                print(f"预测概率: {target_pred_proba}")
                
                # 计算影响值（对单个目标样本）
                print(f"计算影响值（对目标样本 {target_idx}）...")
                influences = boostin.compute_influence_on_target(target_idx, 'proponent')
                
                # 分析影响值分布
                # 计算总体统计
                influence_mean = np.mean(influences)
                influence_std = np.std(influences)
                
                # 计算前10%和后10%的影响值统计
                top_percentile = 10
                bottom_percentile = 10
                
                n_top = max(1, int(len(influences) * top_percentile / 100))
                n_bottom = max(1, int(len(influences) * bottom_percentile / 100))
                
                top_indices = np.argsort(influences)[-n_top:]
                bottom_indices = np.argsort(influences)[:n_bottom]
                
                top_influences = influences[top_indices]
                bottom_influences = influences[bottom_indices]
                
                top_mean = np.mean(top_influences)
                top_std = np.std(top_influences)
                bottom_mean = np.mean(bottom_influences)
                bottom_std = np.std(bottom_influences)
                
                print(f"影响值总体统计: 均值={influence_mean:.4f}, 标准差={influence_std:.4f}")
                print(f"最高影响样本 ({top_percentile}%): 平均影响={top_mean:.4f}, 标准差={top_std:.4f}")
                print(f"最低影响样本 ({bottom_percentile}%): 平均影响={bottom_mean:.4f}, 标准差={bottom_std:.4f}")
                
                # 获取总样本数（找到的样本数）
                condition = (train_full_df[feature1_name] == value1) & \
                            (train_full_df[feature2_name] == value2)
                
                if 'is_generated' in train_full_df.columns:
                    condition = condition & (train_full_df['is_generated'] == 1)
                
                if 'strategy' in train_full_df.columns:
                    condition = condition & (train_full_df['strategy'] == strategy_name)
                
                n_samples_found = np.sum(condition)
                
                # 保存结果
                with open(results_filename, 'a') as f:
                    f.write(f"{strategy_name},{value1},{value2},{target_idx},{target_true_label},{target_pred_label},"
                            f"{influence_mean:.6f},{influence_std:.6f},{top_mean:.6f},{top_std:.6f},"
                            f"{bottom_mean:.6f},{bottom_std:.6f},{n_samples_found}\n")
                
                print(f"已保存结果到: {results_filename}")
                
            except KeyError as e:
                print(f"错误: 缺少特征 {str(e)}, 跳过此参数组合")
                with open(results_filename, 'a') as f:
                    f.write(f"{strategy_name},{value1},{value2},-1,-1,-1,-1,-1,-1,-1,-1,-1,0\n")
                continue
            except Exception as e:
                print(f"错误: {e}, 跳过此参数组合")
                import traceback
                traceback.print_exc()
                with open(results_filename, 'a') as f:
                    f.write(f"{strategy_name},{value1},{value2},-1,-1,-1,-1,-1,-1,-1,-1,-1,0\n")
                continue
    
    print(f"\n策略 {strategy_name} 分析完成！结果保存在: {results_filename}")

def main_boostin_single_sample():
    """主函数：使用BoostIn分析四种策略的生成数据样本影响"""
    warnings.filterwarnings('ignore')
    
    # 1. 读取原始数据
    print("读取原始数据...")
    df = pd.read_csv(CFG.data_path3d)
    
    print(f"原始数据集形状: {df.shape}")
    print(f"特征数量: {len(df.columns) - 1}")
    
    # 2. 分离标签
    y = df['score'].values
    
    # 3. 分离特征
    X = df.drop(columns=['score'], errors='ignore').copy()
    
    print(f"原始特征列: {list(X.columns)[:10]}...")
    
    # 4. 划分训练集和测试集（原始数据）
    print("\n划分训练集和测试集（原始数据）...")
    X_tr_original, X_te, y_tr_original, y_te = train_test_split(
        X, y, test_size=CFG.test_size, random_state=CFG.random_state, stratify=y
    )
    
    print(f"原始训练集大小: {len(X_tr_original)}")
    print(f"测试集大小: {len(X_te)}")
    
    # 5. 划分验证集（用于训练模型）
    print("\n划分验证集...")
    X_tr_split, X_va, y_tr_split, y_va = train_test_split(
        X_tr_original, y_tr_original, 
        test_size=CFG.val_size, 
        random_state=CFG.random_state, 
        stratify=y_tr_original
    )
    
    print(f"训练集大小: {len(X_tr_split)}")
    print(f"验证集大小: {len(X_va)}")
    
    # 6. 类别权重
    classes = np.unique(y_tr_split)
    class_weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_tr_split)
    class_weight_dict = dict(zip(classes, class_weights))
    print(f"类别权重: {class_weight_dict}")
    
    # 7. 训练XGBoost模型（只训练一次，不使用生成数据）
    print("\n训练XGBoost模型（只训练一次，不使用生成数据）...")
    xgb = XGBClassifier(
        n_estimators=500,
        learning_rate=0.04,
        max_depth=8, subsample=0.9, colsample_bytree=0.8,
        min_child_weight=5,
        max_delta_step=1,
        reg_alpha=0.5, reg_lambda=1.0,
        tree_method='hist',
        objective='multi:softprob',
        num_class=3,
        use_label_encoder=False,
        n_jobs=-1, random_state=CFG.random_state,
        early_stopping_rounds=50,
        enable_categorical=False,
        missing=np.nan,
        eval_metric='mlogloss',
        gamma=0.1,
        max_bin=256,
        verbosity=0
    )
    
    sample_weights = np.array([class_weight_dict[c] for c in y_tr_split])
    
    xgb.fit(
        X_tr_split, y_tr_split,
        sample_weight=sample_weights,
        eval_set=[(X_va, y_va)],
        verbose=100
    )
    
    # 8. 验证集和测试集评估
    y_pred_val = xgb.predict(X_va)
    val_acc = np.mean(y_va == y_pred_val)
    print(f"验证集准确率: {val_acc:.4f}")
    
    y_pred_te = xgb.predict(X_te)
    test_acc = np.mean(y_te == y_pred_te)
    print(f"测试集准确率: {test_acc:.4f}")
    
    # 获取实际使用的树数量
    actual_boosting_rounds = xgb.best_iteration + 1 if xgb.best_iteration else xgb.n_estimators
    print(f"实际使用的树数量: {actual_boosting_rounds}")
    
    # 9. 保存训练好的模型和特征列名
    model_save_path = f'{CFG.results_dir}/trained_xgb_model.joblib'
    joblib.dump(xgb, model_save_path)
    print(f"模型已保存到: {model_save_path}")
    
    feature_columns_save_path = f'{CFG.results_dir}/feature_columns.joblib'
    joblib.dump(list(X_tr_split.columns), feature_columns_save_path)
    print(f"特征列名已保存到: {feature_columns_save_path}")
    
    # 10. 依次分析四种策略
    strategies = [
        ('strategy_rx_rssi_1', CFG.strategy_params['strategy_rx_rssi_1']),
        ('strategy_rssi_latency', CFG.strategy_params['strategy_rssi_latency']),
        ('strategy_chload_rx', CFG.strategy_params['strategy_chload_rx']),
        ('strategy_rx_tx', CFG.strategy_params['strategy_rx_tx'])
    ]
    
    for strategy_name, param_ranges in strategies:
        print(f"\n{'='*60}")
        print(f"开始分析策略: {strategy_name}")
        print(f"{'='*60}")
        
        # 检查参数范围是否已定义
        if all(len(v) == 0 for v in param_ranges.values()):
            print(f"警告: 策略 {strategy_name} 的参数范围未定义，跳过...")
            continue
        
        # 加载该策略的生成数据
        generated_df = load_generated_data(strategy_name)
        
        if generated_df is None or len(generated_df) == 0:
            print(f"警告: 策略 {strategy_name} 没有生成数据，跳过...")
            continue
        
        # 将生成数据添加到训练集中用于分析
        X_tr_full = pd.concat([X_tr_original, generated_df.drop(columns=['score', 'is_generated', 'strategy'], errors='ignore')], 
                             ignore_index=True)
        y_tr_full = np.concatenate([y_tr_original, generated_df['score'].values])
        
        print(f"添加生成数据后训练集大小: {len(X_tr_full)}")
        
        # 运行BoostIn分析
        analyze_generated_sample_influence(
            strategy_name, param_ranges,
            X_tr_full, y_tr_full, X_te,
            xgb
        )
    
    print("\n所有策略分析完成！")
    print(f"结果保存在: {CFG.results_dir}")
    
    return xgb, X_tr_split.columns

if __name__ == '__main__':
    main_boostin_single_sample()