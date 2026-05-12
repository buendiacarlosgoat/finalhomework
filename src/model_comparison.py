"""
纽约出租车数据分析 - M3模型对比实验
对比线性回归与随机森林在费用预测任务上的性能
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# 设置字体
plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (12, 6)

# 创建输出目录
output_dir = 'figures'
os.makedirs(output_dir, exist_ok=True)


class LinearRegressionModel:
    """
    线性回归模型 - 从零实现
    """
    
    def __init__(self):
        self.weights = None
        self.bias = None
        self.train_losses = []
        self.val_losses = []
        self.feature_means = None
        self.feature_stds = None
        self.feature_names = None
        
    def _standardize(self, X):
        """标准化特征"""
        return (X - self.feature_means) / self.feature_stds
    
    def _compute_loss(self, y_true, y_pred):
        """计算MSE loss"""
        return np.mean((y_true - y_pred) ** 2)
    
    def fit(self, X_train, y_train, X_val=None, y_val=None, epochs=100, learning_rate=0.01):
        """
        训练模型
        
        Parameters:
        -----------
        X_train, y_train : 训练数据
        X_val, y_val : 验证数据
        epochs : 训练轮数
        learning_rate : 学习率
        """
        # 保存特征名称
        self.feature_names = X_train.columns.tolist() if hasattr(X_train, 'columns') else None
        
        # 转换为numpy
        X_train = X_train.values if hasattr(X_train, 'values') else X_train
        y_train = y_train.values if hasattr(y_train, 'values') else y_train
        
        # 标准化
        self.feature_means = X_train.mean(axis=0)
        self.feature_stds = X_train.std(axis=0)
        self.feature_stds[self.feature_stds == 0] = 1
        
        X_train_scaled = self._standardize(X_train)
        
        # 初始化权重
        n_features = X_train_scaled.shape[1]
        self.weights = np.random.randn(n_features) * 0.01
        self.bias = 0
        
        # 训练
        for epoch in range(epochs):
            # 前向传播
            y_pred = X_train_scaled @ self.weights + self.bias
            
            # 计算训练loss
            train_loss = self._compute_loss(y_train, y_pred)
            self.train_losses.append(train_loss)
            
            # 反向传播
            n_samples = len(y_train)
            dw = (2 / n_samples) * X_train_scaled.T @ (y_pred - y_train)
            db = (2 / n_samples) * np.sum(y_pred - y_train)
            
            # 更新权重
            self.weights -= learning_rate * dw
            self.bias -= learning_rate * db
            
            # 计算验证loss
            if X_val is not None and y_val is not None:
                X_val = X_val.values if hasattr(X_val, 'values') else X_val
                y_val = y_val.values if hasattr(y_val, 'values') else y_val
                X_val_scaled = self._standardize(X_val)
                y_val_pred = X_val_scaled @ self.weights + self.bias
                val_loss = self._compute_loss(y_val, y_val_pred)
                self.val_losses.append(val_loss)
            
            # 打印进度
            if (epoch + 1) % 20 == 0:
                print(f"  Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}", end='')
                if X_val is not None:
                    print(f", Val Loss: {val_loss:.4f}")
                else:
                    print()
        
        return self
    
    def predict(self, X):
        """预测"""
        X = X.values if hasattr(X, 'values') else X
        
        # 检查并补充缺失特征
        if self.feature_names:
            X_df = pd.DataFrame(X, columns=self.feature_names)
            for col in self.feature_names:
                if col not in X_df.columns:
                    X_df[col] = 0
            X = X_df[self.feature_names].values
        
        X_scaled = self._standardize(X)
        return X_scaled @ self.weights + self.bias
    
    def get_weights(self):
        """获取特征权重"""
        if self.feature_names:
            return dict(zip(self.feature_names, np.abs(self.weights)))
        return None


class RandomForestModel:
    """
    随机森林模型 - 简化实现
    使用Bootstrap采样和决策树
    """
    
    class DecisionTree:
        """简化决策树"""
        
        def __init__(self, max_depth=10, min_samples_split=5):
            self.max_depth = max_depth
            self.min_samples_split = min_samples_split
            self.tree = None
            self.feature_indices = None
            
        def _mse_split_score(self, y):
            """计算MSE分裂分数（用于回归）"""
            if len(y) == 0:
                return 0
            return np.var(y)  # 方差作为不纯度度量
        
        def _find_best_split(self, X, y):
            """找到最佳分裂点"""
            best_gain = -1
            best_split = None
            
            n_features = X.shape[1]
            n_samples = len(y)
            
            # 随机选择特征子集
            n_select = max(1, int(np.sqrt(n_features)))
            self.feature_indices = np.random.choice(n_features, n_select, replace=False)
            
            for feature_idx in self.feature_indices:
                values = X[:, feature_idx]
                unique_values = np.unique(values)
                
                for threshold in unique_values:
                    left_mask = values <= threshold
                    right_mask = ~left_mask
                    
                    if np.sum(left_mask) < self.min_samples_split or np.sum(right_mask) < self.min_samples_split:
                        continue
                    
                    # 计算MSE减少量（用于回归）
                    parent_mse = self._mse_split_score(y)
                    left_mse = self._mse_split_score(y[left_mask])
                    right_mse = self._mse_split_score(y[right_mask])
                    
                    # MSE减少量 = 父节点MSE - 加权子节点MSE
                    gain = parent_mse - (np.sum(left_mask) / n_samples) * left_mse - \
                           (np.sum(right_mask) / n_samples) * right_mse
                    
                    if gain > best_gain:
                        best_gain = gain
                        best_split = {
                            'feature_index': feature_idx,
                            'threshold': threshold,
                            'left_mask': left_mask,
                            'right_mask': right_mask,
                            'gain': gain
                        }
            
            return best_split
        
        def _build_tree(self, X, y, depth):
            """递归构建树"""
            # 终止条件
            if depth >= self.max_depth or len(y) < self.min_samples_split:
                return {'leaf': True, 'value': np.mean(y)}
            
            # 找到最佳分裂
            split = self._find_best_split(X, y)
            
            if split is None or split['gain'] <= 0:
                return {'leaf': True, 'value': float(np.mean(y))}
            
            # 递归构建子树
            node = {
                'leaf': False,
                'feature_index': split['feature_index'],
                'threshold': split['threshold']
            }
            
            left_X, left_y = X[split['left_mask']], y[split['left_mask']]
            right_X, right_y = X[split['right_mask']], y[split['right_mask']]
            
            node['left'] = self._build_tree(left_X, left_y, depth + 1)
            node['right'] = self._build_tree(right_X, right_y, depth + 1)
            
            return node
        
        def fit(self, X, y):
            """训练"""
            X = X.values if hasattr(X, 'values') else X
            y = y.values if hasattr(y, 'values') else y
            self.tree = self._build_tree(X, y, 0)
            return self
        
        def _predict_single(self, x, node):
            """预测单个样本"""
            if node['leaf']:
                return node['value']
            
            if x[node['feature_index']] <= node['threshold']:
                return self._predict_single(x, node['left'])
            else:
                return self._predict_single(x, node['right'])
        
        def predict(self, X):
            """批量预测"""
            X = X.values if hasattr(X, 'values') else X
            return np.array([self._predict_single(x, self.tree) for x in X])
    
    def __init__(self, n_estimators=10, max_depth=10, min_samples_split=5):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.trees = []
        self.train_losses = []
        self.val_losses = []
        
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """训练随机森林"""
        X_train = X_train.values if hasattr(X_train, 'values') else X_train
        y_train = y_train.values if hasattr(y_train, 'values') else y_train
        
        n_samples = len(X_train)
        
        for i in range(self.n_estimators):
            # Bootstrap采样
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_boot = X_train[indices]
            y_boot = y_train[indices]
            
            # 训练决策树
            tree = self.DecisionTree(max_depth=self.max_depth, 
                                    min_samples_split=self.min_samples_split)
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
            
            # 计算训练loss
            y_pred = tree.predict(X_train)
            train_loss = np.mean((y_train - y_pred) ** 2)
            self.train_losses.append(train_loss)
            
            # 计算验证loss
            if X_val is not None and y_val is not None:
                X_val = X_val.values if hasattr(X_val, 'values') else X_val
                y_val = y_val.values if hasattr(y_val, 'values') else y_val
                y_val_pred = self.predict(X_val)
                val_loss = np.mean((y_val - y_val_pred) ** 2)
                self.val_losses.append(val_loss)
            
            if (i + 1) % 5 == 0:
                print(f"  树 {i+1}/{self.n_estimators}, Train MSE: {train_loss:.4f}", end='')
                if X_val is not None:
                    print(f", Val MSE: {val_loss:.4f}")
                else:
                    print()
        
        return self
    
    def predict(self, X):
        """预测（集成平均）"""
        X = X.values if hasattr(X, 'values') else X
        predictions = np.array([tree.predict(X) for tree in self.trees])
        return np.mean(predictions, axis=0)


def prepare_features(df, target_col='fare_amount'):
    """准备特征"""
    df = df.copy()
    
    numeric_features = ['trip_distance', 'passenger_count']
    
    if 'tpep_pickup_datetime' in df.columns:
        df['pickup_hour'] = pd.to_datetime(df['tpep_pickup_datetime']).dt.hour
        df['pickup_day_of_week'] = pd.to_datetime(df['tpep_pickup_datetime']).dt.dayofweek
        numeric_features.extend(['pickup_hour', 'pickup_day_of_week'])
    
    if 'tpep_pickup_datetime' in df.columns and 'tpep_dropoff_datetime' in df.columns:
        pickup = pd.to_datetime(df['tpep_pickup_datetime'])
        dropoff = pd.to_datetime(df['tpep_dropoff_datetime'])
        df['trip_duration'] = (dropoff - pickup).dt.total_seconds() / 60
        numeric_features.append('trip_duration')
    
    if 'payment_type' in df.columns:
        df['payment_type'] = df['payment_type'].fillna(1).astype(int)
        numeric_features.append('payment_type')
    
    available_features = [col for col in numeric_features if col in df.columns]
    X = df[available_features].fillna(df[available_features].median())
    y = df[target_col].fillna(df[target_col].median())
    
    return X, y


def calculate_metrics(y_true, y_pred):
    """计算评估指标"""
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }


def plot_loss_curves(linear_losses, rf_losses, save_path):
    """绘制loss曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 线性回归loss曲线
    axes[0].plot(linear_losses, label='Training Loss', color='blue', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('MSE Loss', fontsize=12)
    axes[0].set_title('Linear Regression - Training Loss Curve', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 随机森林loss曲线
    axes[1].plot(rf_losses, label='Training Loss', color='green', linewidth=2)
    axes[1].set_xlabel('Number of Trees', fontsize=12)
    axes[1].set_ylabel('MSE Loss', fontsize=12)
    axes[1].set_title('Random Forest - Training Loss Curve', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Loss curves saved: {save_path}")


def plot_comparison(linear_metrics, rf_metrics, save_path):
    """绘制对比柱状图"""
    metrics_names = ['MSE', 'RMSE', 'MAE']
    linear_values = [linear_metrics[m] for m in metrics_names]
    rf_values = [rf_metrics[m] for m in metrics_names]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, linear_values, width, label='Linear Regression', color='blue', alpha=0.7)
    bars2 = ax.bar(x + width/2, rf_values, width, label='Random Forest', color='green', alpha=0.7)
    
    ax.set_ylabel('Error Value', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=12)
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    
    # 添加数值标签
    for bar, value in zip(bars1, linear_values):
        height = bar.get_height()
        ax.annotate(f'{value:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=10)
    
    for bar, value in zip(bars2, rf_values):
        height = bar.get_height()
        ax.annotate(f'{value:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Comparison chart saved: {save_path}")


def plot_prediction_scatter(y_test, y_pred_linear, y_pred_rf, save_path):
    """绘制预测散点图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 线性回归
    axes[0].scatter(y_test, y_pred_linear, alpha=0.5, color='blue')
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
    axes[0].set_xlabel('Actual Fare ($)', fontsize=12)
    axes[0].set_ylabel('Predicted Fare ($)', fontsize=12)
    axes[0].set_title('Linear Regression - Prediction vs Actual', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    
    # 随机森林
    axes[1].scatter(y_test, y_pred_rf, alpha=0.5, color='green')
    axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
    axes[1].set_xlabel('Actual Fare ($)', fontsize=12)
    axes[1].set_ylabel('Predicted Fare ($)', fontsize=12)
    axes[1].set_title('Random Forest - Prediction vs Actual', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Prediction scatter plot saved: {save_path}")


def plot_residuals(y_test, y_pred_linear, y_pred_rf, save_path):
    """绘制残差图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    residuals_linear = y_test - y_pred_linear
    residuals_rf = y_test - y_pred_rf
    
    # 线性回归残差
    axes[0].scatter(y_pred_linear, residuals_linear, alpha=0.5, color='blue')
    axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[0].set_xlabel('Predicted Fare ($)', fontsize=12)
    axes[0].set_ylabel('Residual', fontsize=12)
    axes[0].set_title('Linear Regression - Residual Plot', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    
    # 随机森林残差
    axes[1].scatter(y_pred_rf, residuals_rf, alpha=0.5, color='green')
    axes[1].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Predicted Fare ($)', fontsize=12)
    axes[1].set_ylabel('Residual', fontsize=12)
    axes[1].set_title('Random Forest - Residual Plot', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Residual plots saved: {save_path}")


def run_experiment():
    """运行对比实验"""
    print("=" * 70)
    print("纽约出租车数据 - M3模型对比实验")
    print("Linear Regression vs Random Forest")
    print("=" * 70)
    
    # 生成模拟数据
    print("\n[INFO] Generating simulation data...")
    np.random.seed(42)
    n_samples = 2000
    
    data = {
        'tpep_pickup_datetime': pd.date_range('2023-01-01', periods=n_samples, freq='h'),
        'tpep_dropoff_datetime': pd.date_range('2023-01-01', periods=n_samples, freq='h') + 
                                pd.to_timedelta(np.random.randint(5, 60, n_samples), unit='m'),
        'passenger_count': np.random.randint(1, 5, n_samples),
        'trip_distance': np.random.lognormal(mean=1, sigma=0.5, size=n_samples),
        'fare_amount': 2.5 + 2.0 * np.random.lognormal(mean=1, sigma=0.5, size=n_samples) + 
                       np.random.randn(n_samples) * 2,
        'payment_type': np.random.choice([1, 2, 3], n_samples, p=[0.6, 0.35, 0.05])
    }
    
    df = pd.DataFrame(data)
    
    # 准备特征
    print("[INFO] Preparing features...")
    X, y = prepare_features(df)
    
    # 划分训练/测试集（8:2）
    print("[INFO] Splitting data (80% train, 20% test)...")
    split_idx = int(len(X) * 0.8)
    indices = np.random.permutation(len(X))
    
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]
    
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    
    print(f"  Training samples: {len(X_train)}")
    print(f"  Testing samples: {len(X_test)}")
    
    # 进一步划分训练/验证集（8:2）
    val_split_idx = int(len(X_train) * 0.8)
    train_indices = np.random.permutation(len(X_train))
    
    final_train_idx = train_indices[:val_split_idx]
    val_idx = train_indices[val_split_idx:]
    
    X_final_train = X_train.iloc[final_train_idx]
    X_val = X_train.iloc[val_idx]
    y_final_train = y_train.iloc[final_train_idx]
    y_val = y_train.iloc[val_idx]
    
    print(f"  Final training: {len(X_final_train)}, Validation: {len(X_val)}")
    
    # 训练线性回归模型
    print("\n" + "-" * 70)
    print("1. Training Linear Regression Model")
    print("-" * 70)
    
    linear_model = LinearRegressionModel()
    linear_model.fit(X_final_train, y_final_train, X_val, y_val, epochs=100, learning_rate=0.01)
    
    # 预测
    y_pred_linear_train = linear_model.predict(X_final_train)
    y_pred_linear_test = linear_model.predict(X_test)
    
    # 计算指标
    linear_train_metrics = calculate_metrics(y_final_train, y_pred_linear_train)
    linear_test_metrics = calculate_metrics(y_test, y_pred_linear_test)
    
    print("\nLinear Regression Results:")
    print(f"  Training Set:")
    print(f"    MSE:  {linear_train_metrics['MSE']:.4f}")
    print(f"    RMSE: {linear_train_metrics['RMSE']:.4f}")
    print(f"    MAE:  {linear_train_metrics['MAE']:.4f}")
    print(f"    R2:   {linear_train_metrics['R2']:.4f}")
    print(f"  Test Set:")
    print(f"    MSE:  {linear_test_metrics['MSE']:.4f}")
    print(f"    RMSE: {linear_test_metrics['RMSE']:.4f}")
    print(f"    MAE:  {linear_test_metrics['MAE']:.4f}")
    print(f"    R2:   {linear_test_metrics['R2']:.4f}")
    
    # 训练随机森林模型
    print("\n" + "-" * 70)
    print("2. Training Random Forest Model")
    print("-" * 70)
    
    rf_model = RandomForestModel(n_estimators=20, max_depth=10, min_samples_split=5)
    rf_model.fit(X_final_train, y_final_train, X_val, y_val)
    
    # 预测
    y_pred_rf_train = rf_model.predict(X_final_train)
    y_pred_rf_test = rf_model.predict(X_test)
    
    # 计算指标
    rf_train_metrics = calculate_metrics(y_final_train, y_pred_rf_train)
    rf_test_metrics = calculate_metrics(y_test, y_pred_rf_test)
    
    print("\nRandom Forest Results:")
    print(f"  Training Set:")
    print(f"    MSE:  {rf_train_metrics['MSE']:.4f}")
    print(f"    RMSE: {rf_train_metrics['RMSE']:.4f}")
    print(f"    MAE:  {rf_train_metrics['MAE']:.4f}")
    print(f"    R2:   {rf_train_metrics['R2']:.4f}")
    print(f"  Test Set:")
    print(f"    MSE:  {rf_test_metrics['MSE']:.4f}")
    print(f"    RMSE: {rf_test_metrics['RMSE']:.4f}")
    print(f"    MAE:  {rf_test_metrics['MAE']:.4f}")
    print(f"    R2:   {rf_test_metrics['R2']:.4f}")
    
    # 生成图表
    print("\n" + "-" * 70)
    print("3. Generating Visualization Charts")
    print("-" * 70)
    
    # Loss曲线
    plot_loss_curves(
        linear_model.train_losses,
        rf_model.train_losses,
        os.path.join(output_dir, 'loss_curves.png')
    )
    
    # 对比柱状图
    plot_comparison(
        linear_test_metrics,
        rf_test_metrics,
        os.path.join(output_dir, 'model_comparison.png')
    )
    
    # 预测散点图
    plot_prediction_scatter(
        y_test.values,
        y_pred_linear_test,
        y_pred_rf_test,
        os.path.join(output_dir, 'prediction_scatter.png')
    )
    
    # 残差图
    plot_residuals(
        y_test.values,
        y_pred_linear_test,
        y_pred_rf_test,
        os.path.join(output_dir, 'residual_plots.png')
    )
    
    # 分析总结
    print("\n" + "=" * 70)
    print("4. Comparative Analysis Summary")
    print("=" * 70)
    
    print("\n[Model Performance on Test Set]")
    print(f"{'Metric':<15} {'Linear Regression':<20} {'Random Forest':<20} {'Winner':<15}")
    print("-" * 70)
    
    metrics_to_compare = ['MSE', 'RMSE', 'MAE', 'R2']
    for metric in metrics_to_compare:
        linear_val = linear_test_metrics[metric]
        rf_val = rf_test_metrics[metric]
        
        if metric == 'R2':
            winner = 'Random Forest' if rf_val > linear_val else 'Linear Regression'
        else:
            winner = 'Random Forest' if rf_val < linear_val else 'Linear Regression'
        
        print(f"{metric:<15} {linear_val:<20.4f} {rf_val:<20.4f} {winner:<15}")
    
    print("\n[Analysis]")
    print("\nLinear Regression Advantages:")
    print("  1. Fast training speed - closed-form solution or few iterations")
    print("  2. Interpretable - clear feature weights and coefficients")
    print("  3. Low variance - stable predictions across different data")
    print("  4. Works well with linearly separable data")
    
    print("\nLinear Regression Disadvantages:")
    print("  1. Limited expressiveness - cannot capture complex non-linear patterns")
    print("  2. Assumption of linear relationships between features and target")
    print("  3. Sensitive to outliers and multicollinearity")
    
    print("\nRandom Forest Advantages:")
    print("  1. High accuracy - captures complex non-linear relationships")
    print("  2. Robust to overfitting - ensemble of trees with regularization")
    print("  3. Handles missing values and outliers well")
    print("  4. Feature importance ranking - identifies key predictive features")
    
    print("\nRandom Forest Disadvantages:")
    print("  1. Slower training - ensemble of multiple decision trees")
    print("  2. Less interpretable - complex ensemble structure")
    print("  3. Higher computational cost and memory usage")
    print("  4. May overfit if not properly regularized")
    
    print("\n[Recommendation]")
    if rf_test_metrics['MAE'] < linear_test_metrics['MAE']:
        print("For this taxi fare prediction task, Random Forest is recommended")
        print("due to its ability to capture complex patterns in the data.")
    else:
        print("For this taxi fare prediction task, Linear Regression may be preferred")
        print("if interpretability and training speed are priorities.")
    
    print("\n" + "=" * 70)
    print("Experiment completed successfully!")
    print("=" * 70)
    
    return {
        'linear': linear_test_metrics,
        'rf': rf_test_metrics,
        'linear_model': linear_model,
        'rf_model': rf_model
    }


if __name__ == '__main__':
    results = run_experiment()
