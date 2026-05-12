"""
纽约出租车数据分析 - M3大模型预测模块（简化版）
使用纯Python和NumPy实现预测分析，无需外部机器学习库
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


class M3TaxiPredictor:
    """
    M3大模型预测器 - 简化版
    使用线性回归和统计方法进行预测
    """
    
    def __init__(self, model_type='linear'):
        """
        初始化预测器
        
        Parameters:
        -----------
        model_type : str
            模型类型：'linear'（线性回归）
        """
        self.model_type = model_type
        self.coefficients = None
        self.intercept = None
        self.feature_columns = None
        self.target_column = None
        self.is_trained = False
        self.feature_means = None
        self.feature_stds = None
    
    def prepare_features(self, df, target_col='fare_amount'):
        """
        准备特征数据
        
        Parameters:
        -----------
        df : DataFrame
            原始数据
        target_col : str
            目标变量列名
            
        Returns:
        --------
        X : DataFrame
            特征矩阵
        y : Series
            目标变量
        """
        df = df.copy()
        
        # 基础数值特征
        numeric_features = ['trip_distance', 'passenger_count']
        
        # 时间特征
        if 'tpep_pickup_datetime' in df.columns:
            df['pickup_hour'] = pd.to_datetime(df['tpep_pickup_datetime']).dt.hour
            df['pickup_day_of_week'] = pd.to_datetime(df['tpep_pickup_datetime']).dt.dayofweek
            df['pickup_month'] = pd.to_datetime(df['tpep_pickup_datetime']).dt.month
            numeric_features.extend(['pickup_hour', 'pickup_day_of_week', 'pickup_month'])
        
        # 计算行程时长（如果存在时间列）
        if 'tpep_pickup_datetime' in df.columns and 'tpep_dropoff_datetime' in df.columns:
            pickup = pd.to_datetime(df['tpep_pickup_datetime'])
            dropoff = pd.to_datetime(df['tpep_dropoff_datetime'])
            df['trip_duration'] = (dropoff - pickup).dt.total_seconds() / 60
            numeric_features.append('trip_duration')
        
        # 处理分类特征
        if 'payment_type' in df.columns:
            df['payment_type_encoded'] = df['payment_type'].fillna(1).astype(int)
            numeric_features.append('payment_type_encoded')
        
        # 选择特征和目标
        available_features = [col for col in numeric_features if col in df.columns]
        X = df[available_features].fillna(df[available_features].median())
        y = df[target_col].fillna(df[target_col].median())
        
        self.feature_columns = available_features
        self.target_column = target_col
        
        return X, y
    
    def _standardize(self, X):
        """标准化特征"""
        return (X - self.feature_means) / self.feature_stds
    
    def train(self, df, target_col='fare_amount', test_size=0.2):
        """
        训练模型（使用最小二乘法实现线性回归）
        
        Parameters:
        -----------
        df : DataFrame
            训练数据
        target_col : str
            目标变量列名
        test_size : float
            测试集比例
            
        Returns:
        --------
        dict
            训练结果和评估指标
        """
        # 准备数据
        X, y = self.prepare_features(df, target_col)
        
        # 转换为numpy数组
        X_np = X.values
        y_np = y.values
        
        # 分割训练集和测试集
        n_samples = len(X_np)
        n_test = int(n_samples * test_size)
        indices = np.random.permutation(n_samples)
        
        train_idx = indices[n_test:]
        test_idx = indices[:n_test]
        
        X_train, X_test = X_np[train_idx], X_np[test_idx]
        y_train, y_test = y_np[train_idx], y_np[test_idx]
        
        # 标准化
        self.feature_means = X_train.mean(axis=0)
        self.feature_stds = X_train.std(axis=0)
        self.feature_stds[self.feature_stds == 0] = 1  # 避免除以0
        
        X_train_scaled = self._standardize(X_train)
        X_test_scaled = self._standardize(X_test)
        
        # 添加偏置项
        X_train_bias = np.column_stack([np.ones(len(X_train_scaled)), X_train_scaled])
        X_test_bias = np.column_stack([np.ones(len(X_test_scaled)), X_test_scaled])
        
        # 最小二乘法求解: (X^T X)^(-1) X^T y
        try:
            self.coefficients = np.linalg.lstsq(X_train_bias, y_train, rcond=None)[0]
            self.intercept = self.coefficients[0]
            self.coefficients = self.coefficients[1:]
        except:
            # 如果矩阵奇异，使用伪逆
            self.coefficients = np.linalg.pinv(X_train_bias) @ y_train
            self.intercept = self.coefficients[0]
            self.coefficients = self.coefficients[1:]
        
        # 预测
        y_pred_train = X_train_bias @ np.concatenate([[self.intercept], self.coefficients])
        y_pred_test = X_test_bias @ np.concatenate([[self.intercept], self.coefficients])
        
        # 计算评估指标
        def calc_metrics(y_true, y_pred):
            mse = np.mean((y_true - y_pred) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(y_true - y_pred))
            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
            return {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2}
        
        metrics = {
            'train': calc_metrics(y_train, y_pred_train),
            'test': calc_metrics(y_test, y_pred_test)
        }
        
        self.is_trained = True
        
        return metrics
    
    def predict(self, df):
        """
        进行预测
        
        Parameters:
        -----------
        df : DataFrame
            待预测数据
            
        Returns:
        --------
        array
            预测结果
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用train()方法")
        
        # 准备特征（不依赖目标列）
        df = df.copy()
        
        # 确保所有需要的特征都存在
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0  # 缺失的特征填充默认值
        
        # 只选择训练时使用的特征
        X = df[self.feature_columns].fillna(0)
        X_np = X.values
        
        # 标准化
        X_scaled = self._standardize(X_np)
        
        # 预测
        predictions = self.intercept + X_scaled @ self.coefficients
        
        return np.maximum(predictions, 0)  # 确保预测值非负
    
    def get_feature_importance(self):
        """
        获取特征重要性（基于系数绝对值）
        
        Returns:
        --------
        DataFrame
            特征重要性排序
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        importance = np.abs(self.coefficients)
        
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance
    
    def predict_fare(self, trip_distance, passenger_count=1, pickup_hour=12, 
                     pickup_day_of_week=1, payment_type=1):
        """
        预测单次行程费用
        
        Parameters:
        -----------
        trip_distance : float
            行程距离（英里）
        passenger_count : int
            乘客数量
        pickup_hour : int
            上车小时（0-23）
        pickup_day_of_week : int
            星期几（0=周一，6=周日）
        payment_type : int
            支付方式
            
        Returns:
        --------
        float
            预测费用
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        # 构建输入数据（只包含训练时使用的特征）
        input_dict = {
            'trip_distance': [trip_distance],
            'passenger_count': [passenger_count],
            'pickup_hour': [pickup_hour],
            'pickup_day_of_week': [pickup_day_of_week],
            'payment_type_encoded': [payment_type]
        }
        
        # 根据训练时的特征选择输入
        input_filtered = {k: v for k, v in input_dict.items() if k in self.feature_columns}
        input_data = pd.DataFrame(input_filtered)
        
        # 预测
        prediction = self.predict(input_data)[0]
        
        return prediction


class M3TimeSeriesPredictor:
    """
    M3时间序列预测器 - 简化版
    使用移动平均和趋势分析进行预测
    """
    
    def __init__(self, forecast_horizon=24):
        """
        初始化时间序列预测器
        
        Parameters:
        -----------
        forecast_horizon : int
            预测时间范围（小时）
        """
        self.forecast_horizon = forecast_horizon
        self.is_trained = False
        self.hourly_pattern = None
        self.daily_pattern = None
        self.trend_coefficient = None
        self.last_values = None
    
    def prepare_time_series(self, df, datetime_col='tpep_pickup_datetime'):
        """
        准备时间序列数据
        
        Parameters:
        -----------
        df : DataFrame
            原始数据
        datetime_col : str
            时间列名
            
        Returns:
        --------
        DataFrame
            按小时聚合的时间序列
        """
        df = df.copy()
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        df['hour'] = df[datetime_col].dt.floor('h')
        
        # 按小时聚合
        hourly_demand = df.groupby('hour').size().reset_index(name='demand')
        hourly_demand.set_index('hour', inplace=True)
        
        # 填充缺失的小时
        full_range = pd.date_range(
            start=hourly_demand.index.min(),
            end=hourly_demand.index.max(),
            freq='h'
        )
        hourly_demand = hourly_demand.reindex(full_range, fill_value=0)
        hourly_demand.index.name = 'hour'
        
        return hourly_demand
    
    def train(self, df, datetime_col='tpep_pickup_datetime'):
        """
        训练时间序列模型
        
        Parameters:
        -----------
        df : DataFrame
            训练数据
        datetime_col : str
            时间列名
            
        Returns:
        --------
        dict
            训练结果
        """
        # 准备时间序列数据
        ts_data = self.prepare_time_series(df, datetime_col)
        demand = ts_data['demand'].values
        
        # 计算小时模式（一天24小时的平均需求）
        hours = ts_data.index.hour
        self.hourly_pattern = np.zeros(24)
        for h in range(24):
            mask = hours == h
            if mask.any():
                self.hourly_pattern[h] = demand[mask].mean()
        
        # 计算星期模式
        days = ts_data.index.dayofweek
        self.daily_pattern = np.zeros(7)
        for d in range(7):
            mask = days == d
            if mask.any():
                self.daily_pattern[d] = demand[mask].mean()
        
        # 计算趋势（简单线性回归）
        x = np.arange(len(demand))
        self.trend_coefficient = np.polyfit(x, demand, 1)[0] if len(demand) > 1 else 0
        
        # 保存最后几个值用于预测
        self.last_values = demand[-24:].copy() if len(demand) >= 24 else demand.copy()
        
        # 计算评估指标（使用最后24小时作为测试集）
        if len(demand) >= 48:
            train_demand = demand[:-24]
            test_demand = demand[-24:]
            
            # 简单预测：使用前一天同期数据
            predictions = demand[-48:-24]
            
            mse = np.mean((test_demand - predictions) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(test_demand - predictions))
            ss_res = np.sum((test_demand - predictions) ** 2)
            ss_tot = np.sum((test_demand - np.mean(test_demand)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        else:
            rmse = mae = r2 = 0
        
        self.is_trained = True
        
        return {
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
    
    def predict_next_hours(self, n_hours=24):
        """
        预测未来n小时的需求
        
        Parameters:
        -----------
        n_hours : int
            预测小时数
            
        Returns:
        --------
        DataFrame
            预测结果
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        predictions = []
        
        # 获取最后一个时间点的信息
        last_time = pd.Timestamp.now().floor('h')
        
        for i in range(n_hours):
            future_time = last_time + pd.Timedelta(hours=i+1)
            hour = future_time.hour
            day_of_week = future_time.dayofweek
            
            # 组合预测：小时模式 + 星期模式 + 趋势
            base_prediction = (
                self.hourly_pattern[hour] * 0.5 +
                self.daily_pattern[day_of_week] * 0.3 +
                np.mean(self.last_values[-6:]) * 0.2  # 最近6小时平均
            )
            
            # 添加趋势
            trend_adjustment = self.trend_coefficient * (i + 1) * 0.1
            prediction = base_prediction + trend_adjustment
            
            predictions.append(max(0, prediction))
        
        # 创建预测结果DataFrame
        future_times = pd.date_range(
            start=last_time + pd.Timedelta(hours=1),
            periods=n_hours,
            freq='h'
        )
        
        result = pd.DataFrame({
            'predicted_demand': predictions
        }, index=future_times)
        
        return result


class M3DemandAnalyzer:
    """
    M3需求分析器
    分析出租车需求的时空分布特征
    """
    
    def __init__(self):
        self.hourly_stats = None
        self.daily_stats = None
        self.hotspot_areas = None
    
    def analyze_temporal_patterns(self, df, datetime_col='tpep_pickup_datetime'):
        """
        分析时间模式
        
        Parameters:
        -----------
        df : DataFrame
            出租车数据
        datetime_col : str
            时间列名
            
        Returns:
        --------
        dict
            时间模式分析结果
        """
        df = df.copy()
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        df['hour'] = df[datetime_col].dt.hour
        df['day_of_week'] = df[datetime_col].dt.dayofweek
        
        # 小时统计
        hourly_stats = df.groupby('hour').agg({
            'fare_amount': ['mean', 'count'],
            'trip_distance': 'mean',
            'passenger_count': 'mean'
        }).round(2)
        
        # 星期统计
        daily_stats = df.groupby('day_of_week').agg({
            'fare_amount': ['mean', 'count'],
            'trip_distance': 'mean',
            'passenger_count': 'mean'
        }).round(2)
        daily_stats.index = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        
        self.hourly_stats = hourly_stats
        self.daily_stats = daily_stats
        
        # 识别高峰时段
        hourly_counts = df.groupby('hour').size()
        peak_hours = hourly_counts[hourly_counts > hourly_counts.quantile(0.75)].index.tolist()
        
        # 识别高峰日期
        daily_counts = df.groupby('day_of_week').size()
        peak_days = daily_counts[daily_counts > daily_counts.quantile(0.75)].index.tolist()
        
        return {
            'hourly_stats': hourly_stats,
            'daily_stats': daily_stats,
            'peak_hours': peak_hours,
            'peak_days': peak_days,
            'rush_hour_insight': {
                'morning_rush': (7, 9),
                'evening_rush': (17, 19),
                'avg_demand_rush': hourly_counts[(hourly_counts.index >= 7) & (hourly_counts.index <= 9)].mean(),
                'avg_demand_normal': hourly_counts[(hourly_counts.index < 7) | (hourly_counts.index > 19)].mean()
            }
        }
    
    def get_recommendations(self):
        """
        生成运营建议
        
        Returns:
        --------
        list
            建议列表
        """
        if self.hourly_stats is None:
            return ["请先调用analyze_temporal_patterns方法进行分析"]
        
        recommendations = []
        
        # 基于小时统计的建议
        hourly_counts = self.hourly_stats[('fare_amount', 'count')]
        peak_hour = hourly_counts.idxmax()
        low_hour = hourly_counts.idxmin()
        
        recommendations.append(f"高峰时段: {peak_hour}:00，建议增加运力")
        recommendations.append(f"低谷时段: {low_hour}:00，可考虑减少运力或进行车辆维护")
        
        # 基于费用的建议
        avg_fare_by_hour = self.hourly_stats[('fare_amount', 'mean')]
        high_fare_hours = avg_fare_by_hour[avg_fare_by_hour > avg_fare_by_hour.mean()].index.tolist()
        recommendations.append(f"高价值时段: {high_fare_hours}，适合推广优质服务")
        
        return recommendations


# 使用示例和测试函数
def demo_prediction():
    """
    演示预测功能
    """
    print("=" * 60)
    print("M3大模型预测演示")
    print("=" * 60)
    
    # 创建模拟数据
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'tpep_pickup_datetime': pd.date_range('2023-01-01', periods=n_samples, freq='h'),
        'tpep_dropoff_datetime': pd.date_range('2023-01-01', periods=n_samples, freq='h') + pd.to_timedelta(np.random.randint(5, 60, n_samples), unit='m'),
        'passenger_count': np.random.randint(1, 5, n_samples),
        'trip_distance': np.random.lognormal(mean=1, sigma=0.5, size=n_samples),
        'fare_amount': np.random.lognormal(mean=2.5, sigma=0.4, size=n_samples),
        'payment_type': np.random.choice([1, 2, 3], n_samples, p=[0.6, 0.35, 0.05])
    }
    
    df = pd.DataFrame(data)
    
    # 1. 费用预测演示
    print("\n1. 出租车费用预测")
    print("-" * 40)
    
    fare_predictor = M3TaxiPredictor(model_type='linear')
    metrics = fare_predictor.train(df, target_col='fare_amount')
    
    print(f"训练集 R2: {metrics['train']['r2']:.4f}")
    print(f"测试集 R2: {metrics['test']['r2']:.4f}")
    print(f"测试集 RMSE: ${metrics['test']['rmse']:.2f}")
    
    # 特征重要性
    importance = fare_predictor.get_feature_importance()
    print("\n特征重要性:")
    print(importance.to_string(index=False))
    
    # 单次预测示例
    predicted_fare = fare_predictor.predict_fare(
        trip_distance=5.0,
        passenger_count=2,
        pickup_hour=18,
        pickup_day_of_week=4
    )
    print(f"\n预测示例: 5英里行程, 2名乘客, 周五晚6点")
    print(f"预测费用: ${predicted_fare:.2f}")
    
    # 2. 时间序列预测演示
    print("\n\n2. 出租车需求时间序列预测")
    print("-" * 40)
    
    ts_predictor = M3TimeSeriesPredictor()
    ts_metrics = ts_predictor.train(df)
    
    print(f"时间序列模型 RMSE: {ts_metrics['rmse']:.2f}")
    print(f"时间序列模型 R2: {ts_metrics['r2']:.4f}")
    
    # 预测未来24小时
    future_demand = ts_predictor.predict_next_hours(n_hours=24)
    print(f"\n未来24小时平均预测需求: {future_demand['predicted_demand'].mean():.1f} 单/小时")
    print(f"预测需求范围: {future_demand['predicted_demand'].min():.1f} - {future_demand['predicted_demand'].max():.1f} 单/小时")
    
    # 3. 需求分析演示
    print("\n\n3. 出租车需求时空分析")
    print("-" * 40)
    
    analyzer = M3DemandAnalyzer()
    analysis = analyzer.analyze_temporal_patterns(df)
    
    print(f"高峰时段: {analysis['peak_hours']}")
    print(f"高峰日期: {analysis['peak_days']}")
    print(f"早高峰平均需求: {analysis['rush_hour_insight']['avg_demand_rush']:.1f} 单/小时")
    print(f"非高峰平均需求: {analysis['rush_hour_insight']['avg_demand_normal']:.1f} 单/小时")
    
    # 生成建议
    print("\n运营建议:")
    recommendations = analyzer.get_recommendations()
    for i, rec in enumerate(recommendations, 1):
        print(f"  {i}. {rec}")
    
    print("\n" + "=" * 60)
    print("演示完成!")
    print("=" * 60)
    
    return fare_predictor, ts_predictor, analyzer


if __name__ == '__main__':
    demo_prediction()
