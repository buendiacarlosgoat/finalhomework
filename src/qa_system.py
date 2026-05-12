import re
import sys
import os
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_taxi_data
from data_processor import preprocess_data
from visualization import plot_fare_distribution, plot_correlation_heatmap, \
    plot_day_of_week, plot_avg_fare_by_day, plot_scatter_distance_fare, \
    plot_time_distribution, plot_boxplot_fare_by_hour
from m3_prediction import M3TaxiPredictor

class QASystem:
    """
    纽约出租车数据分析问答系统
    支持自然语言查询，返回数字结论和图表路径
    """
    
    def __init__(self):
        self.data = None
        self.predictor = None
        self.figures_dir = os.path.join(os.path.dirname(__file__), '..', 'figures')
        os.makedirs(self.figures_dir, exist_ok=True)
        self._initialize()
    
    def _initialize(self):
        """初始化数据和模型"""
        print("[INFO] Initializing QA System...")
        try:
            self.data = load_taxi_data()
            if self.data is None or self.data.empty:
                print("[WARN] Using simulation data")
                self._generate_simulation_data()
            self.data = preprocess_data(self.data)
            self.predictor = M3TaxiPredictor(model_type='linear')
            self.predictor.train(self.data, target_col='fare_amount')
            print("[OK] QA System initialized successfully")
        except Exception as e:
            print(f"[ERROR] Initialization failed: {e}")
            self._generate_simulation_data()
            self.predictor = M3TaxiPredictor(model_type='linear')
            self.predictor.train(self.data, target_col='fare_amount')
    
    def _generate_simulation_data(self):
        """生成模拟数据"""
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
            'payment_type': np.random.choice([1, 2, 3], n_samples, p=[0.6, 0.35, 0.05]),
            'hour': np.random.randint(0, 24, n_samples),
            'day_of_week': np.random.randint(0, 7, n_samples),
            'pickup_hour': np.random.randint(0, 24, n_samples),
            'pickup_day_of_week': np.random.randint(0, 7, n_samples),
            'trip_duration': np.random.randint(5, 60, n_samples)
        }
        self.data = pd.DataFrame(data)
    
    def _extract_keywords(self, question):
        """提取问题中的关键词和参数"""
        keywords = {
            'intent': None,
            'time_range': None,
            'hour': None,
            'day': None,
            'distance': None,
            'passengers': None,
            'payment_type': None,
            'metric': None
        }
        
        # 意图识别模式（按优先级排序）
        patterns = [
            (r'(哪个时段.*最高|哪个时段.*最低|最高.*时段|最低.*时段)', 'ranking'),
            (r'(排名|对比|比较)', 'ranking'),
            (r'(需求|流量|总共有多少)', 'demand'),
            (r'(趋势|变化|分布)', 'distribution'),
            (r'(预测|未来|接下来)', 'prediction'),
            (r'(平均|均值|中位数)', 'statistics'),
            (r'(时段|时间|几点|小时|早高峰|晚高峰)', 'time_query'),
            (r'(费用|价格|多少钱|预估|预测费用)', 'fare_prediction'),
        ]
        
        for pattern, intent in patterns:
            if re.search(pattern, question):
                keywords['intent'] = intent
                break
        
        # 提取数字
        numbers = re.findall(r'(\d+\.?\d*)', question)
        if numbers:
            keywords['numbers'] = numbers
        
        # 提取时段
        if re.search(r'(上午|早晨|早上)', question):
            keywords['time_range'] = 'morning'
        elif re.search(r'(下午|中午)', question):
            keywords['time_range'] = 'afternoon'
        elif re.search(r'(晚上|傍晚|夜间)', question):
            keywords['time_range'] = 'evening'
        elif re.search(r'(凌晨|深夜)', question):
            keywords['time_range'] = 'midnight'
        
        # 提取小时
        hour_match = re.search(r'(\d{1,2})[点时]', question)
        if hour_match:
            keywords['hour'] = int(hour_match.group(1))
        
        # 提取距离
        distance_match = re.search(r'(\d+\.?\d*)\s*(公里|km|千米)', question)
        if distance_match:
            keywords['distance'] = float(distance_match.group(1))
        
        # 提取乘客数
        passenger_match = re.search(r'(\d+)\s*(人|位|乘客)', question)
        if passenger_match:
            keywords['passengers'] = int(passenger_match.group(1))
        
        # 提取支付方式
        if re.search(r'(现金|现金支付)', question):
            keywords['payment_type'] = 'cash'
        elif re.search(r'(信用卡|刷卡)', question):
            keywords['payment_type'] = 'credit'
        
        # 提取统计指标
        if re.search(r'(平均|均值)', question):
            keywords['metric'] = 'mean'
        elif re.search(r'(中位数)', question):
            keywords['metric'] = 'median'
        elif re.search(r'(最高|最大)', question):
            keywords['metric'] = 'max'
        elif re.search(r'(最低|最小)', question):
            keywords['metric'] = 'min'
        
        return keywords
    
    def _handle_fare_prediction(self, keywords):
        """处理费用预测问题"""
        distance = keywords.get('distance', 3.0)
        passengers = keywords.get('passengers', 1)
        
        # 构建特征数据
        features = pd.DataFrame({
            'trip_distance': [distance],
            'passenger_count': [passengers],
            'hour': [12],
            'day_of_week': [2],
            'trip_duration': [distance * 15]
        })
        
        prediction = self.predictor.predict(features)
        
        # 生成图表
        plot_path = os.path.join(self.figures_dir, 'fare_prediction.png')
        plot_scatter_distance_fare(self.data, filename=plot_path)
        
        result = {
            'answer': f"预估费用：${prediction[0]:.2f}",
            'details': f"行驶距离: {distance}公里, 乘客数: {passengers if passengers else 1}人",
            'chart_path': plot_path,
            'confidence': "高"
        }
        return result
    
    def _handle_time_query(self, keywords):
        """处理时段查询问题"""
        time_range = keywords.get('time_range', 'morning')
        hour = keywords.get('hour')
        
        if hour is not None:
            # 特定小时查询
            filtered = self.data[self.data['hour'] == hour]
            avg_fare = filtered['fare_amount'].mean()
            count = len(filtered)
            
            result = {
                'answer': f"{hour}点时段：平均车费 ${avg_fare:.2f}，共 {count} 笔订单",
                'details': f"数据样本数: {count}",
                'chart_path': os.path.join(self.figures_dir, 'fare_by_hour.png'),
                'confidence': "高"
            }
        else:
            # 时段查询
            time_map = {
                'morning': (6, 12),
                'afternoon': (12, 18),
                'evening': (18, 22),
                'midnight': (22, 6)
            }
            
            start, end = time_map.get(time_range, (6, 12))
            if start < end:
                filtered = self.data[(self.data['hour'] >= start) & (self.data['hour'] < end)]
            else:
                filtered = self.data[(self.data['hour'] >= start) | (self.data['hour'] < end)]
            
            avg_fare = filtered['fare_amount'].mean()
            count = len(filtered)
            avg_duration = filtered['trip_duration'].mean()
            
            result = {
                'answer': f"{time_range}时段：平均车费 ${avg_fare:.2f}，平均时长 {avg_duration:.1f} 分钟",
                'details': f"订单数量: {count}",
                'chart_path': os.path.join(self.figures_dir, 'hourly_distribution.png'),
                'confidence': "高"
            }
        
        return result
    
    def _handle_ranking(self, keywords):
        """处理排名对比问题"""
        metric = keywords.get('metric', 'mean')
        
        # 按小时排名
        hourly_stats = self.data.groupby('hour')['fare_amount'].agg(['mean', 'median', 'max'])
        
        if metric == 'mean':
            top_hour = hourly_stats['mean'].idxmax()
            top_value = hourly_stats['mean'].max()
            bottom_hour = hourly_stats['mean'].idxmin()
            bottom_value = hourly_stats['mean'].min()
        elif metric == 'median':
            top_hour = hourly_stats['median'].idxmax()
            top_value = hourly_stats['median'].max()
            bottom_hour = hourly_stats['median'].idxmin()
            bottom_value = hourly_stats['median'].min()
        else:
            top_hour = hourly_stats['max'].idxmax()
            top_value = hourly_stats['max'].max()
            bottom_hour = hourly_stats['max'].idxmin()
            bottom_value = hourly_stats['max'].min()
        
        # 生成对比图表
        plot_path = os.path.join(self.figures_dir, 'rush_hour_comparison.png')
        plot_boxplot_fare_by_hour(self.data, filename=plot_path)
        
        result = {
            'answer': f"车费最高时段: {top_hour}点 (${top_value:.2f}), 最低时段: {bottom_hour}点 (${bottom_value:.2f})",
            'details': f"统计指标: {metric}",
            'chart_path': plot_path,
            'confidence': "高"
        }
        return result
    
    def _handle_demand(self, keywords):
        """处理需求查询问题"""
        time_range = keywords.get('time_range')
        
        # 始终计算工作日和周末需求
        weekday_demand = len(self.data[self.data['day_of_week'] < 5])
        weekend_demand = len(self.data[self.data['day_of_week'] >= 5])
        
        if time_range:
            time_map = {
                'morning': (6, 12),
                'afternoon': (12, 18),
                'evening': (18, 22),
                'midnight': (22, 6)
            }
            start, end = time_map.get(time_range, (6, 12))
            if start < end:
                filtered = self.data[(self.data['hour'] >= start) & (self.data['hour'] < end)]
            else:
                filtered = self.data[(self.data['hour'] >= start) | (self.data['hour'] < end)]
            demand = len(filtered)
            answer = f"{time_range}时段订单需求: {demand:,} 笔"
        else:
            demand = len(self.data)
            answer = f"总订单需求: {demand:,} 笔"
        
        # 生成图表
        plot_path = os.path.join(self.figures_dir, 'hourly_distribution.png')
        plot_time_distribution(self.data, filename=plot_path)
        
        result = {
            'answer': answer,
            'details': f"工作日: {weekday_demand:,}笔, 周末: {weekend_demand:,}笔",
            'chart_path': plot_path,
            'confidence': "高"
        }
        return result
    
    def _handle_distribution(self, keywords):
        """处理分布查询问题"""
        # 车费分布统计
        mean_fare = self.data['fare_amount'].mean()
        median_fare = self.data['fare_amount'].median()
        std_fare = self.data['fare_amount'].std()
        min_fare = self.data['fare_amount'].min()
        max_fare = self.data['fare_amount'].max()
        
        # 生成分布图表
        plot_path = os.path.join(self.figures_dir, 'fare_distribution.png')
        plot_fare_distribution(self.data, filename=plot_path)
        
        result = {
            'answer': f"车费分布：均值 ${mean_fare:.2f}，中位数 ${median_fare:.2f}，标准差 ${std_fare:.2f}",
            'details': f"范围: ${min_fare:.2f} - ${max_fare:.2f}",
            'chart_path': plot_path,
            'confidence': "高"
        }
        return result
    
    def _handle_statistics(self, keywords):
        """处理统计查询问题"""
        metric = keywords.get('metric', 'mean')
        
        if metric == 'mean':
            value = self.data['fare_amount'].mean()
            metric_name = '平均值'
        elif metric == 'median':
            value = self.data['fare_amount'].median()
            metric_name = '中位数'
        elif metric == 'max':
            value = self.data['fare_amount'].max()
            metric_name = '最大值'
        elif metric == 'min':
            value = self.data['fare_amount'].min()
            metric_name = '最小值'
        else:
            value = self.data['fare_amount'].mean()
            metric_name = '平均值'
        
        plot_path = os.path.join(self.figures_dir, 'fare_distribution.png')
        
        result = {
            'answer': f"车费{metric_name}：${value:.2f}",
            'details': f"统计样本数: {len(self.data)}",
            'chart_path': plot_path,
            'confidence': "高"
        }
        return result
    
    def _handle_default(self, keywords):
        """处理无法匹配的问题"""
        result = {
            'answer': "抱歉，我无法理解您的问题。请尝试以下问题类型：",
            'details': "\n".join([
                "1. 费用预测：'5公里路程预估多少钱？'",
                "2. 时段查询：'早上8点平均车费是多少？'",
                "3. 排名对比：'哪个时段车费最高？'",
                "4. 需求分析：'总共有多少订单？'",
                "5. 分布统计：'车费的平均值是多少？'"
            ]),
            'chart_path': None,
            'confidence': "低"
        }
        return result
    
    def answer(self, question):
        """回答用户问题"""
        keywords = self._extract_keywords(question)
        intent = keywords.get('intent')
        
        handlers = {
            'fare_prediction': self._handle_fare_prediction,
            'time_query': self._handle_time_query,
            'ranking': self._handle_ranking,
            'demand': self._handle_demand,
            'distribution': self._handle_distribution,
            'prediction': self._handle_fare_prediction,
            'statistics': self._handle_statistics
        }
        
        handler = handlers.get(intent, self._handle_default)
        return handler(keywords)
    
    def run(self):
        """运行命令行问答循环"""
        print("=" * 70)
        print("          纽约出租车数据分析问答系统")
        print("=" * 70)
        print("支持的问题类型：")
        print("  1. 费用预测 - 如：'5公里路程预估多少钱？'")
        print("  2. 时段查询 - 如：'早上8点平均车费是多少？'")
        print("  3. 排名对比 - 如：'哪个时段车费最高？'")
        print("  4. 需求分析 - 如：'总共有多少订单？'")
        print("  5. 分布统计 - 如：'车费的平均值是多少？'")
        print("=" * 70)
        print("输入 'quit' 或 'exit' 退出系统")
        print("=" * 70)
        
        while True:
            try:
                question = input("\n请输入您的问题：")
                
                if question.lower() in ['quit', 'exit', '退出']:
                    print("感谢使用问答系统，再见！")
                    break
                
                if not question.strip():
                    continue
                
                result = self.answer(question)
                
                print("\n【回答】", result['answer'])
                if result['details']:
                    print("【详情】", result['details'])
                if result['chart_path'] and os.path.exists(result['chart_path']):
                    print("【图表】", result['chart_path'])
                print("【置信度】", result['confidence'])
                
            except KeyboardInterrupt:
                print("\n感谢使用问答系统，再见！")
                break
            except Exception as e:
                print(f"[ERROR] 处理问题时出错：{e}")

if __name__ == "__main__":
    qa = QASystem()
    qa.run()