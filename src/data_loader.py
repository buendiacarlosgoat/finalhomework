"""
纽约出租车数据分析 - 数据加载模块
"""

import pandas as pd
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data')

def load_taxi_data(filename='taxi_data.csv'):
    """加载出租车数据"""
    filepath = os.path.join(DATA_PATH, filename)
    return pd.read_csv(filepath)

def get_data_path():
    """获取数据目录路径"""
    return DATA_PATH
