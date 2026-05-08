"""
纽约出租车数据分析 - 数据处理模块
"""

import pandas as pd
import numpy as np
from datetime import datetime

def load_and_preprocess_data(filepath):
    """加载并预处理出租车数据"""
    df = pd.read_csv(filepath)
    
    # 数据清洗和预处理
    df = preprocess_data(df)
    
    return df

def preprocess_data(df):
    """数据预处理"""
    # 处理缺失值
    df = handle_missing_values(df)
    
    # 转换日期时间格式
    df = convert_datetime_columns(df)
    
    # 计算额外特征
    df = calculate_derived_features(df)
    
    # 过滤异常值
    df = filter_outliers(df)
    
    return df

def handle_missing_values(df):
    """处理缺失值"""
    # 删除关键字段缺失的记录
    key_columns = ['tpep_pickup_datetime', 'tpep_dropoff_datetime', 
                   'passenger_count', 'trip_distance', 'fare_amount']
    df = df.dropna(subset=key_columns)
    
    # 填充其他缺失值
    if 'payment_type' in df.columns:
        df['payment_type'] = df['payment_type'].fillna(1)  # 默认现金支付
    
    return df

def convert_datetime_columns(df):
    """转换日期时间列"""
    if 'tpep_pickup_datetime' in df.columns:
        df['tpep_pickup_datetime'] = pd.to_datetime(df['tpep_pickup_datetime'])
    if 'tpep_dropoff_datetime' in df.columns:
        df['tpep_dropoff_datetime'] = pd.to_datetime(df['tpep_dropoff_datetime'])
    
    return df

def calculate_derived_features(df):
    """计算衍生特征"""
    # 计算行程时长（分钟）
    if 'tpep_pickup_datetime' in df.columns and 'tpep_dropoff_datetime' in df.columns:
        df['trip_duration'] = (df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']).dt.total_seconds() / 60
    
    # 计算平均速度（mph）
    if 'trip_distance' in df.columns and 'trip_duration' in df.columns:
        df['avg_speed'] = df['trip_distance'] / (df['trip_duration'] / 60)
    
    # 提取时间特征
    if 'tpep_pickup_datetime' in df.columns:
        df['pickup_hour'] = df['tpep_pickup_datetime'].dt.hour
        df['pickup_day_of_week'] = df['tpep_pickup_datetime'].dt.dayofweek
        df['pickup_month'] = df['tpep_pickup_datetime'].dt.month
        df['pickup_day'] = df['tpep_pickup_datetime'].dt.day
    
    # 计算每英里费用
    if 'fare_amount' in df.columns and 'trip_distance' in df.columns:
        df['fare_per_mile'] = df['fare_amount'] / df['trip_distance']
    
    # 判断是否为高峰期 (7-9点, 17-19点)
    if 'pickup_hour' in df.columns:
        df['is_rush_hour'] = df['pickup_hour'].apply(lambda x: 1 if (7 <= x <= 9) or (17 <= x <= 19) else 0)
    
    return df

def filter_outliers(df):
    """过滤异常值"""
    # 过滤不合理的行程距离
    if 'trip_distance' in df.columns:
        df = df[(df['trip_distance'] > 0) & (df['trip_distance'] < 100)]
    
    # 过滤不合理的费用
    if 'fare_amount' in df.columns:
        df = df[(df['fare_amount'] >= 0) & (df['fare_amount'] < 500)]
    
    # 过滤不合理的乘客数量
    if 'passenger_count' in df.columns:
        df = df[(df['passenger_count'] > 0) & (df['passenger_count'] <= 6)]
    
    # 过滤不合理的行程时长
    if 'trip_duration' in df.columns:
        df = df[(df['trip_duration'] > 0) & (df['trip_duration'] < 1440)]  # 小于24小时
    
    return df

def get_summary_statistics(df):
    """获取数据摘要统计"""
    summary = {
        'total_records': len(df),
        'date_range': {
            'start': df['tpep_pickup_datetime'].min(),
            'end': df['tpep_pickup_datetime'].max()
        },
        'avg_trip_distance': df['trip_distance'].mean(),
        'avg_fare': df['fare_amount'].mean(),
        'avg_passengers': df['passenger_count'].mean(),
        'payment_type_dist': df['payment_type'].value_counts().to_dict()
    }
    return summary

def aggregate_by_hour(df):
    """按小时聚合数据"""
    hourly = df.groupby('pickup_hour').agg({
        'fare_amount': ['mean', 'sum', 'count'],
        'trip_distance': 'mean',
        'trip_duration': 'mean',
        'passenger_count': 'mean'
    }).round(2)
    return hourly

def aggregate_by_day(df):
    """按天聚合数据"""
    daily = df.groupby('pickup_day_of_week').agg({
        'fare_amount': ['mean', 'sum', 'count'],
        'trip_distance': 'mean',
        'trip_duration': 'mean',
        'passenger_count': 'mean'
    }).round(2)
    daily.index = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    return daily
