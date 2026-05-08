"""
纽约出租车数据分析 - 可视化模块
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

FIGURES_PATH = os.path.join(os.path.dirname(__file__), '..', 'figures')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def save_figure(fig, filename):
    """保存图表到figures目录"""
    os.makedirs(FIGURES_PATH, exist_ok=True)
    filepath = os.path.join(FIGURES_PATH, filename)
    fig.savefig(filepath, dpi=150, bbox_inches='tight')
    return filepath

def plot_distribution(data, column, title=None, filename=None):
    """绘制分布图"""
    fig, ax = plt.subplots()
    sns.histplot(data[column], kde=True, ax=ax, bins=50)
    if title:
        ax.set_title(title, fontsize=14)
    ax.set_xlabel(column.replace('_', ' ').title(), fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    if filename:
        save_figure(fig, filename)
    return fig

def plot_time_distribution(data, column='pickup_hour', title=None, filename=None):
    """绘制时间分布"""
    fig, ax = plt.subplots()
    sns.countplot(x=column, data=data, ax=ax, palette='viridis')
    if title:
        ax.set_title(title, fontsize=14)
    ax.set_xlabel('Hour of Day', fontsize=12)
    ax.set_ylabel('Number of Trips', fontsize=12)
    if filename:
        save_figure(fig, filename)
    return fig

def plot_day_of_week(data, title=None, filename=None):
    """绘制星期分布"""
    day_order = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    fig, ax = plt.subplots()
    sns.countplot(x='pickup_day_of_week', data=data, ax=ax, palette='Set2', 
                  order=[0, 1, 2, 3, 4, 5, 6])
    ax.set_xticklabels(day_order)
    if title:
        ax.set_title(title, fontsize=14)
    ax.set_xlabel('Day of Week', fontsize=12)
    ax.set_ylabel('Number of Trips', fontsize=12)
    if filename:
        save_figure(fig, filename)
    return fig

def plot_fare_distribution(data, title=None, filename=None):
    """绘制费用分布"""
    fig, ax = plt.subplots()
    sns.histplot(data['fare_amount'], kde=True, ax=ax, bins=100, color='green')
    ax.set_xlim(0, 100)  # 聚焦主要费用区间
    if title:
        ax.set_title(title, fontsize=14)
    ax.set_xlabel('Fare Amount ($)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    if filename:
        save_figure(fig, filename)
    return fig

def plot_correlation_heatmap(data, title=None, filename=None):
    """绘制相关性热力图"""
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    corr = data[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax, fmt='.2f', 
                square=True, cbar=True)
    if title:
        ax.set_title(title, fontsize=14)
    if filename:
        save_figure(fig, filename)
    return fig

def plot_scatter_distance_fare(data, title=None, filename=None):
    """绘制距离与费用的散点图"""
    fig, ax = plt.subplots()
    sns.scatterplot(x='trip_distance', y='fare_amount', data=data, 
                    ax=ax, alpha=0.3, color='blue')
    if title:
        ax.set_title(title, fontsize=14)
    ax.set_xlabel('Trip Distance (miles)', fontsize=12)
    ax.set_ylabel('Fare Amount ($)', fontsize=12)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 150)
    if filename:
        save_figure(fig, filename)
    return fig

def plot_boxplot_fare_by_hour(data, title=None, filename=None):
    """按小时绘制费用箱线图"""
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(x='pickup_hour', y='fare_amount', data=data, ax=ax, palette='coolwarm')
    ax.set_ylim(0, 100)
    if title:
        ax.set_title(title, fontsize=14)
    ax.set_xlabel('Hour of Day', fontsize=12)
    ax.set_ylabel('Fare Amount ($)', fontsize=12)
    if filename:
        save_figure(fig, filename)
    return fig

def plot_payment_type_dist(data, title=None, filename=None):
    """绘制支付方式分布"""
    payment_mapping = {1: '信用卡', 2: '现金', 3: '其他', 4: '争议', 5: '未知'}
    data['payment_desc'] = data['payment_type'].map(payment_mapping).fillna('未知')
    
    fig, ax = plt.subplots()
    data['payment_desc'].value_counts().plot(kind='pie', autopct='%1.1f%%', 
                                             ax=ax, startangle=90, 
                                             colors=sns.color_palette('Set3'))
    if title:
        ax.set_title(title, fontsize=14)
    ax.set_ylabel('')
    if filename:
        save_figure(fig, filename)
    return fig

def plot_avg_fare_by_day(data, title=None, filename=None):
    """按天绘制平均费用"""
    day_order = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    avg_fare = data.groupby('pickup_day_of_week')['fare_amount'].mean().reindex([0, 1, 2, 3, 4, 5, 6])
    
    fig, ax = plt.subplots()
    avg_fare.plot(kind='bar', ax=ax, color='orange')
    ax.set_xticklabels(day_order)
    if title:
        ax.set_title(title, fontsize=14)
    ax.set_xlabel('Day of Week', fontsize=12)
    ax.set_ylabel('Average Fare ($)', fontsize=12)
    if filename:
        save_figure(fig, filename)
    return fig
