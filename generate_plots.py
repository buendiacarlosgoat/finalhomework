"""
生成纽约出租车数据分析图表
无需Jupyter，直接运行即可生成所有图表
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# 设置中文字体（尝试多种字体）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (12, 6)
sns.set_style('whitegrid')

# 创建输出目录
output_dir = 'figures'
os.makedirs(output_dir, exist_ok=True)

print("=" * 60)
print("纽约出租车数据分析 - 图表生成工具")
print("=" * 60)
print()

# 创建模拟数据（模拟纽约出租车数据）
print("正在生成模拟数据...")
np.random.seed(42)
n_samples = 10000

data = {
    'tpep_pickup_datetime': pd.date_range('2023-01-01', periods=n_samples, freq='5min'),
    'tpep_dropoff_datetime': pd.date_range('2023-01-01', periods=n_samples, freq='5min') + pd.to_timedelta(np.random.randint(5, 120, n_samples), unit='m'),
    'passenger_count': np.random.randint(1, 7, n_samples),
    'trip_distance': np.random.lognormal(mean=1, sigma=0.5, size=n_samples),
    'fare_amount': np.random.lognormal(mean=2.5, sigma=0.4, size=n_samples),
    'payment_type': np.random.choice([1, 2, 3], n_samples, p=[0.6, 0.35, 0.05])
}

df = pd.DataFrame(data)

# 计算衍生特征
df['trip_duration'] = (df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']).dt.total_seconds() / 60
df['pickup_hour'] = df['tpep_pickup_datetime'].dt.hour
df['pickup_day_of_week'] = df['tpep_pickup_datetime'].dt.dayofweek
df['is_rush_hour'] = df['pickup_hour'].apply(lambda x: 1 if (7 <= x <= 9) or (17 <= x <= 19) else 0)

print(f"[OK] 数据生成完成，共 {len(df)} 条记录")
print()

# 生成图表
print("正在生成图表...")
print("-" * 40)

# 1. 小时分布
fig, ax = plt.subplots()
sns.countplot(x='pickup_hour', data=df, ax=ax, palette='viridis')
ax.set_title('出租车出行小时分布', fontsize=14)
ax.set_xlabel('Hour of Day', fontsize=12)
ax.set_ylabel('Number of Trips', fontsize=12)
fig.savefig(os.path.join(output_dir, 'hourly_distribution.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print('[OK] 已生成: hourly_distribution.png')

# 2. 星期分布
fig, ax = plt.subplots()
day_order = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
sns.countplot(x='pickup_day_of_week', data=df, ax=ax, palette='Set2', order=[0, 1, 2, 3, 4, 5, 6])
ax.set_xticklabels(day_order)
ax.set_title('出租车出行星期分布', fontsize=14)
ax.set_xlabel('Day of Week', fontsize=12)
ax.set_ylabel('Number of Trips', fontsize=12)
fig.savefig(os.path.join(output_dir, 'day_of_week_distribution.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print('[OK] 已生成: day_of_week_distribution.png')

# 3. 费用分布
fig, ax = plt.subplots()
sns.histplot(df['fare_amount'], kde=True, ax=ax, bins=100, color='green')
ax.set_xlim(0, 100)
ax.set_title('出租车费用分布', fontsize=14)
ax.set_xlabel('Fare Amount ($)', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
fig.savefig(os.path.join(output_dir, 'fare_distribution.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print('[OK] 已生成: fare_distribution.png')

# 4. 距离与费用散点图
fig, ax = plt.subplots()
sns.scatterplot(x='trip_distance', y='fare_amount', data=df, ax=ax, alpha=0.3, color='blue')
ax.set_xlim(0, 30)
ax.set_ylim(0, 150)
ax.set_title('行程距离与费用关系', fontsize=14)
ax.set_xlabel('Trip Distance (miles)', fontsize=12)
ax.set_ylabel('Fare Amount ($)', fontsize=12)
fig.savefig(os.path.join(output_dir, 'distance_fare_scatter.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print('[OK] 已生成: distance_fare_scatter.png')

# 5. 支付方式分布
fig, ax = plt.subplots()
payment_mapping = {1: '信用卡', 2: '现金', 3: '其他'}
df['payment_desc'] = df['payment_type'].map(payment_mapping).fillna('未知')
df['payment_desc'].value_counts().plot(kind='pie', autopct='%1.1f%%', ax=ax, startangle=90, colors=sns.color_palette('Set3'))
ax.set_title('支付方式分布', fontsize=14)
ax.set_ylabel('')
fig.savefig(os.path.join(output_dir, 'payment_type_dist.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print('[OK] 已生成: payment_type_dist.png')

# 6. 相关性热力图
fig, ax = plt.subplots(figsize=(10, 8))
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax, fmt='.2f', square=True)
ax.set_title('变量相关性热力图', fontsize=14)
fig.savefig(os.path.join(output_dir, 'correlation_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print('[OK] 已生成: correlation_heatmap.png')

# 7. 不同时段费用箱线图
fig, ax = plt.subplots(figsize=(12, 6))
sns.boxplot(x='pickup_hour', y='fare_amount', data=df, ax=ax, palette='coolwarm')
ax.set_ylim(0, 100)
ax.set_title('不同时段费用分布', fontsize=14)
ax.set_xlabel('Hour of Day', fontsize=12)
ax.set_ylabel('Fare Amount ($)', fontsize=12)
fig.savefig(os.path.join(output_dir, 'fare_by_hour.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print('[OK] 已生成: fare_by_hour.png')

# 8. 每周各天平均费用
fig, ax = plt.subplots()
avg_fare = df.groupby('pickup_day_of_week')['fare_amount'].mean().reindex([0, 1, 2, 3, 4, 5, 6])
avg_fare.plot(kind='bar', ax=ax, color='orange')
ax.set_xticklabels(day_order)
ax.set_title('每周各天平均费用', fontsize=14)
ax.set_xlabel('Day of Week', fontsize=12)
ax.set_ylabel('Average Fare ($)', fontsize=12)
fig.savefig(os.path.join(output_dir, 'avg_fare_by_day.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print('[OK] 已生成: avg_fare_by_day.png')

# 9. 行程时长分布
fig, ax = plt.subplots()
sns.histplot(df['trip_duration'], kde=True, ax=ax, bins=100, color='purple')
ax.set_xlim(0, 120)
ax.set_title('行程时长分布', fontsize=14)
ax.set_xlabel('Trip Duration (minutes)', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
fig.savefig(os.path.join(output_dir, 'trip_duration_distribution.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print('[OK] 已生成: trip_duration_distribution.png')

# 10. 高峰期对比图
fig, ax = plt.subplots()
rush_hour_data = df.groupby('is_rush_hour')['fare_amount'].mean()
rush_hour_labels = ['非高峰期', '高峰期']
rush_hour_data.index = rush_hour_labels
rush_hour_data.plot(kind='bar', ax=ax, color=['skyblue', 'coral'])
ax.set_title('高峰期 vs 非高峰期平均费用', fontsize=14)
ax.set_xlabel('时段类型', fontsize=12)
ax.set_ylabel('Average Fare ($)', fontsize=12)
ax.tick_params(axis='x', rotation=0)
fig.savefig(os.path.join(output_dir, 'rush_hour_comparison.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print('[OK] 已生成: rush_hour_comparison.png')

print("-" * 40)
print()
print("=" * 60)
print("图表生成完成！")
print("=" * 60)
print()
print(f"所有图表已保存到: {os.path.abspath(output_dir)}\\")
print()
print("生成的图表列表:")
for i, filename in enumerate(sorted(os.listdir(output_dir)), 1):
    print(f"  {i}. {filename}")
print()
print("你可以使用以下方式查看图表:")
print("  1. 直接打开 figures/ 文件夹查看图片")
print("  2. 打开 analysis_report.html 查看交互式报告")
print()
