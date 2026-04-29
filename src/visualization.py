"""
纽约出租车数据分析 - 可视化模块
"""

import matplotlib.pyplot as plt
import seaborn as sns
import os

FIGURES_PATH = os.path.join(os.path.dirname(__file__), '..', 'figures')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

def save_figure(fig, filename):
    """保存图表到figures目录"""
    os.makedirs(FIGURES_PATH, exist_ok=True)
    filepath = os.path.join(FIGURES_PATH, filename)
    fig.savefig(filepath, dpi=150, bbox_inches='tight')
    return filepath

def plot_distribution(data, column, title=None, filename=None):
    """绘制分布图"""
    fig, ax = plt.subplots()
    sns.histplot(data[column], kde=True, ax=ax)
    if title:
        ax.set_title(title)
    if filename:
        save_figure(fig, filename)
    return fig
