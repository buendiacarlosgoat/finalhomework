"""
纽约出租车数据分析项目 - 核心模块
"""

from .data_loader import load_taxi_data, get_data_path
from .data_processor import (
    load_and_preprocess_data,
    preprocess_data,
    handle_missing_values,
    convert_datetime_columns,
    calculate_derived_features,
    filter_outliers,
    get_summary_statistics,
    aggregate_by_hour,
    aggregate_by_day
)
from .visualization import (
    save_figure,
    plot_distribution,
    plot_time_distribution,
    plot_day_of_week,
    plot_fare_distribution,
    plot_correlation_heatmap,
    plot_scatter_distance_fare,
    plot_boxplot_fare_by_hour,
    plot_payment_type_dist,
    plot_avg_fare_by_day
)

__all__ = [
    'load_taxi_data',
    'get_data_path',
    'load_and_preprocess_data',
    'preprocess_data',
    'handle_missing_values',
    'convert_datetime_columns',
    'calculate_derived_features',
    'filter_outliers',
    'get_summary_statistics',
    'aggregate_by_hour',
    'aggregate_by_day',
    'save_figure',
    'plot_distribution',
    'plot_time_distribution',
    'plot_day_of_week',
    'plot_fare_distribution',
    'plot_correlation_heatmap',
    'plot_scatter_distance_fare',
    'plot_boxplot_fare_by_hour',
    'plot_payment_type_dist',
    'plot_avg_fare_by_day'
]