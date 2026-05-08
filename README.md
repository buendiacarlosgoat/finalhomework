# 纽约出租车数据分析项目

## 项目概述

本项目旨在分析纽约市出租车出行数据，探索出行模式、费用特征、支付方式分布等关键业务指标。

## 项目结构

```
├── data/                 # 数据文件目录
│   └── [放置你的数据文件]
├── src/                  # 源代码目录
│   ├── __init__.py
│   ├── data_loader.py    # 数据加载模块
│   ├── data_processor.py # 数据处理模块
│   └── visualization.py  # 可视化模块
├── notebooks/            # Jupyter笔记本
│   └── analysis.ipynb    # 数据分析报告
├── tests/                # 测试文件目录
│   └── __init__.py
├── figures/              # 生成的图表保存目录
├── output/               # 分析结果输出目录
├── .gitignore            # Git忽略配置
├── README.md             # 项目说明
└── requirements.txt      # Python依赖包
```

## 环境设置

### 安装依赖

```bash
pip install -r requirements.txt
```

### 依赖包列表

- pandas >= 2.0.0
- numpy >= 1.24.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- jupyter >= 1.0.0
- scikit-learn >= 1.3.0
- plotly >= 5.15.0
- folium >= 0.14.0

## 数据获取

纽约出租车数据可以从以下官方渠道获取：

### 官方数据源

1. **NYC Taxi & Limousine Commission (TLC)**
   - 网址: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
   - 数据格式: CSV/Parquet
   - 数据类型: Yellow Taxi, Green Taxi, For-Hire Vehicle (FHV)

### 数据字段说明

主要字段：
- `tpep_pickup_datetime`: 上车时间
- `tpep_dropoff_datetime`: 下车时间
- `passenger_count`: 乘客数量
- `trip_distance`: 行程距离（英里）
- `fare_amount`: 费用（美元）
- `payment_type`: 支付方式 (1=信用卡, 2=现金, 3=其他)
- `PULocationID`: 上车区域ID
- `DOLocationID`: 下车区域ID

### 示例数据

如果没有实际数据，笔记本中包含模拟数据生成代码，可以直接运行查看分析流程。

## 使用方法

### 运行分析笔记本

```bash
cd notebooks/
jupyter notebook analysis.ipynb
```

### 主要分析内容

1. **数据加载与预处理**
   - 缺失值处理
   - 异常值过滤
   - 衍生特征计算

2. **时间分布分析**
   - 小时分布
   - 星期分布
   - 高峰期识别

3. **费用分析**
   - 费用分布
   - 时段费用差异
   - 距离与费用关系

4. **支付方式分析**
   - 支付方式分布
   - 不同支付方式的特征

5. **高峰期对比分析**
   - 高峰期与非高峰期差异
   - 拥堵影响评估

## 模块说明

### src/data_loader.py
数据加载模块，提供数据文件加载功能。

### src/data_processor.py
数据处理模块，包含：
- 数据清洗
- 特征工程
- 数据聚合

### src/visualization.py
可视化模块，提供多种图表绘制功能。

## 输出结果

分析完成后，结果将保存到以下位置：
- `figures/`: 生成的图表图片
- `output/`: 处理后的数据和统计摘要

## 项目特点

- 📊 完整的数据分析流程
- 🎨 丰富的可视化图表
- 🧹 自动化数据预处理
- 📝 详细的分析报告模板

## 许可证

MIT License

## 作者

[你的姓名] - [你的邮箱]
