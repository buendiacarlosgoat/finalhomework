# 纽约出租车数据分析项目

## 作者

李云迪 - [24345033] && 千问 && ChatGPT

## 人机协作报告

###
1.	AI 交互日志：
按模块记录关键 Prompt、AI 输出摘要及你的采用/修改/拒绝决策；重点记录 AI 犯错的案例（错在哪、如何发现、如何修正）；
QA功能:

**问题现象**：
运行 `python src/qa_system.py` 后，输入"5公里路程预估多少钱？"出现路径错误：
```
[ERROR] No such file or directory: 'd:\\vibecoding项目\\ 数据分析期末大作业\\src\\..\\figures\\figures\\fare_prediction.png'
```

**关键 Prompt 与 AI 输出摘要**：

| 轮次 | Prompt/用户输入 | AI 输出摘要 | 决策 |
|------|----------------|-----------|------|
| 1 | "请输入您的问题：5公里路程预估多少钱？" | 返回路径错误，提示 figures\\figures 重复 | 采用 - 确认问题存在 |
| 2 | "请查看 qa_system.py 和 visualization.py 的代码" | 读取了两个文件，发现路径拼接逻辑问题 | 采用 - 定位问题根因 |
| 3 | "修复路径重复问题" | 修改 `__init__` 中 `figures_dir` 定义；修改所有图表路径拼接 | 采用 - 修复所有路径拼接 |
| 4 | "修改 save_figure 函数" | 将 filename 参数改为 filepath，直接使用完整路径 | 修改 - 采纳核心思路，调整实现方式 |
| 5 | "运行测试验证" | 费用预测问题修复成功，图表路径正确 | 采用 |
| 6 | "哪个时段车费最高？问题错误识别" | 调整意图识别优先级，将"哪个时段"相关模式前置 | 采用 - 修复意图识别 |
| 7 | "运行" | QA 系统成功启动，所有测试通过 | 采用 |

**AI 犯错案例**：

| 错误描述 | 发现方式 | 修正方法 |
|---------|---------|---------|
| 路径重复拼接：`figures/figures/fare_prediction.png` | 测试时发现图表无法保存 | 修改 `visualization.py` 的 `save_figure` 函数，直接使用传入的完整路径 |
| 意图识别错误："哪个时段车费最高" 被识别为 fare_prediction | 测试输出发现回答内容与预期不符 | 调整 patterns 列表顺序，将"哪个时段"相关模式移到费用预测之前 |
| "总共有多少订单" 被识别为 demand 但无法正确回答 | 测试发现返回默认回复 | 调整 patterns 中 demand 的匹配优先级 |

---

2.	三阶段对比：选取一个典型功能，展示 Native 版（独立写）、Prompt 版（AI辅助）、Vibe 版（对话驱动）三个版本的代码差异，分析各自的效率与理解深度；

以 **意图识别与关键词提取** 功能为例，展示三个版本的差异：

**Native 版（独立编写）**：
```python
def _extract_keywords(self, question):
    keywords = {'intent': None, 'time_range': None, 'hour': None, ...}
    
    # 意图识别 - 使用 if-elif 链
    if '费用' in question or '价格' in question or '多少钱' in question:
        keywords['intent'] = 'fare_prediction'
    elif '时段' in question or '时间' in question:
        keywords['intent'] = 'time_query'
    elif '排名' in question or '对比' in question:
        keywords['intent'] = 'ranking'
    elif '需求' in question or '数量' in question:
        keywords['intent'] = 'demand'
    ...
    return keywords
```
特点：代码简洁直观，但扩展性差，关键词冲突时难以处理

**Prompt 版（AI辅助）**：
```python
# Prompt: "为出租车问答系统编写意图识别代码，支持费用预测、时段查询、排名对比、需求分析、分布统计、预测、统计七种意图"
def _extract_keywords(self, question):
    patterns = [
        (r'(费用|价格|多少钱)', 'fare_prediction'),
        (r'(时段|时间|几点)', 'time_query'),
        (r'(排名|对比)', 'ranking'),
        ...
    ]
    for pattern, intent in patterns:
        if re.search(pattern, question):
            keywords['intent'] = intent
            break
    return keywords
```
特点：使用正则模式更灵活，但初版未考虑优先级顺序

**Vibe 版（对话驱动）**：
```python
# 经过多轮对话迭代后的最终版本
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
```
特点：通过对话测试发现"哪个时段最高"被误识别为费用预测，持续调整优先级最终得到正确结果

**效率与理解深度对比**：

| 维度 | Native版 | Prompt版 | Vibe版 |
|------|---------|---------|--------|
| 开发速度 | 慢（需自行设计） | 快（AI生成框架） | 中（迭代优化） |
| 代码质量 | 一般（结构简单） | 较好（正则规范） | 好（经过测试验证） |
| 边界情况 | 难覆盖 | 部分覆盖 | 全面覆盖 |
| 可维护性 | 差 | 中 | 好 |
| 理解深度 | 依赖经验 | AI理解有限 | 人机协作深化 |


3.	反思：完成本次作业后，你对 AI 工具的能力边界有什么新的认识？（不少于 150 字）
    - 我主要使用的llm是 ChatGPT 和千问。使用的 vibe coding 工具是 TRAE。  我发现在处理复杂任务的时候，大模型总是会忘记前面的记忆。这导致任务后期要反复提示前面提到过的东西，说明在长文本的记忆模块还有提升空间。 而且，对于任务量较大、较复杂的项目时，可能会忽视掉一些任务，自行简化。这里就需要人为的干预。并且在同一个对话旁，我发现 AI的记忆空间被占用得越大，它的智能能力就会显著下降。在一些很简单的问题上，也没有办法顺利完成。 
    - 有时候，处理一些逻辑清晰明了的问题时，AI人员可能会采用更加复杂的方法，花费大量的 token，再去解决一些过于细微的细节问题。有时候会在这些细节中，因为一些错误不停地循环卡死了。这里就需要人为地对它进行一些提示，让它不要钻牛角尖。在做这个项目的时候，经常会因为一些这样的错误浪费时间。 
    - 我还发现 AI 工具在处理缺失值时，需要人工干预，这说明 AI 工具的能力仍然存在边界。


## 项目概述

本项目旨在分析纽约市出租车出行数据，探索出行模式、费用特征、支付方式分布等关键业务指标。

## 项目结构

```
├── data/                 # 数据文件目录
├── src/                  # 源代码目录
│   ├── __init__.py
│   ├── data_loader.py    # 数据加载模块
│   ├── data_processor.py # 数据处理模块
│   ├── visualization.py  # 可视化模块
│   ├── m3_prediction.py  # M3大模型预测模块
│   ├── model_comparison.py # 模型对比实验模块
│   └── qa_system.py      # 问答系统模块
├── notebooks/            # Jupyter笔记本
│   └── analysis.ipynb    # 数据分析报告
├── figures/              # 生成的图表保存目录
├── tests/                # 测试文件目录
├── .gitignore            # Git忽略配置
├── README.md             # 项目说明
└── requirements.txt      # Python依赖包
```

## 环境配置

### 安装依赖

```bash
pip install -r requirements.txt
```

### 依赖包列表

- pandas >= 2.0.0
- numpy >= 1.24.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- scikit-learn >= 1.3.0

## 主要功能

1. **数据加载与预处理**
   - 缺失值处理
   - 异常值过滤
   - 特征工程

2. **时间分布分析**
   - 小时分布
   - 星期分布
   - 高峰期识别

3. **费用分析**
   - 费用分布
   - 时段费用变化
   - 距离与费用关系

4. **M3大模型预测**
   - 基于线性回归的费用预测
   - 训练/测试集划分(8:2)
   - MAE/RMSE评估指标

5. **模型对比实验**
   - 线性回归 vs 随机森林
   - Loss曲线绘制
   - 性能对比分析

6. **问答系统**
   - 自然语言交互
   - 支持5种问题类型
   - 自动生成图表

## 使用方法

### 运行问答系统

```bash
python src/qa_system.py
```

### 运行对比实验

```bash
python src/model_comparison.py
```

## 问答系统支持的问题类型

| 类型 | 示例问题 |
|------|---------|
| 费用预测 | "5公里路程预估多少钱？" |
| 时段查询 | "早上8点平均车费是多少？" |
| 排名对比 | "哪个时段车费最高？" |
| 需求分析 | "总共有多少订单？" |
| 分布统计 | "车费的平均值是多少？" |

## 输出结果

分析完成后，结果将保存到：
- `figures/`: 生成的图表图片
- 控制台输出数字结论和图表路径

## 项目特色

- ✅ 完整的数据分析流程
- ✅ 丰富的可视化图表
- ✅ 自动化数据预处理
- ✅ M3大模型预测功能
- ✅ 模型对比实验
- ✅ 自然语言问答系统

## 许可证

MIT License

## 作者

[李云迪] - [24345033]