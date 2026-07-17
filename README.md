# AI 交易引擎 · 机器学习分类算法工作台

本项目包含 **两部分**：一个零代码的交互式机器学习分类工作台，以及一份 7 种分类模型的汇总对比分析报告。

## 目录结构

```
.
├── app.html                       # 第一部分：交互式工作台入口（直接用浏览器打开）
├── app.js                         # 工作台编排逻辑（9 步流程、训练、评估、导出）
├── ml.js                          # 纯前端机器学习核心（LR / DT / RF / KNN / NB / SVM / GBDT）
├── styles.css                     # 界面样式
├── app_data.js                    # 股票数据集（已预处理为紧凑 JSON，约 3500 行/集）
├── vendor/
│   └── chart.umd.min.js           # Chart.js 4.4.1（本地化，离线可用）
├── images/                        # 前置知识教学图 & 模型图解
├── model_analysis_report.html     # 第二部分：汇总分析报告（外部图片版，推荐打开）
├── model_analysis_report_offline.html  # 汇总分析报告（单文件离线版，图片内嵌 base64）
├── analysis_assets/               # 报告中的 20 张图表（PNG）
├── gen_analysis_report.py         # 生成汇总分析报告的脚本（Python / scikit-learn）
├── prepare_data.py                # 由原始 CSV 生成 app_data.js 的脚本
└── DESIGN.md                      # 产品设计文档
```

## 第一部分：交互式工作台

一个纯前端（无后端、无外部依赖）的 9 步实战工具，覆盖：
准备数据 → 构造标签 → 选择特征 → 时间序列划分 → 训练模型 → 预测 → 评估 → 特征重要性 → 保存结果。

- 支持 7 种模型多选对比：逻辑回归 / 决策树 / 随机森林 / KNN / 朴素贝叶斯 / 线性 SVM / GBDT。
- 所有计算在浏览器本地完成，数据不上传服务器。

**运行方式**（推荐用本地服务器，避免 `file://` 加载本地脚本的限制）：

```bash
cd <本目录>
python3 -m http.server 8000
# 浏览器打开 http://localhost:8000/app.html
```

## 第二部分：汇总分析报告

基于两份股票数据集，训练并调参 7 种分类模型，输出对比评估（Accuracy / Precision / Recall / F1 / AUC）、ROC 曲线、混淆矩阵、特征重要性 / 系数、参数关系与调参曲线。

- `model_analysis_report.html`：主报告（外部图片版，体积小、加载快），需同目录的 `analysis_assets/`。
- `model_analysis_report_offline.html`：单文件离线版（图片内嵌），可单独拷贝分发。

**重新生成报告**：

```bash
pip install pandas scikit-learn matplotlib numpy
python gen_analysis_report.py
```

## 数据说明

- `model_data_stock.csv`：股票财务因子选股（目标 Y，二分类）。
- `model_data.csv`：股票收益率预测（Next_Ret → 盈利 / 亏损二分类）。

报告中采用时间序列划分（按日期，约 70/30），避免未来信息泄露。
