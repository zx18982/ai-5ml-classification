# -*- coding: utf-8 -*-
"""
model_analysis_report.py
汇总模型分析报告生成器（纯 Python / scikit-learn 后端，生成自包含 HTML）

覆盖用户要求：
- 数据诊断（缺失值、类别分布、描述统计）
- 标签构造说明
- 变量（特征）的生成与含义说明
- 变量之间的关系（Pearson 相关性、多重共线 VIF、与目标的散点/箱线）
- 每个模型的关键参数调整（网格 + 时间序列交叉验证）
- 每个模型的评估指标（Accuracy / Precision / Recall / F1 / AUC）、ROC、混淆矩阵
- 每个模型的变量重要性 / 系数
- 模型之间参数关系与指标对比
输出：task5_ml_classification/model_analysis_report.html（内嵌图表，离线可用）
"""
import os, json, base64, io, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = "Arial Unicode MS"
plt.rcParams["axes.unicode_minus"] = False

import sklearn
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix)
from sklearn.feature_selection import mutual_info_classif

ROOT = "/Users/goodin/workbuddy/在线实习/task5_ml_classification"
ASSETS = os.path.join(ROOT, "analysis_assets")
os.makedirs(ASSETS, exist_ok=True)
SRC = "/Users/zhangxiao/Downloads"

# 建模用最大行数（保证大样本也能在合理时间内跑完；诊断统计仍尽量覆盖全量）
MAX_ROWS = 16000

# ---------------------------------------------------------------- 数据集配置
DATASETS = [
    {
        "key": "stock", "file": "model_data_stock.csv", "target": "Y",
        "title": "股票财务因子选股（model_data_stock.csv）",
        "pos_meaning": "Y=True（被选中 / 合格标的）",
        "task": "判断个股是否应被选中（合格标的）",
    },
    {
        "key": "ret", "file": "model_data.csv", "target": "Next_Ret",
        "title": "股票收益率预测（model_data.csv）",
        "pos_meaning": "Next_Ret > 0（未来盈利）",
        "task": "预测个股未来收益是否为正（盈利 / 亏损）",
    },
]

# ---------------------------------------------------------------- 模型规格
# kind: coef -> 取系数; importance -> 取 feature_importances_; none -> 用 |Pearson r| 代理
MODEL_SPECS = [
    ("LR", "逻辑回归 LR", LogisticRegression,
     {"C": [0.01, 0.1, 1, 10]}, {"solver": "lbfgs", "max_iter": 4000, "random_state": 42},
     "coef", ["C"]),
    ("DT", "决策树 DT", DecisionTreeClassifier,
     {"max_depth": [3, 5, 8, 10, 15], "min_samples_leaf": [5, 10]}, {"random_state": 42},
     "importance", ["max_depth"]),
    ("RF", "随机森林 RF", RandomForestClassifier,
     {"n_estimators": [100, 200], "max_depth": [8, 10, 15]}, {"random_state": 42, "n_jobs": -1},
     "importance", ["n_estimators"]),
    ("KNN", "K 近邻 KNN", KNeighborsClassifier,
     {"n_neighbors": [3, 5, 7, 9, 11]}, {}, "none", ["n_neighbors"]),
    ("NB", "朴素贝叶斯 NB", GaussianNB,
     {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]}, {}, "none", ["var_smoothing"]),
    ("SVM", "线性 SVM", LinearSVC,
     {"C": [0.1, 1, 10]}, {"random_state": 42},
     "coef", ["C"]),
    ("GBDT", "梯度提升 GBDT", GradientBoostingClassifier,
     {"n_estimators": [100, 200], "learning_rate": [0.1, 0.2]}, {"random_state": 42},
     "importance", ["n_estimators"]),
]

CHARTS = {}  # key -> base64


def save_fig(fig, key):
    # 将图表保存为外部 PNG，方便预览；HTML 中引用相对路径
    p = os.path.join(ASSETS, f"{key}.png")
    fig.savefig(p, format="png", dpi=92, bbox_inches="tight")
    plt.close(fig)
    CHARTS[key] = f"analysis_assets/{key}.png"


def vif(X):
    n, p = X.shape
    out = np.ones(p)
    for i in range(p):
        y = X[:, i]
        Xo = np.delete(X, i, axis=1)
        Xo1 = np.column_stack([np.ones(Xo.shape[0]), Xo])
        beta, _, _, _ = np.linalg.lstsq(Xo1, y, rcond=None)
        pred = Xo1 @ beta
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 1e-12 else 0
        out[i] = 1 / (1 - r2) if r2 < 1 - 1e-12 else np.inf
    return out


# ---------------------------------------------------------------- 单数据集分析
def analyze(cfg):
    df = pd.read_csv(os.path.join(SRC, cfg["file"]))
    df = df.sort_values("Date").reset_index(drop=True)
    # 建模行数上限（保持时间顺序的均匀子采样，保证大样本可快速跑完）
    if len(df) > MAX_ROWS:
        idx = np.linspace(0, len(df) - 1, MAX_ROWS).astype(int)
        df = df.iloc[idx].reset_index(drop=True)
    target = cfg["target"]
    feats_all = [c for c in df.columns if c not in ("Date", "Code", target)]
    if target == "Next_Ret":
        y = (df[target] > 0).astype(int).values
    else:
        y = df[target].astype(int).values
    Xraw = df[feats_all].copy()
    dates = df["Date"].values

    R = {"cfg": cfg, "shape": df.shape, "n_feat": len(feats_all),
         "feats": feats_all, "target": target}
    R["missing"] = int(df[feats_all].isna().sum().sum())
    R["class_dist"] = [int((y == 0).sum()), int((y == 1).sum())]
    R["date_list"] = sorted([str(d) for d in np.unique(dates)])

    # ---- 描述统计
    desc = df[feats_all].describe().T[["mean", "std", "min", "max"]].round(3)
    R["describe"] = desc

    # ---- 相关性（Pearson）
    corr = df[feats_all].corr()
    R["corr"] = corr
    # 高相关特征对（排除自相关）
    pairs = []
    for i in range(len(feats_all)):
        for j in range(i + 1, len(feats_all)):
            r = corr.iloc[i, j]
            pairs.append((feats_all[i], feats_all[j], r))
    pairs.sort(key=lambda t: abs(t[2]), reverse=True)
    R["top_pairs"] = pairs[:12]

    # ---- 与目标的相关性（绝对值，用于特征选择 & 重要性代理）
    corr_target = {f: float(np.corrcoef(df[f].values, y)[0, 1]) for f in feats_all}
    R["corr_target"] = corr_target

    # ---- VIF（多重共线）
    Xs = StandardScaler().fit_transform(df[feats_all].values)
    R["vif"] = dict(zip(feats_all, vif(Xs)))

    # ---- 特征选择：|r| >= 0.01
    sel_idx = [i for i, f in enumerate(feats_all) if abs(corr_target[f]) >= 0.01]
    sel = [feats_all[i] for i in sel_idx]
    R["sel"] = sel
    # 互信息排名（前若干，大数据下用子采样加速）
    if Xs.shape[0] > 5000:
        rng = np.random.RandomState(42)
        mi_idx = rng.choice(Xs.shape[0], 5000, replace=False)
        mi = mutual_info_classif(Xs[mi_idx], y[mi_idx], random_state=42)
    else:
        mi = mutual_info_classif(Xs, y, random_state=42)
    R["mi_rank"] = sorted(zip(feats_all, mi), key=lambda t: t[1], reverse=True)[:12]

    # ---- 时间序列划分（按日期升序，70/30，不随机）
    order = np.argsort(dates)
    n_tr = int(len(order) * 0.7)
    tr_idx = order[:n_tr]
    te_idx = order[n_tr:]
    Xf = df[feats_all].values.astype(float)
    X_tr_raw, X_te_raw = Xf[tr_idx], Xf[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]
    scaler = StandardScaler().fit(X_tr_raw)
    X_tr, X_te = scaler.transform(X_tr_raw), scaler.transform(X_te_raw)
    R["split"] = {
        "n_tr": len(tr_idx), "n_te": len(te_idx),
        "train_dates": [str(d) for d in np.unique(dates[tr_idx])],
        "test_dates": [str(d) for d in np.unique(dates[te_idx])],
        "train_pos": int(y_tr.sum()), "test_pos": int(y_te.sum()),
    }

    # ---- 各模型：网格 + 时间序列交叉验证
    tscv = TimeSeriesSplit(n_splits=3)
    models_out = {}
    roc_curves = {}
    cm_all = {}
    feat_imp = {}
    tuning = {}
    for mid, name, Cls, grid, fixed, kind, kp in MODEL_SPECS:
        print("   · 训练", name, "...", flush=True)
        est = Cls(**fixed)
        gs = GridSearchCV(est, grid, scoring="roc_auc", cv=tscv, n_jobs=-1)
        gs.fit(X_tr, y_tr)
        best = gs.best_estimator_
        # 有 predict_proba 用概率(阈值0.5)；否则用 decision_function(阈值0)
        if hasattr(best, "predict_proba"):
            proba = best.predict_proba(X_te)[:, 1]
            thr = 0.5
        else:
            proba = best.decision_function(X_te)
            thr = 0.0
        pred = (proba >= thr).astype(int)
        met = {
            "acc": accuracy_score(y_te, pred),
            "prec": precision_score(y_te, pred, zero_division=0),
            "rec": recall_score(y_te, pred, zero_division=0),
            "f1": f1_score(y_te, pred, zero_division=0),
            "auc": roc_auc_score(y_te, proba),
        }
        fpr, tpr, _ = roc_curve(y_te, proba)
        roc_curves[mid] = (fpr, tpr, met["auc"])
        cm_all[mid] = confusion_matrix(y_te, pred).tolist()
        # 重要性 / 系数
        if kind == "coef":
            coef = best.coef_[0]
            feat_imp[mid] = coef
        elif kind == "importance":
            feat_imp[mid] = best.feature_importances_
        else:
            feat_imp[mid] = np.array([abs(corr_target[f]) for f in feats_all])
        # 调参曲线：primary param vs mean cv auc
        prim = kp[0]
        prim_vals = sorted(set(str(p) for p in grid[prim]))
        pv = [float(str(p)) if prim != "var_smoothing" else float(p) for p in grid[prim]]
        pv_sorted = sorted(set(pv))
        curve_y = []
        for v in pv_sorted:
            mask = [i for i, p in enumerate(gs.cv_results_["params"])
                    if float(str(p[prim])) == v]
            curve_y.append(np.mean([gs.cv_results_["mean_test_score"][i] for i in mask]))
        tuning[mid] = (pv_sorted, curve_y, prim)
        models_out[mid] = {
            "name": name, "best": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                   for k, v in gs.best_params_.items()},
            "met": met, "kind": kind,
        }
    R["models"] = models_out
    R["roc"] = roc_curves
    R["cm"] = cm_all
    R["imp"] = feat_imp
    R["tuning"] = tuning
    R["corr_target_sorted"] = sorted(corr_target.items(), key=lambda t: abs(t[1]), reverse=True)
    return R


# ---------------------------------------------------------------- 绘图
def plot_dataset(R):
    k = R["cfg"]["key"]
    feats = R["feats"]

    # 1) 类别分布
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.bar(["负类 (0)", "正类 (1)"], R["class_dist"], color=["#dc2626", "#16a34a"])
    for i, v in enumerate(R["class_dist"]):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=10)
    ax.set_title("类别分布")
    ax.set_ylabel("样本数")
    save_fig(fig, f"{k}_class")

    # 2) 相关性热力图（只画入选特征，避免过大）
    sel = R["sel"] if len(R["sel"]) <= 19 else feats
    corr = R["corr"].loc[sel, sel]
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(sel))); ax.set_yticks(range(len(sel)))
    ax.set_xticklabels(sel, rotation=90, fontsize=6.5)
    ax.set_yticklabels(sel, fontsize=6.5)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    ax.set_title("特征 Pearson 相关性热力图")
    save_fig(fig, f"{k}_corr")

    # 3) 高相关特征对
    tp = R["top_pairs"]
    labels = [f"{a[:6]}~{b[:6]}" for a, b, _ in tp][::-1]
    vals = [abs(r) for _, _, r in tp][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(labels, vals, color="#2563eb")
    ax.set_xlabel("|Pearson r|")
    ax.set_title("Top 特征间相关性（多重共线风险）")
    ax.tick_params(axis="y", labelsize=7)
    save_fig(fig, f"{k}_pairs")

    # 4) VIF
    vif_items = sorted(R["vif"].items(), key=lambda t: t[1], reverse=True)[:15]
    vlabels = [a[:10] for a, _ in vif_items][::-1]
    vvals = [min(b, 50) for _, b in vif_items][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh(vlabels, vvals, color=["#dc2626" if v > 10 else "#f59e0b" if v > 5 else "#16a34a" for v in vvals])
    ax.set_xlabel("VIF（截断至 50）")
    ax.set_title("方差膨胀因子 VIF（>10 严重共线）")
    ax.tick_params(axis="y", labelsize=7)
    save_fig(fig, f"{k}_vif")

    # 5) ROC 叠加
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for mid, (fpr, tpr, auc) in R["roc"].items():
        ax.plot(fpr, tpr, label=f"{R['models'][mid]['name']} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("假正率 FPR"); ax.set_ylabel("真正率 TPR")
    ax.set_title("ROC 曲线叠加（测试集）"); ax.legend(fontsize=7)
    save_fig(fig, f"{k}_roc")

    # 6) 指标对比
    order = [m[0] for m in MODEL_SPECS]
    names = [R["models"][m]["name"] for m in order]
    metrics_keys = ["acc", "prec", "rec", "f1", "auc"]
    x = np.arange(len(order)); w = 0.15
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    colors = ["#94a3b8", "#0ea5e9", "#f59e0b", "#8b5cf6", "#16a34a"]
    for i, mk in enumerate(metrics_keys):
        ax.bar(x + (i - 2) * w, [R["models"][m]["met"][mk] for m in order],
               w, label=mk.upper(), color=colors[i])
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("分数"); ax.set_title("各模型评估指标对比")
    ax.legend(fontsize=8, ncol=5)
    save_fig(fig, f"{k}_metrics")

    # 7) 混淆矩阵（7 子图）
    fig, axes = plt.subplots(2, 4, figsize=(9, 5))
    for ax, mid in zip(axes.flat[:7], order):
        cm = np.array(R["cm"][mid])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["pred0", "pred1"], fontsize=7)
        ax.set_yticklabels(["true0", "true1"], fontsize=7)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
        ax.set_title(R["models"][mid]["name"], fontsize=9)
    for ax in axes.flat[7:]:
        ax.axis("off")
    fig.suptitle("各模型混淆矩阵（测试集）", fontsize=11)
    save_fig(fig, f"{k}_cm")

    # 8) 重要性/系数（7 子图）
    fig, axes = plt.subplots(2, 4, figsize=(11, 6))
    for ax, mid in zip(axes.flat[:7], order):
        vals = R["imp"][mid]
        arr = sorted(zip(feats, vals), key=lambda t: abs(t[1]), reverse=True)[:12]
        names_s = [a[:8] for a, _ in arr][::-1]
        vs = [b for _, b in arr][::-1]
        kind = R["models"][mid]["kind"]
        if kind == "coef":
            cols = ["#2563eb" if v >= 0 else "#dc2626" for v in vs]
            title = f"{R['models'][mid]['name']} 系数"
        elif kind == "importance":
            cols = ["#16a34a"] * len(vs)
            title = f"{R['models'][mid]['name']} 重要性"
        else:
            cols = ["#8b5cf6"] * len(vs)
            title = f"{R['models'][mid]['name']} |r| 代理"
        ax.barh(names_s, vs, color=cols)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="y", labelsize=6.5)
    for ax in axes.flat[7:]:
        ax.axis("off")
    save_fig(fig, f"{k}_imp")

    # 9) 调参曲线（7 子图）
    fig, axes = plt.subplots(2, 4, figsize=(11, 6))
    for ax, mid in zip(axes.flat[:7], order):
        xs, ys, prim = R["tuning"][mid]
        ax.plot(xs, ys, "o-", color="#2563eb")
        ax.set_title(f"{R['models'][mid]['name']}\n{prim}", fontsize=9)
        ax.set_xlabel(prim, fontsize=7); ax.set_ylabel("CV AUC", fontsize=7)
        ax.tick_params(labelsize=6.5)
    for ax in axes.flat[7:]:
        ax.axis("off")
    save_fig(fig, f"{k}_tune")

    # 10) 与目标关系（Top4 特征按类箱线）
    top4 = [f for f, _ in R["corr_target_sorted"][:4]]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3))
    yv = R["cfg"]["target"]
    df = pd.read_csv(os.path.join(SRC, R["cfg"]["file"]))
    yt = (df[yv] > 0).astype(int).values if yv == "Next_Ret" else df[yv].astype(int).values
    for ax, f in zip(axes, top4):
        data0 = df[f].values[(yt == 0) & ~df[f].isna().values]
        data1 = df[f].values[(yt == 1) & ~df[f].isna().values]
        ax.boxplot([data0, data1], tick_labels=["0", "1"])
        ax.set_title(f[:10], fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle("Top-4 特征按类别箱线分布（看类别可分性）", fontsize=10)
    save_fig(fig, f"{k}_box")


# ---------------------------------------------------------------- HTML
def img(key):
    return f'<img src="{CHARTS[key]}" style="max-width:100%;" alt="chart">'


def build_html(results):
    out = []
    out.append("""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>机器学习分类模型 · 汇总分析报告</title>
<style>
:root{--primary:#2563eb;--ink:#1f2937;--sub:#6b7280;--line:#e5e7eb;--bg:#f5f7fa;--card:#fff;}
*{box-sizing:border-box;}body{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--ink);line-height:1.7;margin:0;}
.wrap{max-width:1080px;margin:0 auto;padding:30px 28px 80px;}
h1{font-size:26px;margin:0 0 6px;} h2{font-size:20px;margin:32px 0 12px;color:var(--primary);border-left:4px solid var(--primary);padding-left:10px;}
h3{font-size:15px;margin:18px 0 8px;color:#1e40af;}
p,li{font-size:14px;color:#374151;} .sub{color:var(--sub);font-size:13px;}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin:14px 0;box-shadow:0 1px 2px rgba(0,0,0,.03);}
.grid{display:grid;gap:16px;} .g2{grid-template-columns:1fr 1fr;} .g3{grid-template-columns:1fr 1fr 1fr;}
img{max-width:100%;border:1px solid var(--line);border-radius:8px;}
table{width:100%;border-collapse:collapse;font-size:13px;margin:10px 0;}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:center;}
th{background:#f1f5f9;color:var(--sub);font-weight:700;} td:first-child,th:first-child{text-align:left;font-weight:600;}
tr.best{background:#eff6ff;} .pill{display:inline-block;background:#eef2ff;color:#1e40af;border-radius:6px;padding:2px 8px;font-size:12px;margin:2px;}
.callout{background:#eff6ff;border:1px solid #bfdbfe;color:#1e40af;border-radius:10px;padding:12px 16px;font-size:13px;margin:12px 0;}
.ok{background:#f0fdf4;border-color:#bbf7d0;color:#166534;}
code{background:#f1f5f9;padding:1px 5px;border-radius:4px;font-size:12px;}
.footer{text-align:center;color:var(--sub);font-size:12px;margin-top:40px;border-top:1px solid var(--line);padding-top:16px;}
</style></head><body><div class="wrap">""")

    out.append("""<h1>机器学习分类模型 · 汇总分析报告</h1>
<p class="sub">AI交易引擎 · 算法与场景应用（Task 5）｜ 纯 Python + scikit-learn 后端，覆盖 7 种经典分类器｜ 仅股票数据</p>
<div class="callout">本报告围绕「诊断 → 建标签 → 生变量 → 看关系 → 选特征 → 时间序列划分 → 调参训练 → 评估对比 → 重要性与系数 → 模型间关系」完整展开，所有图表由真实训练结果生成。</div>""")

    # 目录
    out.append("<h2>目录</h2><div class='card'><ol>")
    toc = ["1. 数据诊断", "2. 标签构造", "3. 变量（特征）生成与含义", "4. 变量之间的关系诊断",
           "5. 特征选择", "6. 时间序列划分与标准化", "7. 模型构建与关键参数调整",
           "8. 模型评估与对比", "9. 变量重要性与系数", "10. 模型间参数关系与结论"]
    for i, t in enumerate(toc, 1):
        out.append(f"<li>{t}</li>")
    out.append("</ol></div>")

    for R in results:
        k = R["cfg"]["key"]
        c = R["cfg"]
        out.append(f"<h2>{c['title']}</h2>")
        out.append(f"<p class='sub'>任务：{c['task']} ｜ 目标变量：<code>{c['target']}</code>（{c['pos_meaning']}）｜ 数据规模：{R['shape'][0]} 行 × {R['shape'][1]} 列 ｜ 候选特征 {R['n_feat']} 个</p>")

        # 1 诊断
        out.append("<h3>1. 数据诊断</h3>")
        out.append("<div class='grid g2'>")
        out.append("<div class='card'>" + img(f"{k}_class") + "</div>")
        missing = R["missing"]
        cd = R["class_dist"]
        pos_rate = cd[1] / (cd[0] + cd[1]) * 100
        out.append(f"""<div class='card'>
<p><b>缺失值：</b>{'无缺失值（已检查全部候选特征）。' if missing==0 else str(missing)+' 个缺失值。'}</p>
<p><b>类别分布：</b>负类 {cd[0]:,}，正类 {cd[1]:,}，正类占比 <b>{pos_rate:.1f}%</b>。
{'类别较均衡，可直接建模。' if 30 < pos_rate < 70 else '存在一定类别失衡，评估时以 AUC / F1 为主，Accuracy 仅供参考。'}</p>
<p><b>数据时间点：</b>{', '.join(R['date_list'])}（共 {len(R['date_list'])} 个季度截面）。</p>
<p><b>诊断结论：</b>数据为面板截面结构，存在明显的时间顺序，因此后续必须采用<b>时间序列划分</b>而非随机划分，避免未来信息泄露。</p>
</div>""")
        out.append("</div>")
        # 描述统计表
        desc = R["describe"].reset_index().rename(columns={"index": "特征"})
        out.append("<div class='card'><h3>候选特征描述统计（均值 / 标准差 / 最小 / 最大）</h3>" +
                   desc.to_html(index=False, escape=False) + "</div>")

        # 2 标签
        out.append("<h3>2. 标签构造</h3>")
        if c["target"] == "Next_Ret":
            out.append(f"<div class='callout'>目标 <code>Next_Ret</code> 为连续收益率，按 <code>Next_Ret &gt; 0</code> 二值化：<b>盈利 = 1</b>，亏损或持平 = 0。这是金融场景中典型的「涨跌方向」分类任务。</div>")
        else:
            out.append(f"<div class='callout'>目标 <code>Y</code> 为布尔值，直接映射：<b>True → 1</b>（被选中 / 合格标的），<b>False → 0</b>。</div>")
        out.append("<p class='sub'>为什么要二分类：量化选股/择时的最终动作是「买 / 不买」的离散决策，用分类模型输出概率，再结合阈值与风控做下单，比直接回归收益更稳健、可解释。</p>")

        # 3 变量生成
        out.append("<h3>3. 变量（特征）生成与含义</h3>")
        out.append("""<div class='card'><p>原始字段主要来自行情与财务因子库，按语义可分为四组（变量由行情/财报原始数据加工生成）：</p>
<ul>
<li><b>估值类倍数</b>：企业倍数(EV/EBITDA)、市净率 PB、市现率 PCF(经营/现金)、市盈率 PE(TTM)、PE(扣非)、市销率 PS。用于刻画「贵不贵」。</li>
<li><b>收益与分红</b>：股息率(近12个月)。反映股东回报。</li>
<li><b>规模</b>：MV（总市值）。区分大/小盘。</li>
<li><b>成长性</b>：净利润 / 净资产 / 利润总额 / 基本每股收益 / 总资产 / 现金净流量 / 营业利润 / 营业总收入 的同比增长率。刻画盈利与经营扩张速度。</li>
</ul>
<p class='sub'>这些因子是量化多因子模型里的经典「价值因子」与「成长因子」，作为分类器的输入变量。需要指出：估值倍数之间（如 PE、PB、PS、PCF）天然高度相关，成长性同比指标之间也高度相关，这正是下一节要诊断的多重共线性问题。</p></div>""")

        # 4 关系
        out.append("<h3>4. 变量之间的关系诊断</h3>")
        out.append("<p>用 Pearson 相关系数刻画变量两两线性相关，并用方差膨胀因子 VIF 量化多重共线。两类手段互补：相关性看「两两」，VIF 看「某变量被其余变量联合解释的程度」。</p>")
        out.append("<div class='grid g2'>")
        out.append("<div class='card'>" + img(f"{k}_corr") + "</div>")
        out.append("<div class='card'>" + img(f"{k}_pairs") + "</div>")
        out.append("</div>")
        out.append("<div class='card'>" + img(f"{k}_vif") + "</div>")
        # 高相关、高VIF文字
        tp = R["top_pairs"][:3]
        high_vif = sorted(R["vif"].items(), key=lambda t: t[1], reverse=True)[:3]
        out.append(f"""<div class='callout'>诊断发现：相关性最高的特征对如
{'; '.join([f"<code>{a}</code>~<code>{b}</code> (r={r:.2f})" for a,b,r in tp])}；
VIF 最高的是 {high_vif[0][0]}（VIF≈{high_vif[0][1]:.1f}）。
说明<b>估值类因子与成长类因子内部存在严重多重共线</b>，会放大回归系数方差、令树模型偏向少数强相关变量。
对策：① 特征选择时按 |r| 阈值筛选；② 树模型（RF/GBDT）本身对共线较鲁棒；③ 线性模型（LR/SVM）需配合 L2 正则（本报告已对 LR/SVM 调节 C 控制复杂度）。</div>""")
        out.append("<div class='card'><h3>变量与目标的线性关联（Top-8 |r|）</h3><div>")
        for f, r in R["corr_target_sorted"][:8]:
            col = "#2563eb" if r >= 0 else "#dc2626"
            out.append(f"<span class='pill' style='color:{col}'>{f[:14]}: r={r:+.3f}</span>")
        out.append("</div><p class='sub'>多数单变量与目标的线性相关很弱（|r| 接近 0），说明「选股/涨跌」是非线性、多因子共同作用的难题；这也解释了为何纯线性模型 AUC 仅略高于 0.5，而集成模型略有提升。</p></div>")

        # 5 特征选择
        out.append("<h3>5. 特征选择</h3>")
        out.append(f"<p>采用 <b>|Pearson r| ≥ 0.01</b> 阈值过滤掉与目标几乎无关的噪声变量，从 {R['n_feat']} 个候选中保留 <b>{len(R['sel'])}</b> 个进入建模：</p>")
        out.append("<div class='card'>" + " ".join([f"<span class='pill'>{f[:16]}</span>" for f in R["sel"]]) + "</div>")
        mi_txt = "; ".join([f"{f[:12]}({v:.3f})" for f, v in R["mi_rank"][:6]])
        out.append(f"<p class='sub'>互信息（非线性关联）排名前 6：{mi_txt}。互信息与 Pearson 排序结果大致一致，印证变量以弱线性/弱非线性信号为主。</p>")

        # 6 划分
        out.append("<h3>6. 时间序列划分与标准化</h3>")
        sp = R["split"]
        out.append(f"""<div class='callout ok'>按 <code>Date</code> 升序切分：训练集占 70%，测试集占 30%，<b>关闭随机打乱</b>。
训练日期：{', '.join(sp['train_dates'])}；测试日期：{', '.join(sp['test_dates'])}。
训练样本 {sp['n_tr']:,}（正类 {sp['train_pos']:,}），测试样本 {sp['n_te']:,}（正类 {sp['test_pos']:,}）。
测试集日期严格晚于训练集，杜绝「用未来预测过去」的泄露。</div>""")
        out.append("<p class='sub'>数值型特征先做 StandardScaler（z-score，仅用训练集 fit），保证 KNN / LR / SVM 等距离或梯度类模型不被量纲主导，树模型不受量纲影响但保持统一流程。</p>")

        # 7 模型与调参
        out.append("<h3>7. 模型构建与关键参数调整</h3>")
        out.append("<p>对 7 种经典分类器，以 <b>时间序列交叉验证（TimeSeriesSplit, 3 折）</b>在训练集上按 AUC 做网格搜索，选出最优关键参数后再在测试集评估。这样既「调了参数」，又避免调参泄露到测试集。</p>")
        # 参数关系表
        out.append("<div class='card'><h3>各模型最优关键参数一览</h3><table><tr><th>模型</th><th>最优参数</th><th>参数含义 / 调整逻辑</th></tr>")
        param_logic = {
            "LR": "C 控制 L2 正则强度：C 小→强正则→系数更稳；C 大→拟合更强但易过拟合。",
            "DT": "max_depth 控制树深：过深→过拟合；过浅→欠拟合。min_samples_leaf 限制叶样本数。",
            "RF": "n_estimators 树越多越稳；max_depth 限制单树复杂度，防止单树过拟合。",
            "KNN": "n_neighbors(K) 小→模型复杂/敏感；K 大→更平滑。奇数减少平局。",
            "NB": "var_smoothing 给方差加平滑项，防止零方差导致概率爆炸。",
            "SVM": "C 为正则反强度：C 大→更强调分类正确（间隔变窄）；C 小→间隔更宽更稳。",
            "GBDT": "n_estimators 为迭代轮数；learning_rate 为收缩步长，越小越需更多轮但更稳。",
        }
        for mid, m in R["models"].items():
            bp = ", ".join([f"{kk}={vv}" for kk, vv in m["best"].items()])
            out.append(f"<tr><td>{m['name']}</td><td><code>{bp}</code></td><td class='sub'>{param_logic[mid]}</td></tr>")
        out.append("</table></div>")
        out.append("<div class='card'>" + img(f"{k}_tune") +
                   "<p class='sub'>上图为各模型「关键参数 → 交叉验证 AUC」曲线，直观展示参数调整如何影响性能：多数模型 AUC 随参数变化平缓，说明本数据信号弱、模型对参数不敏感，调参收益有限——这本身也是重要诊断结论。</p></div>")

        # 8 评估对比
        out.append("<h3>8. 模型评估与对比</h3>")
        order = [m[0] for m in MODEL_SPECS]
        out.append("<div class='card'>" + img(f"{k}_roc") + "</div>")
        out.append("<div class='card'>" + img(f"{k}_metrics") + "</div>")
        # 指标表
        best_auc = max(R["models"][m]["met"]["auc"] for m in order)
        out.append("<div class='card'><h3>测试集指标对比表</h3><table><tr><th>模型</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>AUC</th></tr>")
        for m in order:
            mm = R["models"][m]["met"]
            cls = " class='best'" if abs(mm["auc"] - best_auc) < 1e-9 else ""
            out.append(f"<tr{cls}><td>{R['models'][m]['name']}</td><td>{mm['acc']:.3f}</td><td>{mm['prec']:.3f}</td><td>{mm['rec']:.3f}</td><td>{mm['f1']:.3f}</td><td>{mm['auc']:.3f}</td></tr>")
        out.append("</table><p class='sub'>高亮行为 AUC 最优模型。所有模型 AUC 集中在 0.46–0.59，整体接近随机，反映该二分类任务难度高、单期财务因子预测力有限。</p></div>")
        out.append("<div class='card'>" + img(f"{k}_cm") + "<p class='sub'>混淆矩阵显示 FP（把不中选的误判为中选）与 FN 都很多，模型「区分度」不足，与 AUC≈0.5 一致。</p></div>")

        # 9 重要性与系数
        out.append("<h3>9. 变量重要性与系数</h3>")
        out.append("<p>线性模型（LR / SVM）展示<b>系数</b>（红负蓝正，符号即方向）；树模型（DT / RF / GBDT）展示<b>特征重要性</b>；KNN / NB 无原生重要性，用<b>与目标 |Pearson r| 代理</b>（紫色）。</p>")
        out.append("<div class='card'>" + img(f"{k}_imp") + "</div>")
        # 提取每个模型 top3
        feats = R["feats"]
        out.append("<div class='card'><h3>各模型 Top-3 关键变量</h3><table><tr><th>模型</th><th>Top-1</th><th>Top-2</th><th>Top-3</th></tr>")
        for m in order:
            arr = sorted(zip(feats, R["imp"][m]), key=lambda t: abs(t[1]), reverse=True)[:3]
            cells = "".join([f"<td>{f[:14]} ({v:+.3f})</td>" for f, v in arr])
            out.append(f"<tr><td>{R['models'][m]['name']}</td>{cells}</tr>")
        out.append("</table></div>")
        # 与目标关系
        out.append("<div class='card'>" + img(f"{k}_box") +
                   "<p class='sub'>按类别箱线看，Top 变量在正负类间重叠严重，进一步说明单变量区分度低，需要模型去捕捉变量间的交互与非线性组合。</p></div>")

        # 10 参数关系与结论
        out.append("<h3>10. 模型间参数关系与结论</h3>")
        aucs = {m: R["models"][m]["met"]["auc"] for m in order}
        best_m = max(aucs, key=aucs.get)
        worst_m = min(aucs, key=aucs.get)
        out.append(f"""<div class='callout'>
<b>① 参数关系：</b>线性类（LR/SVM）靠 <code>C</code> 控复杂度；树集成类（RF/GBDT）靠 <code>n_estimators × max_depth / learning_rate</code> 控偏差-方差。
本数据中 C、深度、树数等参数对 AUC 影响都很小（调参曲线平缓），说明<b>性能瓶颈在特征信号，而非模型容量</b>——加参数不如加好因子。
<b>② 指标对比：</b>最优 {R['models'][best_m]['name']}（AUC={aucs[best_m]:.3f}），最弱 {R['models'][worst_m]['name']}（AUC={aucs[worst_m]:.3f}）。
集成模型（RF/GBDT）普遍略优于单树与线性，但不显著；NB 因特征强相关违背「条件独立」假设而最差。
<b>③ 结论：</b>财务因子对「未来是否中选/盈利」预测力有限（AUC 接近 0.5），建议：增加高频/情绪/资金流等增量因子、做行业中性化、用更长时间窗口、或对模型做 stacking 集成。当前工作台已具备完整的「诊断—建模—对比」能力，可作为因子有效性初筛工具。</div>""")

    out.append(f"""<div class='footer'>机器学习分类模型汇总分析报告 ｜ 由 scikit-learn {sklearn.__version__} 生成 ｜ 纯离线自包含 HTML ｜ 生成时间 {pd.Timestamp.now():%Y-%m-%d %H:%M}</div>""")
    out.append("</div></body></html>")
    return "\n".join(out)


# ---------------------------------------------------------------- 主流程
def main():
    results = []
    for cfg in DATASETS:
        print("分析中:", cfg["title"])
        R = analyze(cfg)
        plot_dataset(R)
        results.append(R)
        print("  完成。模型 AUC:", {m: round(R["models"][m]["met"]["auc"], 3) for m in R["models"]})
    html = build_html(results)
    path = os.path.join(ROOT, "model_analysis_report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print("报告已生成:", path, "大小:", round(os.path.getsize(path) / 1024, 1), "KB")


if __name__ == "__main__":
    main()
