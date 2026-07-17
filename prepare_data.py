# -*- coding: utf-8 -*-
"""
prepare_data.py
===============
将两份股票 CSV 抽样为紧凑的浏览器数据文件 app_data.js。
- 按日期(Date)排序，保留时间序列结构用于时间序列划分。
- 按日期分层抽样，控制总量以保证浏览器端训练流畅。
- 缺失值用中位数填充；浮点保留 5 位有效数字以减小体积。
输出：window.STOCK_DATA = { stock: {...}, ret: {...} }
"""
import json
import pandas as pd
import numpy as np

SRC = "/Users/zhangxiao/Downloads"
OUT = "/Users/goodin/workbuddy/在线实习/task5_ml_classification/app_data.js"
TARGET_ROWS = 3500          # 每个数据集抽样目标行数
RANDOM_STATE = 42
rng = np.random.RandomState(RANDOM_STATE)

ID_COLS = ["Date", "Code"]


def prepare(csv_name, target_col, continuous, name, pos_meaning):
    df = pd.read_csv(f"{SRC}/{csv_name}")
    df["Date"] = pd.to_datetime(df["Date"])

    # 构造标签
    if continuous:
        df["label"] = (df[target_col] > 0).astype(int)
    else:
        df["label"] = df[target_col].astype(int)

    # 数值特征（剔除标识列与目标列）
    feat_cols = [c for c in df.columns
                 if c not in ID_COLS + [target_col, "label"]
                 and pd.api.types.is_numeric_dtype(df[c])]

    # 缺失值中位数填充
    for c in feat_cols:
        df[c] = df[c].fillna(df[c].median())

    # 按日期排序，分层抽样
    df = df.sort_values("Date").reset_index(drop=True)
    n = len(df)
    if n > TARGET_ROWS:
        frac = TARGET_ROWS / n
        parts = []
        for _, g in df.groupby("Date", sort=True):
            k = max(1, int(round(len(g) * frac)))
            parts.append(g.sample(n=min(k, len(g)), random_state=RANDOM_STATE))
        df = pd.concat(parts).sort_values("Date").reset_index(drop=True)

    dates = df["Date"].dt.strftime("%Y-%m-%d").tolist()
    labels = df["label"].astype(int).tolist()

    # 特征矩阵，5 位有效数字
    def r(x):
        if not np.isfinite(x):
            return 0.0
        return float(f"{x:.5g}")

    rows = [[r(v) for v in df.loc[i, feat_cols].tolist()] for i in range(len(df))]

    dist = {int(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}

    return {
        "name": name,
        "target": target_col,
        "pos_meaning": pos_meaning,
        "features": feat_cols,
        "dates": dates,
        "rows": rows,
        "labels": labels,
        "n_total_full": int(n),
        "n_sampled": len(df),
        "class_dist": dist,
        "date_list": sorted(set(dates)),
    }


def main():
    stock = prepare("model_data_stock.csv", "Y", False,
                    "股票财务因子选股", "Y=True (选中/合格标的)")
    ret = prepare("model_data.csv", "Next_Ret", True,
                  "股票收益率预测", "Next_Ret>0 (下期盈利)")

    data = {"stock": stock, "ret": ret}
    js = "window.STOCK_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(js)

    import os
    size = os.path.getsize(OUT) / 1024
    print(f"已生成 {OUT}  ({size:.1f} KB)")
    for key, d in data.items():
        print(f"  [{key}] {d['name']}: 抽样 {d['n_sampled']}/{d['n_total_full']} 行, "
              f"{len(d['features'])} 特征, 标签分布 {d['class_dist']}, 日期 {len(d['date_list'])} 个")


if __name__ == "__main__":
    main()
