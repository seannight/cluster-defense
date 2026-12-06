# -*- coding: utf-8 -*-
"""数据加载模块：统一负责 CSV 读取、字段校验与归一化。
算法层只接收纯数值矩阵，与文件格式解耦——这是"可处理任意属性数目"的基础。
"""
import numpy as np                                    # 数值计算
import pandas as pd                                   # CSV 读取


def load_csv(path, label_column=None):
    """读取聚类数据文件。
    参数:
        path: CSV 文件路径（首行为表头）
        label_column: 标签列名；None 表示无标签（纯聚类场景）
    返回:
        X: (样本数, 属性数) 的浮点特征矩阵
        y: 标签数组（无标签时为 None）
        feature_names: 属性名列表
        ids: 样本编号列（存在"编号"列时返回，否则为行号）
    """
    df = pd.read_csv(path)                            # 读取 CSV 为 DataFrame
    y = None                                          # 默认无标签
    if label_column is not None:                      # 指定了标签列
        y = df[label_column].to_numpy()               # 抽出标签数组
        df = df.drop(columns=[label_column])          # 从特征中移除标签列
    ids = df['编号'].to_numpy() if '编号' in df.columns else np.arange(1, len(df) + 1)  # 样本编号
    if '编号' in df.columns:                          # 编号列不是特征
        df = df.drop(columns=['编号'])
    non_numeric = [c for c in df.columns if not np.issubdtype(df[c].dtype, np.number)]  # 校验数值性
    if non_numeric:                                   # 存在非数值属性则报错并指明列名
        raise ValueError(f'属性列必须为数值型，以下列无法解析: {non_numeric}')
    X = df.to_numpy(dtype=float)                      # 得到纯数值特征矩阵
    return X, y, list(df.columns), ids                # 返回四元组


def standardize(X):
    """Z-score 标准化：各属性减去均值、除以标准差。
    密度聚类对量纲敏感（eps 是距离阈值），多属性场景必须先消除量纲差异。"""
    X = np.asarray(X, dtype=float)                    # 类型统一
    mean = X.mean(axis=0)                             # 各属性均值
    std = X.std(axis=0)                               # 各属性标准差
    std[std == 0] = 1.0                               # 常数列防止除零
    return (X - mean) / std                           # 标准化结果
