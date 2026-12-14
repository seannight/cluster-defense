# -*- coding: utf-8 -*-
"""聚类评估指标模块。
两套互补的评估协议：
1) 基于类别对齐的 P/R/F1：先用匈牙利算法把簇编号与真实类别做最优一对一匹配，
   再按匹配结果计算宏平均查准率、查全率与 F1（与分类任务的定义一致）；
2) 基于样本对的 Pair-counting P/R/F1：把"两样本是否同类/同簇"视为二分类问题，
   无需任何匹配，天然对簇编号置换不变，是聚类外部评估的标准做法。
另附轮廓系数（内部指标，无需标签）。
"""
import numpy as np                                    # 数值计算
from itertools import combinations                    # 生成样本对组合
from scipy.optimize import linear_sum_assignment      # 匈牙利算法（求解最优二分匹配）
from sklearn.metrics import silhouette_score          # 轮廓系数（评估工具，非聚类算法）


def _contingency(true_labels, pred_labels):
    """构建列联表：行=真实类别，列=预测簇。"""
    true_ids = np.unique(true_labels)                 # 真实类别取值
    pred_ids = np.unique(pred_labels)                 # 预测簇取值
    table = np.zeros((len(true_ids), len(pred_ids)), dtype=int)  # 初始化计数矩阵
    for ti, tv in enumerate(true_ids):                # 遍历每个真实类别
        for pi, pv in enumerate(pred_ids):            # 遍历每个预测簇
            table[ti, pi] = np.sum((true_labels == tv) & (pred_labels == pv))  # 交集样本数
    return table, true_ids, pred_ids                  # 返回列联表与两侧取值


def aligned_prf(true_labels, pred_labels):
    """匈牙利匹配后的宏平均 P / R / F1。
    步骤：列联表 -> 匈牙利算法求总重合数最大的"类别-簇"一对一匹配 ->
    匹配上的对角块视为预测正确 -> 逐类别计算 P、R、F1 并取宏平均。"""
    true_labels = np.asarray(true_labels)             # 类型统一
    pred_labels = np.asarray(pred_labels)
    table, true_ids, pred_ids = _contingency(true_labels, pred_labels)  # 列联表
    cost = -table                                     # 匈牙利算法默认求最小代价，取负转为求最大重合
    row_idx, col_idx = linear_sum_assignment(cost)    # 求解最优匹配
    precisions, recalls, f1s = [], [], []             # 各类别指标容器
    for r, c in zip(row_idx, col_idx):                # 遍历匹配对（类别 r 对应簇 c）
        tp = table[r, c]                              # 真阳性：该类中被分进对应簇的样本数
        pred_total = table[:, c].sum()                # 预测为该簇的样本总数
        true_total = table[r, :].sum()                # 该类别的真实样本总数
        p = tp / pred_total if pred_total else 0.0    # 查准率 P = TP / 预测为该类的总数
        r_ = tp / true_total if true_total else 0.0   # 查全率 R = TP / 该类真实总数
        f1 = 2 * p * r_ / (p + r_) if (p + r_) else 0.0  # F1 = 2PR / (P + R)
        precisions.append(p); recalls.append(r_); f1s.append(f1)  # 收集各类别指标
    return (float(np.mean(precisions)),               # 宏平均查准率
            float(np.mean(recalls)),                  # 宏平均查全率
            float(np.mean(f1s)))                      # 宏平均 F1


def pairwise_prf(true_labels, pred_labels):
    """样本对计数（pair-counting）P / R / F1。
    将所有 C(n,2) 个样本对分为：同类同簇(TP)、异类同簇(FP)、同类异簇(FN)、异类异簇(TN)。
    该指标与簇编号如何对应无关，是聚类与真实划分一致性的严格度量。"""
    true_labels = np.asarray(true_labels)             # 类型统一
    pred_labels = np.asarray(pred_labels)             # 类型统一
    if len(true_labels) < 2 or len(pred_labels) < 2:  # 空数组或单样本时无样本对
        return 0.0, 0.0, 0.0
    table, _, _ = _contingency(true_labels, pred_labels)  # 复用列联表（行=真实类别，列=预测簇）
    table_f = table.astype(float)                     # 转浮点避免大样本组合数整数溢出
    comb2 = lambda c: c * (c - 1) / 2                 # 组合数公式 C(c, 2)
    tp = comb2(table_f).sum()                         # 同类同簇对数：各单元格内两两配对之和
    sum_pred = comb2(table_f.sum(axis=0)).sum()       # 预测同簇对数（TP + FP）：各预测簇列计数
    sum_true = comb2(table_f.sum(axis=1)).sum()       # 真实同类对数（TP + FN）：各真实类别行计数
    p = tp / sum_pred if sum_pred > 0 else 0.0        # 查准率：预测同簇的对中真实同类的比例
    r = tp / sum_true if sum_true > 0 else 0.0        # 查全率：真实同类的对中被找回的比例
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0      # F1 调和平均
    return float(p), float(r), float(f1)


def silhouette(X, labels):
    """轮廓系数：取值 [-1, 1]，越大说明簇内越紧、簇间越疏。
    噪声点（-1）参与计算时按普通样本处理；簇数不足 2 时返回 NaN。"""
    labels = np.asarray(labels)                       # 类型统一
    n_clusters = len(np.unique(labels[labels >= 0]))  # 有效簇数（不含噪声）
    if n_clusters < 2 or n_clusters >= len(X):        # 无法定义轮廓系数的情形
        return float('nan')
    return float(silhouette_score(np.asarray(X, dtype=float), labels))


def evaluate(true_labels, pred_labels, X):
    """一站式评估：返回包含全部指标的字典，供实验脚本与报告使用。"""
    ap, ar, af = aligned_prf(true_labels, pred_labels)      # 对齐后宏平均指标
    pp, pr, pf = pairwise_prf(true_labels, pred_labels)     # 样本对指标
    return {'P_aligned': ap, 'R_aligned': ar, 'F1_aligned': af,
            'P_pair': pp, 'R_pair': pr, 'F1_pair': pf,
            'silhouette': silhouette(X, pred_labels)}
