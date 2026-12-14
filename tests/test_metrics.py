# -*- coding: utf-8 -*-
"""样本对指标 pairwise_prf 向量化实现的等价性与性能测试。
内置原双重循环参考实现，确保向量化结果在数学定义上完全一致。
"""
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent       # 项目根目录
sys.path.insert(0, str(ROOT / 'src'))               # 让测试可以直接 import src 下的模块

from metrics import pairwise_prf                    # noqa: E402


def _reference_pairwise_prf(true_labels, pred_labels):
    """原双重循环参考实现：枚举所有无序样本对统计 TP / FP / FN。"""
    true_labels = np.asarray(true_labels)
    pred_labels = np.asarray(pred_labels)
    tp = fp = fn = 0
    for i, j in combinations(range(len(true_labels)), 2):
        same_true = true_labels[i] == true_labels[j]
        same_pred = pred_labels[i] == pred_labels[j]
        if same_true and same_pred:
            tp += 1
        elif not same_true and same_pred:
            fp += 1
        elif same_true and not same_pred:
            fn += 1
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return float(p), float(r), float(f1)


def _generate_random_cases() -> list[tuple[np.ndarray, np.ndarray]]:
    """生成 30 组覆盖噪声、单簇、全噪声、字符串标签与极短长度的随机标签对。"""
    rng = np.random.default_rng(20261214)
    cases = [
        (np.array([]), np.array([])),                          # 空数组
        (np.array([0]), np.array([0])),                        # 单样本
        (np.array([1, 1]), np.array([0, 0])),                  # 2 样本完全匹配
        (np.array([1, 2]), np.array([0, 0])),                  # 2 样本误并
        (np.zeros(20, dtype=int), rng.integers(0, 3, 20)),     # 真实单簇
        (rng.integers(0, 3, 20), np.zeros(20, dtype=int)),     # 预测单簇
        (rng.integers(0, 3, 20), np.full(20, -1)),             # 预测全为噪声
        (np.full(20, -1), rng.integers(0, 3, 20)),             # 真实全为噪声
        (np.full(15, -1), np.full(15, -1)),                    # 双方全为噪声
        (np.array(['猫', '狗', '猫', '鸟', '狗', '猫']),          # 中文字符串标签
         np.array(['x', 'x', 'y', 'z', 'z', 'y'])),
        (np.array([0, 1, 0, 1, 1, 0]), np.array([0, 1, 1, 1, 0, 0])),  # 完美 1:1 匹配
        (np.array([0, 1, 2, 0, 1, 2]), np.array([2, 1, 0, 2, 1, 0])),  # 簇编号置换不变性
    ]
    for idx in range(18):                                      # 补足至 30 组随机规模用例
        n = int(rng.integers(3, 90))
        n_true = int(rng.integers(1, 6))
        n_pred = int(rng.integers(1, 7))
        true_labels = rng.integers(0, n_true, size=n)
        pred_labels = rng.integers(0, n_pred, size=n)
        if idx % 3 == 0:                                       # 约 1/3 用例注入 -1 噪声
            pred_labels[rng.random(n) < 0.25] = -1
            true_labels[rng.random(n) < 0.1] = -1
        if idx % 4 == 0:                                       # 部分用例使用字符串簇标签
            true_labels = np.array([f'类{c}' for c in true_labels], dtype=object)
            pred_labels = np.array([f'簇{c}' for c in pred_labels], dtype=object)
        cases.append((true_labels, pred_labels))
    return cases


@pytest.mark.parametrize('case_idx', range(30))
def test_pairwise_prf_matches_reference(case_idx):
    """30 组随机与边界用例：向量化结果与双重循环参考实现最大误差 < 1e-12。"""
    true_labels, pred_labels = _generate_random_cases()[case_idx]
    expected = _reference_pairwise_prf(true_labels, pred_labels)
    actual = pairwise_prf(true_labels, pred_labels)
    assert isinstance(actual, tuple) and len(actual) == 3
    assert all(isinstance(v, float) for v in actual)  # 保持原返回类型为 Python float
    max_err = max(abs(a - e) for a, e in zip(actual, expected))
    assert max_err < 1e-12, f'第 {case_idx} 组误差 {max_err} 超限: actual={actual}, expected={expected}'


def test_pairwise_prf_performance_1000_samples():
    """1000 行含噪声数据的样本对指标计算耗时应小于 0.2 秒。"""
    rng = np.random.default_rng(42)
    n = 1000
    true_labels = rng.integers(0, 5, size=n)
    pred_labels = rng.integers(0, 8, size=n)
    pred_labels[rng.random(n) < 0.15] = -1            # 15% 噪声点
    pairwise_prf(true_labels[:50], pred_labels[:50])  # 预热一次，排除导入抖动
    start = time.perf_counter()
    actual = pairwise_prf(true_labels, pred_labels)
    elapsed = time.perf_counter() - start
    expected = _reference_pairwise_prf(true_labels, pred_labels)
    assert max(abs(a - e) for a, e in zip(actual, expected)) < 1e-12
    assert elapsed < 0.2, f'1000 行计算耗时 {elapsed:.4f}s，超过 0.2s 上限'
