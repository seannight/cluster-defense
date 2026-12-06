# -*- coding: utf-8 -*-
"""DBSCAN 密度聚类算法：从零实现（不依赖 sklearn 聚类模块）
对应教材：《机器学习》（周志华）第 9 章 9.3 节密度聚类，DBSCAN 伪代码的逐行落地。
支持任意属性数目（n 维样本），记录簇扩张过程，供过程可视化回放。
核心概念：eps 邻域、核心对象（MinPts）、密度直达/可达/相连、噪声点。
"""
import numpy as np                                    # 数值计算库


class DBSCAN:
    """DBSCAN（基于密度的带噪声空间聚类）聚类器。"""

    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps                                # 邻域半径 eps
        self.min_samples = min_samples                # 核心对象阈值 MinPts（含自身）
        self.labels_ = None                           # 簇标签：-1 表示噪声点
        self.core_sample_indices_ = None              # 核心对象的下标数组
        self.history_ = []                            # 过程快照：[{labels, frontier, seed}]
        self.n_clusters_ = 0                          # 实际发现的簇数

    def _region_query(self, dist, i):
        """返回样本 i 的 eps 邻域内所有样本的下标（密度直达集合）。"""
        return np.where(dist[i] <= self.eps)[0]       # 距离不超过 eps 即视为邻域成员

    def fit(self, X, record=False):
        """训练入口：按 DBSCAN 伪代码执行，record=True 时记录扩张过程。"""
        X = np.asarray(X, dtype=float)                # 统一转为浮点数组
        n = len(X)                                    # 样本总数
        diff = X[:, None, :] - X[None, :, :]          # (n, n, 属性数) 两两差值张量
        dist = np.sqrt((diff ** 2).sum(axis=2))       # (n, n) 欧氏距离矩阵，任意维度通用
        labels = np.full(n, -1, dtype=int)            # 初始所有样本标记为未访问（-1）
        visited = np.zeros(n, dtype=bool)             # 访问标记数组
        core_mask = np.zeros(n, dtype=bool)           # 核心对象标记
        history = []                                  # 过程快照列表
        cluster_id = 0                                # 当前簇编号，从 0 开始

        for i in range(n):                            # 依次考察每个样本（伪代码外层循环）
            if visited[i]:                            # 已访问过的样本直接跳过
                continue
            visited[i] = True                         # 标记 i 已访问
            neighbors = self._region_query(dist, i)   # 找出 i 的 eps 邻域
            if len(neighbors) < self.min_samples:     # 邻域样本数不足 MinPts
                continue                              # i 暂判为噪声（后续可能被其他簇吸收）
            core_mask[i] = True                       # i 是核心对象
            labels[i] = cluster_id                    # 以 i 为种子开启新簇
            seeds = list(neighbors[neighbors != i])   # 种子队列：邻域内除 i 外的样本
            if record:                                # 记录：新簇诞生瞬间
                history.append({'labels': labels.copy(),
                                'frontier': list(seeds), 'seed': i})
            while seeds:                              # 广度优先扩张（伪代码内层循环）
                j = seeds.pop(0)                      # 取出一个种子样本 j
                if not visited[j]:                    # j 尚未被考察过
                    visited[j] = True                 # 标记 j 已访问
                    nbr_j = self._region_query(dist, j)  # j 的 eps 邻域
                    if len(nbr_j) >= self.min_samples:   # j 也是核心对象
                        core_mask[j] = True
                        new_seeds = [q for q in nbr_j    # j 的邻域中尚未访问的点
                                     if not visited[q] and q not in seeds]
                        seeds.extend(new_seeds)          # 并入种子队列（密度可达扩展）
                if labels[j] == -1:                   # j 尚未属于任何簇
                    labels[j] = cluster_id            # 将 j 划入当前簇
                    if record:                        # 记录：簇边界每吸收一个点
                        history.append({'labels': labels.copy(),
                                        'frontier': list(seeds), 'seed': j})
            cluster_id += 1                           # 当前簇扩张完毕，簇计数加一

        self.labels_ = labels                         # 保存最终标签
        self.core_sample_indices_ = np.where(core_mask)[0]  # 保存核心对象下标
        self.history_ = history                       # 保存过程快照
        self.n_clusters_ = cluster_id                 # 保存簇数
        return self

    def fit_predict(self, X, record=False):
        """训练并直接返回簇标签（-1 为噪声）。"""
        return self.fit(X, record=record).labels_
