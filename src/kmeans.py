# -*- coding: utf-8 -*-
"""K-means 聚类算法：从零实现（不依赖 sklearn 聚类模块）
对应教材：《机器学习》（周志华）第 9 章 9.2 节，算法 9.1 的逐行落地。
支持任意属性数目（n 维样本），记录每轮迭代的质心与划分，供过程可视化回放。
"""
import numpy as np                                    # 数值计算库：矩阵与距离运算


class KMeans:
    """K-means（K 均值）聚类器，采用 Lloyd 迭代框架。"""

    def __init__(self, n_clusters=3, init='k-means++', n_init=10,
                 max_iter=300, tol=1e-6, random_state=None):
        self.n_clusters = n_clusters                  # 簇数 k
        self.init = init                              # 初始化策略：'random' 或 'k-means++'
        self.n_init = n_init                          # 独立重启次数（取 SSE 最小的一次）
        self.max_iter = max_iter                      # 单次运行的最大迭代轮数
        self.tol = tol                                # 质心位移收敛阈值
        self.random_state = random_state              # 随机种子（保证实验可复现）
        self.cluster_centers_ = None                  # 最终质心，形状 (k, 属性数)
        self.labels_ = None                           # 每个样本的簇编号，形状 (样本数,)
        self.inertia_ = None                          # 最终 SSE（簇内平方和）
        self.history_ = []                            # 迭代历史：[{centers, labels}, ...]
        self.n_iter_ = 0                              # 实际迭代轮数

    # ---------------- 初始化 ----------------
    def _init_random(self, X, rng):
        idx = rng.choice(len(X), self.n_clusters, replace=False)  # 无放回随机抽 k 个样本
        return X[idx].copy()                          # 以被选样本的坐标作为初始质心

    def _init_kmeans_plusplus(self, X, rng):
        n = len(X)                                    # 样本总数
        first = rng.integers(n)                       # 第一个质心：随机选一个样本
        centers = [X[first]]                          # 质心列表，先放入首个质心
        for _ in range(1, self.n_clusters):           # 依次选取其余 k-1 个质心
            d2 = np.min(self._pairwise_sq(X, np.array(centers)), axis=1)  # 各样本到最近已有质心的平方距离
            prob = d2 / d2.sum()                      # 按距离平方成比例的概率分布
            centers.append(X[rng.choice(n, p=prob)])  # 概率采样：离已有质心越远的点越可能被选中
        return np.array(centers)                      # 堆叠为 (k, 属性数) 数组

    # ---------------- 距离计算（任意属性数目通用） ----------------
    @staticmethod
    def _pairwise_sq(A, B):
        """计算两组向量两两之间的欧氏距离平方，返回 (len(A), len(B)) 矩阵。
        利用恒等式 ||a-b||^2 = ||a||^2 + ||b||^2 - 2ab，避免 Python 层循环。"""
        aa = (A ** 2).sum(axis=1, keepdims=True)      # A 中每个向量的模长平方，(na, 1)
        bb = (B ** 2).sum(axis=1, keepdims=True).T    # B 中每个向量的模长平方，(1, nb)
        return np.maximum(aa + bb - 2 * A @ B.T, 0)   # 展开式计算并截断浮点误差产生的负值

    # ---------------- 单次 Lloyd 迭代 ----------------
    def _fit_once(self, X, rng, record=False):
        if isinstance(self.init, np.ndarray):         # 支持直接传入初始质心（如复现课本指定的初始样本）
            centers = X[self.init].copy() if self.init.dtype.kind in 'iu' else self.init.astype(float).copy()
        elif self.init == 'k-means++':                # k-means++ 概率初始化
            centers = self._init_kmeans_plusplus(X, rng)
        else:                                         # 纯随机初始化
            centers = self._init_random(X, rng)
        history = []                                  # 记录每轮的 {centers, labels}
        for it in range(self.max_iter):               # 最多迭代 max_iter 轮
            d2 = self._pairwise_sq(X, centers)        # 步骤1：计算所有样本到各质心的平方距离
            labels = d2.argmin(axis=1)                # 步骤2：每个样本划入最近质心所在簇
            if record:                                # 需要过程回放时保存本轮快照
                history.append({'centers': centers.copy(), 'labels': labels.copy()})
            new_centers = np.array([                  # 步骤3：各簇均值作为新质心
                X[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]  # 空簇保留原质心防止 NaN
                for j in range(self.n_clusters)])
            shift = np.sqrt(((new_centers - centers) ** 2).sum(axis=1)).max()  # 质心最大位移
            centers = new_centers                     # 更新质心
            if shift < self.tol:                      # 位移小于阈值：判定收敛
                break
        d2 = self._pairwise_sq(X, centers)            # 收敛后再算一次归属，保证与最终质心一致
        labels = d2.argmin(axis=1)                    # 最终簇标签
        inertia = d2[np.arange(len(X)), labels].sum()  # SSE = 各样本到所属质心的平方距离之和
        if record:                                    # 补记收敛后的终态快照
            history.append({'centers': centers.copy(), 'labels': labels.copy()})
        return centers, labels, inertia, it + 1, history

    # ---------------- 对外接口 ----------------
    def fit(self, X, record=False):
        """训练入口：独立重启 n_init 次，保留 SSE 最小的一次。
        record=True 时记录最优一次的完整迭代过程（供动画回放）。"""
        X = np.asarray(X, dtype=float)                # 统一转为浮点数组，兼容 DataFrame/列表输入
        rng = np.random.default_rng(self.random_state)  # 创建带种子的随机数生成器
        best = None                                   # (centers, labels, inertia, n_iter, history)
        for _ in range(self.n_init):                  # 多次重启避免陷入局部最优
            result = self._fit_once(X, rng, record=record)  # 单次完整运行
            if best is None or result[2] < best[2]:   # 以 SSE 更小者为优
                best = result
        (self.cluster_centers_, self.labels_,         # 解包最优结果并挂载到对象属性
         self.inertia_, self.n_iter_, self.history_) = best
        return self                                   # 支持链式调用 km.fit(X).predict(X)

    def fit_predict(self, X, record=False):
        """训练并直接返回簇标签。"""
        return self.fit(X, record=record).labels_

    def predict(self, X):
        """将新样本划入最近的已有质心所在簇。"""
        X = np.asarray(X, dtype=float)                # 类型统一
        d2 = self._pairwise_sq(X, self.cluster_centers_)  # 到各质心的平方距离
        return d2.argmin(axis=1)                      # 返回最近质心的编号
