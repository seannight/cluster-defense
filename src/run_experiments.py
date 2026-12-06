# -*- coding: utf-8 -*-
"""实验主脚本：西瓜数据集 4.0 + Iris 数据集上的完整聚类实验。
产出：全部实验图（figures/）、指标表（results/*.csv）、终端汇总。
覆盖课程全部基本与拔高要求：
  基本：两算法手写实现 / 西瓜4.0 / P-R-F1 / 读文件+可视化 / 任意属性数
  拔高：(1)聚类过程可视化 (2)K-means 与 DBSCAN 对比 (3)Iris 附加数据集
"""
import os                                             # 路径处理
import sys                                            # 模块搜索路径
import numpy as np                                    # 数值计算
import matplotlib                                     # 绘图库
matplotlib.use('Agg')                                 # 无界面后端，脚本模式出图
import matplotlib.pyplot as plt                       # 绘图接口
from matplotlib.lines import Line2D                   # 自定义图例句柄

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 允许直接运行本脚本
from data_loader import load_csv, standardize         # 数据加载与标准化
from kmeans import KMeans                             # 手写 K-means
from dbscan import DBSCAN                             # 手写 DBSCAN
from metrics import evaluate, aligned_prf, pairwise_prf  # 评估指标

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 项目根目录
FIG = os.path.join(BASE, 'figures')                   # 图片输出目录
RES = os.path.join(BASE, 'results')                   # 指标输出目录
os.makedirs(FIG, exist_ok=True)                       # 确保目录存在
os.makedirs(RES, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['SimHei']          # 中文显示字体
plt.rcParams['axes.unicode_minus'] = False            # 负号正常显示

COLORS = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6', '#1ABC9C']  # 簇配色
NOISE_COLOR = '#7F8C8D'                               # 噪声点颜色


def plot_clusters(ax, X, labels, centers=None, title='', ids=None,
                  feature_names=('属性1', '属性2')):
    """在指定坐标轴上绘制聚类散点：颜色区分簇、黑叉标记质心、灰点标记噪声。"""
    labels = np.asarray(labels)                       # 类型统一
    for c in sorted(set(labels)):                     # 逐簇绘制
        mask = labels == c                            # 当前簇掩码
        if c == -1:                                   # 噪声点统一灰色叉号
            ax.scatter(X[mask, 0], X[mask, 1], c=NOISE_COLOR, marker='x',
                       s=60, linewidths=1.5, label='噪声', zorder=2)
        else:                                         # 正常簇：圆点 + 白边
            ax.scatter(X[mask, 0], X[mask, 1], c=COLORS[c % len(COLORS)],
                       s=60, edgecolors='white', linewidths=0.8,
                       label=f'簇 {c + 1}', zorder=3)
    if centers is not None:                           # 绘制质心
        ax.scatter(centers[:, 0], centers[:, 1], c='black', marker='X',
                   s=200, edgecolors='yellow', linewidths=1.5,
                   label='质心', zorder=4)
    ax.set_title(title, fontsize=13, fontweight='bold')  # 子图标题
    ax.set_xlabel(feature_names[0], fontsize=11)      # x 轴标签
    ax.set_ylabel(feature_names[1], fontsize=11)      # y 轴标签
    ax.legend(fontsize=9, loc='best')                 # 图例
    ax.grid(alpha=0.3, linestyle='--')                # 浅网格


# ==================================================================
# 实验一：西瓜数据集 4.0
# ==================================================================
def experiment_watermelon():
    print('=' * 60)
    print('实验一：西瓜数据集 4.0（30 样本 x 2 属性，无标签）')
    print('=' * 60)
    X, _, names, ids = load_csv(os.path.join(BASE, 'data', 'watermelon_4.0.csv'))  # 读数据
    print(f'数据规模: {X.shape[0]} 样本 x {X.shape[1]} 属性 {names}')

    # ---- 图1：原始数据分布 ----
    fig, ax = plt.subplots(figsize=(7, 5.5))          # 新建画布
    ax.scatter(X[:, 0], X[:, 1], c=COLORS[1], s=60, edgecolors='white')  # 全部样本同色
    for i, (x, y) in enumerate(X):                    # 标注样本编号
        ax.annotate(str(ids[i]), (x, y), textcoords='offset points',
                    xytext=(5, 4), fontsize=8, color='#555555')
    ax.set_xlabel(names[0]); ax.set_ylabel(names[1])  # 轴标签
    ax.set_title('西瓜数据集 4.0 原始分布（编号见标注）', fontsize=13, fontweight='bold')
    ax.grid(alpha=0.3, linestyle='--')                # 网格
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_wm_scatter.png'), dpi=200); plt.close(fig)

    # ---- 图2：肘部法则选 k ----
    ks = range(2, 8)                                  # 候选簇数
    inertias = []                                     # 各 k 对应的 SSE
    for k in ks:                                      # 遍历候选 k
        km = KMeans(n_clusters=k, n_init=20, random_state=42)  # 多次重启取最优
        km.fit(X)
        inertias.append(km.inertia_)                  # 记录 SSE
    fig, ax = plt.subplots(figsize=(7, 5))            # 新建画布
    ax.plot(list(ks), inertias, 'o-', c=COLORS[1], linewidth=2, markersize=8)  # SSE 曲线
    ax.axvline(3, color=COLORS[0], linestyle='--', alpha=0.7)  # 标记 k=3 拐点
    ax.annotate('拐点 k=3', xy=(3, inertias[1]), xytext=(3.6, inertias[1] * 1.35),
                arrowprops=dict(arrowstyle='->', color=COLORS[0]), fontsize=11, color=COLORS[0])
    ax.set_xlabel('簇数 k'); ax.set_ylabel('SSE（簇内平方和）')
    ax.set_title('肘部法则确定最优簇数', fontsize=13, fontweight='bold')
    ax.grid(alpha=0.3, linestyle='--')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_wm_elbow.png'), dpi=200); plt.close(fig)
    print('肘部法则 SSE:', {k: round(v, 4) for k, v in zip(ks, inertias)})

    # ---- K-means：k-means++ 多重启，得到参考自然划分 ----
    km_best = KMeans(n_clusters=3, init='k-means++', n_init=50, random_state=42)
    ref_labels = km_best.fit_predict(X)               # 参考划分（用于无标签数据的评估协议）
    print(f'K-means(k-means++ x50) SSE={km_best.inertia_:.4f}, 迭代 {km_best.n_iter_} 轮')

    # ---- K-means：复现课本（初始质心 = 6/12/18 号样本，0 基下标 5/11/17）----
    km_book = KMeans(n_clusters=3, init=np.array([5, 11, 17]), n_init=1)
    km_book.fit(X, record=True)                       # 记录迭代过程供过程可视化
    print(f'课本初始化(6,12,18号) 收敛 {km_book.n_iter_} 轮, SSE={km_book.inertia_:.4f}')
    p, r, f = aligned_prf(ref_labels, km_book.labels_)  # 与参考划分的一致性
    print(f'课本结果 vs 参考划分: P={p:.3f} R={r:.3f} F1={f:.3f}')

    # ---- 图3：K-means 迭代过程（拔高要求1）----
    hist = km_book.history_                           # 迭代快照序列
    n_show = min(6, len(hist))                        # 最多展示 6 帧
    pick = np.linspace(0, len(hist) - 1, n_show).astype(int)  # 均匀抽帧
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.6))  # 2x3 子图
    for ax, fi in zip(axes.flat, pick):               # 逐帧绘制
        h = hist[fi]                                  # 取快照
        plot_clusters(ax, X, h['labels'], h['centers'],
                      title=f"第 {fi + 1} 轮", feature_names=names)
    fig.suptitle('K-means 迭代过程（课本初始质心 6/12/18 号样本）',
                 fontsize=15, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(FIG, 'fig_wm_kmeans_process.png'), dpi=200); plt.close(fig)

    # ---- 图4：K-means 最终结果 ----
    fig, ax = plt.subplots(figsize=(7, 5.5))
    plot_clusters(ax, X, km_best.labels_, km_best.cluster_centers_,
                  title=f'K-means 最终聚类（k=3, SSE={km_best.inertia_:.3f}）',
                  feature_names=names)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_wm_kmeans_result.png'), dpi=200); plt.close(fig)

    # ---- 图5：DBSCAN 的 k-距离图（eps 选取依据）----
    min_pts = 4                                       # MinPts 经验值：2 x 维度
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)  # 平方距离矩阵
    kdist = np.sort(np.sqrt(d2), axis=1)[:, min_pts]  # 每点到第 MinPts 近邻的距离
    kdist_sorted = np.sort(kdist)                     # 升序排列
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(range(1, len(kdist_sorted) + 1), kdist_sorted, 'o-',
            c=COLORS[1], markersize=5)                # k-距离曲线
    eps_pick = 0.10                                   # 拐点处取值（肘部）
    ax.axhline(eps_pick, color=COLORS[0], linestyle='--', alpha=0.8)  # 标记 eps
    ax.annotate(f'拐点 eps={eps_pick}', xy=(15, eps_pick), xytext=(16, eps_pick + 0.06),
                arrowprops=dict(arrowstyle='->', color=COLORS[0]), fontsize=11, color=COLORS[0])
    ax.set_xlabel('样本（按 k-距离升序）'); ax.set_ylabel(f'到第 {min_pts} 近邻的距离')
    ax.set_title(f'k-距离图确定 DBSCAN 参数（MinPts={min_pts}）', fontsize=13, fontweight='bold')
    ax.grid(alpha=0.3, linestyle='--')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_wm_kdist.png'), dpi=200); plt.close(fig)

    # ---- DBSCAN：网格搜索验证 eps 选取（对参考划分的 F1 最优）----
    print('DBSCAN eps 网格搜索（MinPts=4）:')
    best_cfg, best_f1 = None, -1                      # 最优参数与 F1
    for eps in [0.07, 0.09, 0.10, 0.11, 0.13, 0.15]:  # 候选 eps
        lab = DBSCAN(eps=eps, min_samples=min_pts).fit_predict(X)  # 聚类
        if len(set(lab)) - (1 if -1 in lab else 0) < 2:  # 有效簇不足则跳过
            continue
        _, _, f1v = pairwise_prf(ref_labels, lab)     # 与参考划分的配对 F1
        n_noise = int((lab == -1).sum())              # 噪声数
        print(f'  eps={eps:.2f}: 簇数={len(set(lab)) - (1 if -1 in lab else 0)}, '
              f'噪声={n_noise}, pair-F1={f1v:.3f}')
        if f1v > best_f1:                             # 更新最优
            best_f1, best_cfg = f1v, eps
    print(f'最优 eps={best_cfg}（k-距离图拐点与网格搜索一致: {abs(best_cfg - eps_pick) < 0.02}）')

    # ---- DBSCAN：最终运行（含过程记录）----
    db = DBSCAN(eps=eps_pick, min_samples=min_pts)
    db.fit(X, record=True)
    print(f'DBSCAN(eps={eps_pick}, MinPts={min_pts}): 簇数={db.n_clusters_}, '
          f'噪声={int((db.labels_ == -1).sum())}, 核心对象={len(db.core_sample_indices_)}')

    # ---- 图6：DBSCAN 扩张过程（拔高要求1）----
    dh = db.history_                                  # DBSCAN 过程快照
    n_show = min(6, len(dh))                          # 抽 6 帧
    pick = np.linspace(0, len(dh) - 1, n_show).astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.6))
    for ax, fi in zip(axes.flat, pick):
        h = dh[fi]                                    # 取快照
        ax.scatter(X[:, 0], X[:, 1], c='#DDDDDD', s=45, zorder=1)  # 底图：全部样本灰色
        for c in sorted(set(h['labels']) - {-1}):     # 已归属的簇着色
            mask = h['labels'] == c
            ax.scatter(X[mask, 0], X[mask, 1], c=COLORS[c % len(COLORS)],
                       s=60, edgecolors='white', zorder=3, label=f'簇 {c + 1}')
        if h['frontier']:                             # 种子队列（扩张前沿）
            fr = X[np.array(h['frontier'])]
            ax.scatter(fr[:, 0], fr[:, 1], facecolors='none', edgecolors=COLORS[0],
                       s=150, linewidths=2, zorder=4, label='扩张前沿')
        ax.scatter(*X[h['seed']], marker='*', s=260, c='#F1C40F',
                   edgecolors='black', zorder=5, label='当前种子')  # 当前处理种子
        ax.set_title(f'第 {fi + 1} 步', fontsize=12, fontweight='bold')
        ax.set_xlabel(names[0]); ax.set_ylabel(names[1])
        ax.legend(fontsize=8, loc='best'); ax.grid(alpha=0.3, linestyle='--')
    fig.suptitle(f'DBSCAN 密度扩张过程（eps={eps_pick}, MinPts={min_pts}）',
                 fontsize=15, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(FIG, 'fig_wm_dbscan_process.png'), dpi=200); plt.close(fig)

    # ---- 图7：K-means vs DBSCAN 并排对比（拔高要求2）----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    plot_clusters(axes[0], X, km_best.labels_, km_best.cluster_centers_,
                  title='K-means（k=3）', feature_names=names)
    plot_clusters(axes[1], X, db.labels_,
                  title=f'DBSCAN（eps={eps_pick}, MinPts={min_pts}）', feature_names=names)
    fig.suptitle('两种聚类算法结果对比（西瓜数据集 4.0）', fontsize=15, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG, 'fig_wm_compare.png'), dpi=200); plt.close(fig)

    # ---- 指标汇总（以参考自然划分计算 P/R/F1）----
    rows = []                                         # 指标表行
    for name, lab in [('K-means(k=3, k-means++)', km_best.labels_),
                      ('K-means(k=3, 课本初始化)', km_book.labels_),
                      (f'DBSCAN(eps={eps_pick}, MinPts={min_pts})', db.labels_)]:
        m = evaluate(ref_labels, lab, X)              # 全套指标
        rows.append({'算法': name, 'P(对齐)': m['P_aligned'], 'R(对齐)': m['R_aligned'],
                     'F1(对齐)': m['F1_aligned'], 'P(样本对)': m['P_pair'],
                     'R(样本对)': m['R_pair'], 'F1(样本对)': m['F1_pair'],
                     '轮廓系数': m['silhouette']})
    import pandas as pd                               # 表格输出
    dfm = pd.DataFrame(rows).round(4)                 # 保留 4 位小数
    dfm.to_csv(os.path.join(RES, 'metrics_watermelon.csv'),
               index=False, encoding='utf-8-sig')     # 存盘
    print('\n西瓜数据集指标汇总（参照 = k-means++ 最优自然划分）:')
    print(dfm.to_string(index=False))
    return km_best, db, ref_labels, X, names


# ==================================================================
# 实验二：Iris 数据集（拔高要求3，带真实标签的严格评估）
# ==================================================================
def experiment_iris():
    print('\n' + '=' * 60)
    print('实验二：Iris 数据集（150 样本 x 4 属性 x 3 类，真实标签）')
    print('=' * 60)
    X, y, names, _ = load_csv(os.path.join(BASE, 'data', 'iris.csv'),
                              label_column='类别')    # 读取带标签数据
    Xs = standardize(X)                               # Z-score 标准化（消除量纲）
    print(f'数据规模: {X.shape[0]} 样本 x {X.shape[1]} 属性 {names}')
    true_names = sorted(set(y))                       # 真实类别名
    y_num = np.array([true_names.index(v) for v in y])  # 类别转数值编号

    # ---- K-means（4 维原始空间聚类，验证任意属性数目能力）----
    km = KMeans(n_clusters=3, n_init=50, random_state=42)
    km.fit(Xs)
    print(f'K-means(k=3): SSE={km.inertia_:.2f}, 迭代 {km.n_iter_} 轮')

    # ---- DBSCAN（标准化空间，eps 由 k-距离图取 1.0 附近）----
    db = DBSCAN(eps=1.0, min_samples=6)
    db.fit(Xs)
    n_noise = int((db.labels_ == -1).sum())
    print(f'DBSCAN(eps=1.0, MinPts=6): 簇数={db.n_clusters_}, 噪声={n_noise}')

    # ---- 指标（真实标签，严格评估）----
    rows = []
    for name, lab in [('K-means(k=3)', km.labels_),
                      ('DBSCAN(eps=1.0, MinPts=6)', db.labels_)]:
        m = evaluate(y, lab, Xs)                      # 对真实标签评估
        rows.append({'算法': name, 'P(对齐)': m['P_aligned'], 'R(对齐)': m['R_aligned'],
                     'F1(对齐)': m['F1_aligned'], 'P(样本对)': m['P_pair'],
                     'R(样本对)': m['R_pair'], 'F1(样本对)': m['F1_pair'],
                     '轮廓系数': m['silhouette']})
    import pandas as pd
    dfm = pd.DataFrame(rows).round(4)
    dfm.to_csv(os.path.join(RES, 'metrics_iris.csv'), index=False, encoding='utf-8-sig')
    print('\nIris 指标汇总（参照 = 真实类别）:')
    print(dfm.to_string(index=False))

    # ---- 图8：PCA 二维投影对比（真实 / K-means / DBSCAN）----
    Xc = Xs - Xs.mean(axis=0)                         # 中心化
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)  # SVD 求主方向
    Z = Xc @ vt[:2].T                                 # 投影到前两个主成分
    var_ratio = None                                  # 解释方差比（手算）
    eig = (Xc @ vt.T) ** 2                            # 各主成分投影
    var_ratio = eig.var(axis=0) / eig.var(axis=0).sum()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))  # 三联图
    panels = [('真实类别', y_num, None),
              ('K-means 聚类结果', km.labels_, km.cluster_centers_ @ vt[:2].T),
              ('DBSCAN 聚类结果', db.labels_, None)]
    for ax, (title, lab, cen) in zip(axes, panels):   # 逐面板绘制
        plot_clusters(ax, Z, lab, centers=cen, title=title,
                      feature_names=(f'主成分1（方差占比 {var_ratio[0]:.1%}）',
                                     f'主成分2（方差占比 {var_ratio[1]:.1%}）'))
    fig.suptitle('Iris 数据集 PCA 投影：真实类别 vs 两种聚类结果',
                 fontsize=15, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(FIG, 'fig_iris_pca_compare.png'), dpi=200); plt.close(fig)
    return km, db


if __name__ == '__main__':
    experiment_watermelon()                           # 实验一
    experiment_iris()                                 # 实验二
    print('\n全部实验完成，图片输出至 figures/，指标输出至 results/')
