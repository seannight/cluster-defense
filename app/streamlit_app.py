# -*- coding: utf-8 -*-
"""聚类实验交互式演示（Streamlit 网页）
答辩展示用：左侧选数据集/算法/参数，右侧实时绘图并显示 P/R/F1 指标，
支持逐步回放 K-means 迭代与 DBSCAN 密度扩张过程。
启动命令：streamlit run app/streamlit_app.py
"""
import sys                                      # 标准库：系统路径
from pathlib import Path                        # 路径处理

import numpy as np                              # 数值计算
import pandas as pd                             # 表格展示
import matplotlib                               # 绘图
matplotlib.use('Agg')                           # 无界面后端，供 st.pyplot 渲染
import matplotlib.pyplot as plt                 # 绘图接口
import streamlit as st                          # Web 应用框架

ROOT = Path(__file__).resolve().parent.parent   # 项目根目录（app/ 的上一级）
sys.path.insert(0, str(ROOT / 'src'))           # 让 app 能 import src 下的算法模块

from data_loader import load_csv, standardize   # noqa: E402  数据加载与标准化
from kmeans import KMeans                       # noqa: E402  从零实现的 K-means
from dbscan import DBSCAN                       # noqa: E402  从零实现的 DBSCAN
from metrics import evaluate                    # noqa: E402  P/R/F1 与轮廓系数

# 中文显示字体：本地 Windows 用 SimHei，云端 Linux 用 Noto Sans CJK SC
plt.rcParams['font.sans-serif'] = ['SimHei', 'Noto Sans CJK SC', 'WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False      # 负号正常显示

PALETTE = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6',
           '#1abc9c', '#e67e22', '#34495e']     # 簇配色（最多 8 簇）

DATASETS = {                                    # 数据集注册表：名称 -> (文件, 标签列, 特征轴标签)
    '西瓜数据集 4.0（教材表 9.1）': ('watermelon_4.0.csv', None, ['密度', '含糖率']),
    'Iris 鸢尾花': ('iris.csv', '类别', ['花萼长度', '花萼宽度', '花瓣长度', '花瓣宽度']),
}


@st.cache_data                                  # 缓存数据加载，避免每次交互都读文件
def get_data(name):
    fname, label_col, feat_names = DATASETS[name]
    X, y, _, ids = load_csv(ROOT / 'data' / fname, label_column=label_col)
    if name.startswith('Iris'):                 # 鸢尾花 4 维，展示时标准化消除量纲
        X = standardize(X)
    return X, y, feat_names, ids


def draw(X, labels, centers=None, title='', ax_labels=('属性1', '属性2'), noise_gray=True):
    """通用散点绘制：labels 着色，centers 画质心；Iris 取前两维投影展示。"""
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    show = X[:, :2]                             # 展示前两个属性
    for c in np.unique(labels):
        mask = labels == c
        if c == -1:                             # 噪声点统一灰色叉
            ax.scatter(show[mask, 0], show[mask, 1], c='gray', marker='x',
                       s=55, label='噪声')
        else:
            ax.scatter(show[mask, 0], show[mask, 1],
                       color=PALETTE[c % len(PALETTE)], s=55,
                       label=f'簇 {c + 1}', edgecolors='white', linewidths=0.6)
    if centers is not None:                     # 画质心（黑 X 加黄边）
        ax.scatter(centers[:, 0], centers[:, 1], marker='X', s=220,
                   c='black', edgecolors='yellow', linewidths=2, label='质心', zorder=5)
    ax.set_xlabel(ax_labels[0]); ax.set_ylabel(ax_labels[1])
    ax.set_title(title)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, linestyle='--')
    fig.tight_layout()
    return fig


def show_metrics(true_y, pred, X):
    """在页面上以指标卡形式展示 P/R/F1 与轮廓系数。"""
    if true_y is None:                          # 无标签数据：以 k-means++ 最优划分为参照
        ref = KMeans(n_clusters=3, init='k-means++', n_init=50,
                     random_state=0).fit_predict(X)
        st.caption('数据无标签，以下指标以 k-means++ 最优划分（SSE 最小）为参照')
        true_y = ref
    m = evaluate(np.asarray(true_y), np.asarray(pred), X)
    fmt = lambda v: '—' if (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"  # 单簇时轮廓无定义，显示占位符
    c1, c2 = st.columns(2)                      # 右栏较窄，2 列布局保证指标名完整显示
    c1.metric('P（对齐）', fmt(m['P_aligned']))
    c2.metric('R（对齐）', fmt(m['R_aligned']))
    c3, c4 = st.columns(2)
    c3.metric('F1（对齐）', fmt(m['F1_aligned']))
    c4.metric('轮廓系数', fmt(m['silhouette']))
    c5, c6 = st.columns(2)
    c5.metric('P（样本对）', fmt(m['P_pair']))
    c6.metric('R（样本对）', fmt(m['R_pair']))
    c7, _ = st.columns(2)
    c7.metric('F1（样本对）', fmt(m['F1_pair']))
    return m


# ================= 页面布局 =================
st.set_page_config(page_title='聚类算法交互演示', layout='wide')
st.title('聚类算法交互演示平台')
st.caption('从零实现的 K-means 与 DBSCAN · 西瓜数据集 4.0（周志华《机器学习》表 9.1）与 Iris')

with st.sidebar:                                # 侧边栏：所有可调参数
    st.header('① 数据集')
    ds_name = st.selectbox('选择数据集', list(DATASETS.keys()))
    X, y, feat_names, ids = get_data(ds_name)
    ax_labels = (feat_names[0], feat_names[1])
    st.info(f'样本数 {len(X)}，属性数 {X.shape[1]}' +
            ('（已 Z-score 标准化）' if X.shape[1] > 2 else ''))

    st.header('② 算法')
    algo = st.radio('选择聚类算法', ['K-means', 'DBSCAN'])

    if algo == 'K-means':
        k = st.slider('簇数 k', 2, 8, 3)
        init = st.selectbox('初始化方式', ['k-means++', 'random'])
        n_init = st.slider('重启次数 n_init', 1, 20, 10)
        seed = st.number_input('随机种子', 0, 9999, 42)
    else:
        eps = st.slider('邻域半径 eps', 0.02, 2.00, 0.10 if X.shape[1] == 2 else 1.00, 0.01)
        min_pts = st.slider('MinPts（含自身）', 2, 20, 4 if X.shape[1] == 2 else 6)

    st.header('③ 过程回放')
    replay = st.checkbox('启用逐步回放', value=False)

# ================= 主区域 =================
col_l, col_r = st.columns([3, 2])

if algo == 'K-means':
    model = KMeans(n_clusters=k, init=init, n_init=n_init,
                   random_state=int(seed)).fit(X, record=replay)
    replaying = replay and len(model.history_) > 0
    with col_l:                                 # 滑块与图表同栏，拖动时指标同步刷新
        if replaying:                           # 逐步回放：滑块选择迭代轮次
            step = st.slider('迭代轮次', 1, len(model.history_), len(model.history_))
            snap = model.history_[step - 1]
            cur_labels, cur_centers = snap['labels'], snap['centers']
            st.pyplot(draw(X, cur_labels, cur_centers,
                           f'K-means 第 {step}/{len(model.history_)} 轮', ax_labels))
        else:
            cur_labels = model.labels_
            st.pyplot(draw(X, model.labels_, model.cluster_centers_,
                           f'K-means 最终结果（SSE={model.inertia_:.4f}，'
                           f'迭代 {model.n_iter_} 轮）', ax_labels))
    with col_r:
        st.subheader('聚类质量指标')
        show_metrics(y, cur_labels, X)
        st.subheader('簇内样本明细')
        df = pd.DataFrame({'样本编号': ids, '簇': cur_labels + 1})
        st.dataframe(df.groupby('簇')['样本编号'].apply(list).reset_index(),
                     width='stretch', hide_index=True)

else:  # DBSCAN
    model = DBSCAN(eps=eps, min_samples=min_pts).fit(X, record=replay)
    replaying = replay and len(model.history_) > 0
    with col_l:                                 # 滑块与图表同栏，拖动时指标同步刷新
        if replaying:                           # 逐步回放：滑块选择扩张步数
            step = st.slider('扩张步数', 1, len(model.history_), len(model.history_))
            snap = model.history_[step - 1]
            cur_labels = snap['labels']
            fig, ax = plt.subplots(figsize=(6.2, 4.6))
            show = X[:, :2]
            for c in np.unique(cur_labels):
                mask = cur_labels == c
                if c == -1:
                    ax.scatter(show[mask, 0], show[mask, 1], c='lightgray', s=45)
                else:
                    ax.scatter(show[mask, 0], show[mask, 1],
                               color=PALETTE[c % len(PALETTE)], s=55, label=f'簇 {c + 1}')
            if snap['frontier']:                # 红圈标出当前种子队列（扩张前沿）
                fr = show[list(snap['frontier'])]
                ax.scatter(fr[:, 0], fr[:, 1], facecolors='none', edgecolors='red',
                           s=180, linewidths=1.8, label='扩张前沿')
            seed_pt = show[snap['seed']]        # 金星标出当前处理的种子
            ax.scatter(*seed_pt, marker='*', s=380, c='gold',
                       edgecolors='black', label='当前种子', zorder=6)
            ax.set_xlabel(ax_labels[0]); ax.set_ylabel(ax_labels[1])
            ax.set_title(f'DBSCAN 扩张第 {step}/{len(model.history_)} 步')
            ax.legend(fontsize=8); ax.grid(alpha=0.3, linestyle='--')
            fig.tight_layout()
            st.pyplot(fig)
        else:
            cur_labels = model.labels_
            st.pyplot(draw(X, model.labels_, None,
                           f'DBSCAN 结果（簇数={model.n_clusters_}，'
                           f'噪声={int((model.labels_ == -1).sum())}）', ax_labels))
    with col_r:
        st.subheader('聚类质量指标')
        show_metrics(y, cur_labels, X)
        st.metric('核心对象数', len(model.core_sample_indices_))
        st.subheader('簇内样本明细')
        df = pd.DataFrame({'样本编号': ids,
                           '簇': ['噪声' if c == -1 else f'簇 {c + 1}' for c in cur_labels]})
        st.dataframe(df.groupby('簇')['样本编号'].apply(list).reset_index(),
                     width='stretch', hide_index=True)

st.divider()
st.caption('算法实现：src/kmeans.py · src/dbscan.py（逐行注释，不依赖 sklearn 聚类模块）')
