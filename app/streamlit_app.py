# -*- coding: utf-8 -*-
"""聚类实验交互式演示（Streamlit 网页）
答辩展示用：左侧选数据集/算法/参数，右侧实时绘图并显示 P/R/F1 指标，
支持逐步回放 K-means 迭代与 DBSCAN 密度扩张过程。
除内置西瓜数据集 4.0 与 Iris 外，还支持上传 Excel（.xlsx/.xlsm）、CSV、
Word（.docx）、PDF（.pdf）文件：自动提取表格、预览前 10 行、自由选择
特征列/编号列/真实类别列与 Z-score 标准化，随后直接聚类并可视化。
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
from metrics import evaluate, silhouette        # noqa: E402  P/R/F1 与轮廓系数
from file_parser import (                       # noqa: E402  多格式文件解析与数据集构建
    SUPPORTED_EXTS, MAX_ROWS, MAX_FILE_BYTES, extract_tables, build_dataset,
)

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


@st.cache_data(show_spinner='正在解析文件，请稍候...')  # 按文件字节与文件名缓存解析结果
def parse_uploaded_file(file_bytes: bytes, filename: str) -> list[pd.DataFrame]:
    """解析上传的 Excel / CSV / Word / PDF 文件，返回提取出的表格列表。"""
    return extract_tables(file_bytes, filename)


def _is_numeric_col(series: pd.Series) -> bool:
    """判断列是否为数值列（含可无损转换为数值的文本列），用于特征列默认勾选。"""
    if pd.api.types.is_numeric_dtype(series):   # 原生数值类型（int / float 等）
        return True
    non_null = series.dropna()                  # 剔除缺失值后检查剩余单元格
    if non_null.empty:                          # 全空列不默认选作特征
        return False
    return bool(pd.to_numeric(non_null, errors='coerce').notna().all())


def _project_2d(X, ax_labels):
    """将特征矩阵投影为二维用于绘图。
    只选 1 个特征列时，纵轴自动使用样本序号展开，避免 X[:, 1] 索引越界。"""
    if X.shape[1] >= 2:                         # 多特征：展示前两个属性
        return X[:, :2], (ax_labels[0], ax_labels[1])
    # 单特征：横轴为该特征取值，纵轴为样本序号（1..N），防止点重叠成一条竖线
    return np.column_stack([X[:, 0], np.arange(1, len(X) + 1)]), (ax_labels[0], '样本序号')


def _render_fig(fig):
    """渲染 matplotlib 图形后立即关闭，避免频繁交互造成内存泄漏。"""
    st.pyplot(fig)
    plt.close(fig)


def draw(X, labels, centers=None, title='', ax_labels=('属性1', '属性2'), noise_gray=True):
    """通用散点绘制：labels 着色，centers 画质心；多维取前两维，单维以样本序号作纵轴。"""
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    show, axis_names = _project_2d(X, ax_labels)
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
        if centers.shape[1] >= 2:
            c_show = centers[:, :2]
        else:                                   # 单特征质心纵轴放在样本序号中部
            c_show = np.column_stack([centers[:, 0],
                                      np.full(len(centers), (len(X) + 1) / 2)])
        ax.scatter(c_show[:, 0], c_show[:, 1], marker='X', s=220,
                   c='black', edgecolors='yellow', linewidths=2, label='质心', zorder=5)
    ax.set_xlabel(axis_names[0]); ax.set_ylabel(axis_names[1])
    ax.set_title(title)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, linestyle='--')
    fig.tight_layout()
    return fig


def show_metrics(true_y, pred, X):
    """在页面上以指标卡形式展示 P/R/F1 与轮廓系数。"""
    pred = np.asarray(pred)                     # 统一预测标签类型
    fmt = lambda v: '—' if (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"  # 单簇时轮廓无定义，显示占位符
    if true_y is None:                          # 无标签数据：以 k-means++ 最优划分为参照
        valid_pred = pred[pred >= 0]            # 排除 DBSCAN 噪声点（-1）
        # 参照簇数跟随当前算法有效簇数（至少 2，且不超过样本总数），不再硬编码为 3
        k_ref = min(max(len(np.unique(valid_pred)), 2), len(X))
        if len(X) < 4 or k_ref < 2:             # 样本过少或簇数不足：跳过参照 P/R/F1，仅看内部指标
            st.caption('样本数过少（少于 4 个）或有效簇数不足 2，无法构建 K-means 参照，仅展示轮廓系数')
            sil = silhouette(X, pred)
            st.metric('轮廓系数', fmt(sil))
            return {'silhouette': sil}
        try:
            ref = KMeans(n_clusters=k_ref, init='k-means++', n_init=50,
                         random_state=0).fit_predict(X)
        except ValueError:                      # 重复样本过多等退化情形：退化为仅展示轮廓系数
            sil = silhouette(X, pred)
            st.caption('样本有效取值过少，无法构建 K-means 参照，仅展示轮廓系数')
            st.metric('轮廓系数', fmt(sil))
            return {'silhouette': sil}
        st.caption(f'数据无标签，以下指标以 k-means++ 最优划分（参照簇数 k={k_ref}，SSE 最小）为参照')
        true_y = ref
    m = evaluate(np.asarray(true_y), pred, X)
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
st.caption('从零实现的 K-means 与 DBSCAN · 内置西瓜数据集 4.0 / Iris，或上传 Excel / CSV / Word / PDF 自定义数据')

with st.sidebar:                                # 侧边栏：数据源、选列与所有可调参数
    st.header('① 数据集')
    data_source = st.radio('数据来源', ['内置数据集', '上传文件'])
    if data_source == '内置数据集':             # 原有内置数据集逻辑保持不变
        ds_name = st.selectbox('选择数据集', list(DATASETS.keys()))
        X, y, feat_names, ids = get_data(ds_name)
        is_standardized = ds_name.startswith('Iris')  # 内置 Iris 默认已做 Z-score 标准化
        ax_labels = (feat_names[0], feat_names[1] if len(feat_names) > 1 else '样本序号')
        st.info(f'样本数 {len(X)}，属性数 {X.shape[1]}' +
                ('（已 Z-score 标准化）' if X.shape[1] > 2 else ''))
    else:
        uploaded = st.file_uploader(
            '上传数据文件', type=['xlsx', 'xlsm', 'csv', 'docx', 'pdf'])

    # 算法与回放开关始终挂载，避免未上传文件时 st.stop() 卸载组件造成前后端选中状态错位
    st.header('② 算法')
    algo = st.radio('选择聚类算法', ['K-means', 'DBSCAN'], key='algo_choice')
    st.header('③ 过程回放')
    replay = st.checkbox('启用逐步回放', value=False, key='replay_choice')

if data_source == '上传文件':
    if uploaded is None:                        # 未上传文件时，在主区域给出使用说明并停止
        st.info(
            '### 📄 上传文件聚类使用说明\n'
            f'- **支持格式**：{", ".join(sorted(SUPPORTED_EXTS))}（Excel / CSV / Word / PDF），单次最多 **{MAX_ROWS}** 行、**{MAX_FILE_BYTES // (1024 * 1024)} MB**。\n'
            '- **CSV 兼容**：自动识别 UTF-8 / UTF-16 / GBK / GB18030 / Big5 等编码及逗号、分号、Tab、竖线分隔符。\n'
            '- **表格要求**：首行为列名（表头），特征列需为数值型（可含表头文字与缺失值，缺失行会自动剔除）。\n'
            '- **可选列**：名为“编号”的列可作为样本标识，“类别”或“标签”列可作为真实类别计算 P/R/F1。\n'
            '- **多表切换**：若 Excel 含多个工作表，或 Word / PDF 含多张表格，可提取后自由切换。\n'
            '- **开始分析**：在左侧上传文件后，勾选特征列并选择算法，即可聚类、回放并查看指标。'
        )
        st.stop()

    file_bytes = uploaded.getvalue()
    if len(file_bytes) > MAX_FILE_BYTES:            # 上传入口前置拦截超大文件
        st.error(f'文件解析失败：文件大小超过上限 {MAX_FILE_BYTES // (1024 * 1024)} MB，请精简数据后再上传')
        st.stop()
    try:                                            # 调用缓存解析函数，捕获所有解析异常避免暴露 Traceback
        tables = parse_uploaded_file(file_bytes, uploaded.name)
    except Exception as exc:
        st.error(f'文件解析失败：{exc}')
        st.stop()
    if not tables:                              # 文件可打开但未提取到任何有效表格
        st.error('未能从该文件中提取到有效表格，请检查是否包含带表头的数据表格。')
        st.stop()

    # 多表格时提供下拉切换（标签包含表序号、行数、列数）
    table_idx = 0
    if len(tables) > 1:
        table_idx = st.selectbox(
            '选择数据表', options=list(range(len(tables))),
            format_func=lambda i: f'表 {i + 1}（{len(tables[i])} 行 × {tables[i].shape[1]} 列）',
        )
    df_upload = tables[table_idx]

    # 主区域顶部展示当前选中表的前 10 行预览与总行列数
    with st.expander('📄 数据预览（前 10 行）', expanded=True):
        st.caption(f'当前数据表共 {df_upload.shape[0]} 行 × {df_upload.shape[1]} 列')
        st.dataframe(df_upload.head(10), width='stretch', hide_index=True)

    # 侧边栏选列配置：默认勾选数值列（或可转数值列），排除编号与类别/标签列
    cols_all = list(df_upload.columns)
    excluded_names = {'编号', '类别', '标签'}
    default_feats = [
        c for c in cols_all
        if not any(k in str(c) for k in excluded_names) and _is_numeric_col(df_upload[c])
    ]
    with st.sidebar:
        st.subheader('上传数据选列')
        feature_cols = st.multiselect('特征列', options=cols_all, default=default_feats)

        # 样本编号列（可选）：若存在“编号”列则默认选中
        id_options = ['无'] + cols_all
        id_idx = 1 + cols_all.index('编号') if '编号' in cols_all else 0
        id_sel = st.selectbox('样本编号列（可选）', options=id_options, index=id_idx)

        # 真实类别列（可选）：排除已选特征列，若存在“类别”或“标签”列则默认选中
        label_options = ['无'] + [c for c in cols_all if c not in feature_cols]
        default_label = next((c for c in label_options[1:]
                              if any(k in str(c) for k in ('类别', '标签'))), '无')
        label_sel = st.selectbox('真实类别列（可选）', options=label_options,
                                 index=label_options.index(default_label))

        standardize_flag = st.checkbox(
            'Z-score 标准化', value=True,
            help='消除不同属性量纲差异，对 DBSCAN 半径 eps 尤为重要')

    try:                                        # 变更配置即自动构建聚类输入，失败时友好提示
        X, y, feat_names, ids, dropped = build_dataset(
            df_upload, feature_cols=feature_cols,
            label_col=None if label_sel == '无' else label_sel,
            id_col=None if id_sel == '无' else id_sel,
            standardize_flag=standardize_flag, max_rows=MAX_ROWS,
        )
    except ValueError as exc:
        st.warning(f'数据配置提示：{exc}')
        st.stop()

    if dropped > 0:                             # 提示自动剔除的含缺失值样本行数
        st.caption(f'已自动剔除 {dropped} 行含缺失值的样本')
    ax_labels = (feat_names[0], feat_names[1] if len(feat_names) > 1 else '样本序号')
    is_standardized = standardize_flag
    with st.sidebar:
        st.info(f'样本数 {len(X)}，属性数 {X.shape[1]}'
                f'（{"已" if standardize_flag else "未"} Z-score 标准化；'
                f'{"有" if y is not None else "无"}真实标签）')

with st.sidebar:                                # 侧边栏：依赖数据维度的算法参数
    if algo == 'K-means':
        max_k = min(8, len(X))                  # 簇数不能超过有效样本数
        k = st.slider('簇数 k', 2, max_k, min(3, max_k))
        init = st.selectbox('初始化方式', ['k-means++', 'random'])
        n_init = st.slider('重启次数 n_init', 1, 20, 10)
        seed = st.number_input('随机种子', 0, 9999, 42)
    else:
        # 标准化后样本间距变大，2D 默认半径取 0.6；未标准化 0~1 区间取 0.10；高维取 1.00
        default_eps = (0.60 if is_standardized else 0.10) if X.shape[1] == 2 else 1.00
        eps = st.slider('邻域半径 eps', 0.02, 2.00, default_eps, 0.01,
                        key=f'eps_{X.shape[1]}_{is_standardized}')
        min_pts = st.slider('MinPts（含自身）', 2, 20, 4 if X.shape[1] == 2 else 6)

# ================= 主区域 =================
col_l, col_r = st.columns([3, 2])

if algo == 'K-means':
    try:                                        # 防止极端重复样本导致 k-means++ 初始化报错暴露 Traceback
        model = KMeans(n_clusters=k, init=init, n_init=n_init,
                       random_state=int(seed)).fit(X, record=replay)
    except ValueError as exc:
        col_l.error(f'K-means 聚类失败：{exc}。可尝试减少簇数 k，或检查数据是否存在大量完全重复的样本。')
        st.stop()
    replaying = replay and len(model.history_) > 0
    with col_l:                                 # 滑块与图表同栏，拖动时指标同步刷新
        if replaying:                           # 逐步回放：滑块选择迭代轮次
            step = st.slider('迭代轮次', 1, len(model.history_), len(model.history_))
            snap = model.history_[step - 1]
            cur_labels, cur_centers = snap['labels'], snap['centers']
            _render_fig(draw(X, cur_labels, cur_centers,
                             f'K-means 第 {step}/{len(model.history_)} 轮', ax_labels))
        else:
            cur_labels = model.labels_
            _render_fig(draw(X, model.labels_, model.cluster_centers_,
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
            show, axis_names = _project_2d(X, ax_labels)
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
            ax.set_xlabel(axis_names[0]); ax.set_ylabel(axis_names[1])
            ax.set_title(f'DBSCAN 扩张第 {step}/{len(model.history_)} 步')
            ax.legend(fontsize=8); ax.grid(alpha=0.3, linestyle='--')
            fig.tight_layout()
            _render_fig(fig)
        else:
            cur_labels = model.labels_
            _render_fig(draw(X, model.labels_, None,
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
