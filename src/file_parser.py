# -*- coding: utf-8 -*-
"""多格式表格解析与聚类数据集构建模块。
支持 Excel(.xlsx/.xlsm)、CSV、Word(.docx) 与 PDF(.pdf) 表格提取，
统一清洗表头与单元格，并将用户选定的列转换为纯数值特征矩阵供算法层使用。
"""
import csv                                             # CSV 分隔符自动嗅探
import io                                             # 内存字节流读写
import re                                             # PDF 文本兜底分隔符匹配
from pathlib import Path                              # 文件后缀解析

import docx                                           # Word 文档表格读取
import numpy as np                                    # 数值数组处理
import pandas as pd                                   # 表格数据结构与解析
import pdfplumber                                     # PDF 表格线识别与文本提取
from charset_normalizer import from_bytes             # 统计模型辅助识别 CSV 字符编码

from data_loader import standardize                   # 复用 Z-score 标准化

SUPPORTED_EXTS = {'.xlsx', '.xlsm', '.csv', '.docx', '.pdf'}  # 允许上传的文件后缀集合
MAX_ROWS = 1000                                       # 单次聚类允许的最大样本行数
MAX_FILE_BYTES = 30 * 1024 * 1024                     # 上传文件体积上限 30 MB
_NUMERIC_MIN_RATIO = 0.8                              # 非空单元格至少 80% 可转数值才将整列转为 float

# CSV 常见编码 BOM（注意 UTF-32LE 的 FF FE 00 00 必须排在 UTF-16LE 的 FF FE 之前）
_CSV_BOMS = (
    (b'\xef\xbb\xbf', 'utf-8-sig'),
    (b'\xff\xfe\x00\x00', 'utf-32-le'),
    (b'\x00\x00\xfe\xff', 'utf-32-be'),
    (b'\xff\xfe', 'utf-16-le'),
    (b'\xfe\xff', 'utf-16-be'),
)
# 严格解码失败时的候选编码优先级：简体中文（GB18030 含 GBK 全集及四字节生僻字）优先于繁体/日韩/西欧
_CSV_FALLBACK_ENCODINGS = ('gb18030', 'big5', 'cp932', 'euc_kr', 'cp949', 'cp1252', 'latin-1')
_ZIP_MAGIC = b'PK\x03\x04'                            # xlsx / docx 等 ZIP 容器魔数
_OLE2_MAGIC = b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1'     # 旧版 .xls / .doc 二进制容器魔数


def _safe_to_numeric(series: pd.Series) -> pd.Series:
    """安全地将序列转为数值：遇到日期等不兼容类型时返回全 NaN，而不是抛异常。"""
    try:
        return pd.to_numeric(series, errors='coerce')  # 无法解析的项置为 NaN
    except (TypeError, ValueError):                   # 日期/复杂对象等类型不兼容
        return pd.Series(np.nan, index=series.index, dtype=float)


def _is_blank_scalar(val) -> bool:
    """判断单元格是否为空白字符串（用于把纯空白视为缺失值）。"""
    return isinstance(val, str) and not val.strip()


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """统一清洗表格：规范列名、去全空行列、清理字符串并按 80% 阈值尝试数值化。"""
    if df.shape[1] == 0:                              # 没有任何列
        return pd.DataFrame()
    df = df.copy()                                    # 不修改调用方传入的原表
    new_cols = []                                     # 清洗后的列名列表
    used = set()                                      # 已占用的列名，用于重名去重
    unnamed_idx = 0                                   # 空列名计数器
    for col in df.columns:                            # 逐列处理表头
        if col is None or (isinstance(col, float) and np.isnan(col)):
            base = ''                                 # None/NaN 表头视为空列名
        else:
            base = str(col).replace('﻿', '').strip()  # 去除 BOM 与首尾空白
        if not base:                                  # 空列名按顺序命名
            unnamed_idx += 1
            base = f'未命名列_{unnamed_idx}'
            while base in used:
                unnamed_idx += 1
                base = f'未命名列_{unnamed_idx}'
        if base in used:                              # 重名列追加 _2、_3... 后缀
            suffix = 2
            while f'{base}_{suffix}' in used:
                suffix += 1
            base = f'{base}_{suffix}'
        used.add(base)
        new_cols.append(base)
    df.columns = new_cols                             # 应用新表头

    for col in df.columns:                            # 逐单元格清理字符串首尾空白
        df[col] = df[col].map(lambda v: (np.nan if not v.strip() else v.strip()) if isinstance(v, str) else v)
    df = df.dropna(axis=0, how='all')                 # 删除全空行
    df = df.dropna(axis=1, how='all').reset_index(drop=True)  # 删除全空列并重置行号

    for col in df.columns:                            # 尝试将各列转换为 float
        non_null = df[col].dropna()                   # 仅统计非空单元格
        if non_null.empty:
            continue
        converted = _safe_to_numeric(non_null)        # 尝试数值转换
        if converted.notna().mean() >= _NUMERIC_MIN_RATIO:  # 非空值中 >=80% 可转数值
            df[col] = _safe_to_numeric(df[col]).astype(float)  # 整列转 float，个别坏值置 NaN
        else:                                         # 否则保留字符串类型
            df[col] = df[col].map(lambda v: str(v) if pd.notna(v) else np.nan)
    return df


def _clean_doc_cell(cell) -> str | None:
    """清理 Word/PDF 单元格：去首尾空白，并将内部换行与多余空白合并为单个空格。"""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return None
    text = ' '.join(str(cell).split())                # split() 同时去除首尾空白与内部换行
    return text if text else None


def _rows_to_dataframe(rows: list[list]) -> pd.DataFrame:
    """将二维行列表（首行为表头）转为 DataFrame，短行补 None、长行截断。"""
    if not rows or len(rows[0]) == 0:                 # 无表头或空表
        return pd.DataFrame()
    cleaned = [[_clean_doc_cell(cell) for cell in row] for row in rows]  # 清理单元格文本
    header, body = cleaned[0], cleaned[1:]            # 首行表头，其余为数据
    if not body:                                      # 仅有表头没有数据行
        return pd.DataFrame()
    width = len(header)                               # 以表头列数为准
    fixed_body = [(row[:width] + [None] * max(0, width - len(row))) for row in body]
    return _clean_dataframe(pd.DataFrame(fixed_body, columns=header))


def _parse_excel(file_bytes: bytes) -> list[pd.DataFrame]:
    """解析 Excel 全部工作表，跳过完全为空的表；仅读取前 MAX_ROWS + 1 行防止超大文件占用过多内存。"""
    sheets = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None, dtype=object, nrows=MAX_ROWS + 1)
    tables = []
    for df in sheets.values():                        # 遍历每个工作表
        cleaned = _clean_dataframe(df)
        if not cleaned.empty:                         # 跳过完全为空的表
            tables.append(cleaned)
    return tables


def _decoded_text_score(text: str) -> float:
    """评估解码文本的可读性得分：私用区字符、替换符与控制符为强负信号，文字与可打印字符为正信号。"""
    sample = text[:20000]                             # 采样前 2 万字符即可判别编码，避免大文件全量逐字扫描
    if not sample:
        return -1.0
    bad = good_word = ascii_ok = other = 0
    for ch in sample:
        code = ord(ch)
        if code in (9, 10, 13):
            ascii_ok += 1
        elif (code == 0xFFFD or 0xE000 <= code <= 0xF8FF
              or (code < 32) or 0xD800 <= code <= 0xDFFF):
            bad += 1
        elif 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0x3040 <= code <= 0x30FF:
            good_word += 1
        elif 32 <= code < 127:
            ascii_ok += 1
        else:
            other += 1
    return (2.0 * good_word + ascii_ok + 0.3 * other - 20.0 * bad) / len(sample)


def _decode_csv_text(file_bytes: bytes) -> str:
    """自动识别 CSV 字节流编码：BOM → 无 BOM 的 UTF-16 空字节特征 → UTF-8 → 统计检测与候选编码评分。"""
    for bom, encoding in _CSV_BOMS:
        if file_bytes.startswith(bom):
            try:
                return file_bytes.decode(encoding)
            except UnicodeDecodeError:
                repaired = file_bytes.decode(encoding, errors='replace')
                if repaired.count('�') / max(1, len(repaired.strip())) >= 0.05:
                    raise ValueError('CSV 文件带有编码标记但内容不完整或已损坏，请重新导出为 UTF-8 编码后重试')
                return repaired

    head = file_bytes[:400]                           # 无 BOM 的 UTF-16LE/BE：ASCII 字符呈现隔字节 0x00 特征
    if len(head) >= 20 and b'\x00' in head:
        even_nulls = head[0::2].count(0) / max(1, len(head[0::2]))
        odd_nulls = head[1::2].count(0) / max(1, len(head[1::2]))
        if even_nulls < 0.05 and odd_nulls > 0.3:
            return file_bytes.decode('utf-16-le', errors='replace')
        if odd_nulls < 0.05 and even_nulls > 0.3:
            return file_bytes.decode('utf-16-be', errors='replace')

    try:
        return file_bytes.decode('utf-8')
    except UnicodeDecodeError as exc:
        # 仅在文件末尾出现截断坏字节时，保留前文 UTF-8 结构做容错替换，避免被误判成 GBK 乱码
        if exc.start > 0 and exc.start >= max(0, len(file_bytes) - 16):
            prefix = file_bytes[:exc.start].decode('utf-8')
            if any(ord(ch) > 127 for ch in prefix):
                return file_bytes.decode('utf-8', errors='replace')

    candidates: list[str] = list(_CSV_FALLBACK_ENCODINGS)  # 常用编码优先（同分时避免 cp1250 等冷门编码抢先匹配）
    for match in from_bytes(file_bytes):              # 统计模型候选作为补充（能准确区分纯 Big5 / GB18030 等）
        if match.encoding and match.encoding not in candidates:
            candidates.append(match.encoding)

    best_text, best_score = None, 0.0                 # 得分需大于 0，防止 latin-1 把任意二进制强行解码成乱码
    for enc in candidates:
        try:
            decoded = file_bytes.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
        score = _decoded_text_score(decoded)
        if score > best_score:
            best_text, best_score = decoded, score
    if best_text is not None:
        return best_text

    raise ValueError('CSV 文件编码无法识别或内容已损坏，请使用 Excel/WPS 另存为“CSV UTF-8”格式后重试')


def _sniff_csv_sep(text: str) -> str:
    """自动识别逗号、分号、Tab 或竖线分隔符，无法判断时回退为逗号。"""
    try:
        return csv.Sniffer().sniff(text[:8192], delimiters=',;\t|').delimiter
    except csv.Error:
        return ','


def _parse_csv(file_bytes: bytes) -> list[pd.DataFrame]:
    """解析 CSV：自动识别编码与分隔符，兼容被误改名为 .csv 的 Excel 文件或网页导出的 HTML 表格。"""
    if file_bytes.startswith(_ZIP_MAGIC):             # 用户将 .xlsx 重命名成了 .csv
        return _parse_excel(file_bytes)
    if file_bytes.startswith(_OLE2_MAGIC):            # 旧版 .xls 二进制格式（需 xlrd，提示转换更清晰）
        raise ValueError('检测到该文件实际为旧版 Excel（.xls）二进制格式，请用 Excel/WPS 另存为 .xlsx 或 .csv 后重试')
    text = _decode_csv_text(file_bytes)
    if '<table' in text[:4000].lower():               # 部分业务系统导出的 .csv 实为 HTML 表格
        try:
            html_tables = pd.read_html(io.StringIO(text))
            tables = [_clean_dataframe(t) for t in html_tables]
            tables = [t for t in tables if not t.empty]
            if tables:
                return tables
        except ValueError:                            # 非标准 HTML 时按普通 CSV 继续解析
            pass
    try:
        df = pd.read_csv(                             # 全部按 object 读入以保留原始精度，限制最大读取行数
            io.StringIO(text), dtype=object, sep=_sniff_csv_sep(text), nrows=MAX_ROWS + 1
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError('CSV 文件内容为空，无法解析表格') from exc
    return [_clean_dataframe(df)]


def _parse_docx(file_bytes: bytes) -> list[pd.DataFrame]:
    """遍历 Word 文档中的所有表格并逐一清洗。"""
    doc = docx.Document(io.BytesIO(file_bytes))       # 从字节流打开 Word 文档
    tables = []
    for table in doc.tables:                          # 遍历文档中的所有表格
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        cleaned = _rows_to_dataframe(rows)
        if not cleaned.empty:
            tables.append(cleaned)
    return tables


def _parse_aligned_text(text: str, split_on_blank: bool = True) -> list[pd.DataFrame]:
    """将按行文本切分为连续等列数的文本块，首行含非数字文本则转为表格。
    layout 模式下 pdfplumber 会在行间插入空行，此时传 split_on_blank=False 仅按列数变化分块。"""
    tables = []
    blocks = []                                       # 连续且列数一致的文本块集合
    current = []
    current_cols = -1
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:                                  # 空行处理（默认模式结束当前文本块）
            if split_on_blank:
                if len(current) >= 2:
                    blocks.append(current)
                current, current_cols = [], -1
            continue
        parts = [p.strip() for p in re.split(r'[,，]|\s{2,}', line)]  # 逗号或 2+ 空白切分
        while parts and not parts[0]:
            parts.pop(0)                              # 去掉行首空字段
        while parts and not parts[-1]:
            parts.pop()                               # 去掉行尾空字段
        parts = [p if p else None for p in parts]
        if len(parts) < 2:                            # 单列正文段落不视为表格
            if len(current) >= 2:
                blocks.append(current)
            current, current_cols = [], -1
            continue
        if current and len(parts) != current_cols:    # 列数突变时切分新文本块
            if len(current) >= 2:
                blocks.append(current)
            current = []
        current.append(parts)
        current_cols = len(parts)
    if len(current) >= 2:                             # 收好末尾最后一个文本块
        blocks.append(current)
    for block in blocks:                              # 首行含非数字文本才认定为表格
        if _safe_to_numeric(pd.Series(block[0])).isna().any():
            cleaned = _rows_to_dataframe(block)
            if not cleaned.empty:
                tables.append(cleaned)
    return tables


def _extract_pdf_text_tables(pdf) -> list[pd.DataFrame]:
    """PDF 无表格线时的兜底：优先 layout 模式保留列间距，再尝试默认文本模式。"""
    tables = []
    for page in pdf.pages:                            # 逐页提取纯文本
        page_tables = _parse_aligned_text(page.extract_text(layout=True) or '', split_on_blank=False)
        if not page_tables:                           # layout 未识别到则尝试默认模式（适配逗号分隔）
            page_tables = _parse_aligned_text(page.extract_text() or '', split_on_blank=True)
        tables.extend(page_tables)
    return tables


def _parse_pdf(file_bytes: bytes) -> list[pd.DataFrame]:
    """优先用 pdfplumber 提取带边框表格，无表格时回退到对齐文本解析。"""
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        tables = []
        for page in pdf.pages:                        # 逐页识别表格线
            for rows in page.extract_tables():        # 提取当前页全部表格
                cleaned = _rows_to_dataframe(rows)
                if not cleaned.empty:
                    tables.append(cleaned)
        if tables:                                    # 已识别到表格则直接返回
            return tables
        return _extract_pdf_text_tables(pdf)          # 全文无表格时尝试文本兜底


def extract_tables(file_bytes: bytes, filename: str) -> list[pd.DataFrame]:
    """从上传文件字节流中提取所有表格，返回清洗后的 DataFrame 列表。"""
    if not isinstance(file_bytes, (bytes, bytearray)) or len(file_bytes) == 0:
        raise ValueError('文件内容为空，无法解析表格')
    if len(file_bytes) > MAX_FILE_BYTES:              # 防止超大文件占满云端容器内存
        raise ValueError(f'文件大小超过上限 {MAX_FILE_BYTES // (1024 * 1024)} MB，请精简数据后再上传')
    ext = Path(filename or '').suffix.lower()         # 统一转为小写后缀
    if ext not in SUPPORTED_EXTS:                     # 不支持的格式直接拒绝
        raise ValueError(f'不支持的文件格式 "{ext or filename}"，仅支持：{sorted(SUPPORTED_EXTS)}')
    try:
        if ext in ('.xlsx', '.xlsm'):                 # Excel 工作簿
            tables = _parse_excel(bytes(file_bytes))
        elif ext == '.csv':                           # CSV 文本
            tables = _parse_csv(bytes(file_bytes))
        elif ext == '.docx':                          # Word 文档
            tables = _parse_docx(bytes(file_bytes))
        else:                                         # PDF 文档
            tables = _parse_pdf(bytes(file_bytes))
    except ValueError:
        raise                                         # 保留已明确给出的中文错误提示
    except Exception as exc:                          # 损坏文件或底层库异常统一转为中文 ValueError
        raise ValueError(f'文件 "{filename}" 已损坏或格式无法解析：{exc}') from exc
    if not tables:                                    # 未提取到任何有效表格
        if ext == '.pdf':
            raise ValueError('未能从 PDF 文件中提取到表格或规则分隔的文本数据（若为扫描版图片 PDF，请先转换为可编辑表格或 Excel）')
        raise ValueError(f'文件 "{filename}" 中未找到有效表格数据')
    return tables


def build_dataset(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str | None = None,
    id_col: str | None = None,
    standardize_flag: bool = True,
    max_rows: int = MAX_ROWS,
) -> tuple[np.ndarray, np.ndarray | None, list[str], np.ndarray, int]:
    """将选列后的 DataFrame 转换为聚类输入。
    返回: (X, y, feature_names, ids, dropped)
      X: (n, d) float 特征矩阵
      y: 整数标签数组（未指定 label_col 时为 None）
      feature_names: 特征列名列表
      ids: 样本编号数组（未指定 id_col 时为 1..n）
      dropped: 因缺失值/非数值被剔除的行数
    """
    if len(df) > max_rows:                            # 样本规模上限校验
        raise ValueError(f'样本数 {len(df)} 超过上限 {max_rows} 行，请精简后再上传')
    if not feature_cols:                              # 至少选择 1 个特征列
        raise ValueError('请至少选择 1 个特征列')
    needed_cols = list(feature_cols) + ([label_col] if label_col else []) + ([id_col] if id_col else [])
    missing_cols = [c for c in needed_cols if c not in df.columns]  # 校验选列是否存在
    if missing_cols:
        raise ValueError(f'所选列在表格中不存在：{missing_cols}')

    n_rows = len(df)
    feat_matrix = np.empty((n_rows, len(feature_cols)), dtype=float)  # 预分配特征矩阵
    for j, col in enumerate(feature_cols):            # 逐列校验并转换特征
        raw = df[col]
        raw_missing = (raw.isna() | raw.map(_is_blank_scalar)).to_numpy()  # 原始缺失或纯空白
        converted = _safe_to_numeric(raw)
        bad_mask = converted.isna().to_numpy() & ~raw_missing  # 非空但无法转为数值
        if bad_mask.any():
            raise ValueError(f'特征列 "{col}" 包含非数值内容，无法参与聚类')
        feat_matrix[:, j] = converted.to_numpy(dtype=float)

    valid = np.isfinite(feat_matrix).all(axis=1)      # 特征列不得含 NaN 或 inf
    if label_col is not None:                         # 标签列缺失行一并剔除
        lbl = df[label_col]
        valid &= (lbl.notna() & ~lbl.map(_is_blank_scalar)).to_numpy()
    if id_col is not None:                            # 编号列缺失/无穷值行一并剔除
        id_s = df[id_col]
        id_ok = (id_s.notna() & ~id_s.map(_is_blank_scalar)).to_numpy(copy=True)  # 复制副本以支持原地 &=
        if pd.api.types.is_numeric_dtype(id_s):
            id_ok &= np.isfinite(id_s.to_numpy(dtype=float))
        valid &= id_ok

    dropped = int((~valid).sum())                     # 统计被剔除的行数
    if int(valid.sum()) < 3:                          # 聚类至少需要 3 个有效样本
        raise ValueError('有效数值样本不足 3 行，无法进行聚类')

    X = feat_matrix[valid]                            # 仅保留有效样本
    feature_names = list(feature_cols)                # 特征列名列表
    if id_col is not None:                            # 提取有效样本的编号
        ids = df[id_col].to_numpy()[valid]
    else:
        ids = np.arange(1, len(X) + 1)                # 默认编号 1..n

    y = None
    if label_col is not None:                         # 按标签首次出现顺序编码为 0..K-1
        y = pd.factorize(df[label_col].to_numpy()[valid], sort=False)[0].astype(np.int64)

    if standardize_flag:                              # 按需做 Z-score 标准化
        X = standardize(X)
    return X, y, feature_names, ids, dropped
